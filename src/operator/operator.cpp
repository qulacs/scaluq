#include <Eigen/Eigenvalues>
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <scaluq/operator/operator.hpp>
#include <scaluq/prec_space.hpp>
#include <scaluq/util/math.hpp>

namespace scaluq {
template <>
Operator<internal::Prec, internal::Space>::Operator(
    std::vector<PauliOperator<internal::Prec>> terms)
    : _terms(internal::convert_vector_to_view<PauliOperator<internal::Prec>, internal::Space>(
          terms, "terms")) {
    for (auto& term : terms) {
        if (term.coef().imag() != 0) {
            _is_hermitian = false;
            break;
        }
    }
}

template <>
Operator<internal::Prec, internal::Space> Operator<internal::Prec, internal::Space>::copy() const {
    Operator<internal::Prec, internal::Space> copy_operator(_terms.size());
    Kokkos::deep_copy(copy_operator._terms, _terms);
    copy_operator._is_hermitian = _is_hermitian;
    copy_operator._is_view = false;
    return copy_operator;
}

template <>
std::string Operator<internal::Prec, internal::Space>::to_string() const {
    std::stringstream ss;
    auto vec = get_terms();
    for (auto itr = vec.begin(); itr != vec.end(); ++itr) {
        ss << itr->to_string() << "\n";
    }
    return ss.str();
}

template <>
void Operator<internal::Prec, internal::Space>::load(
    const std::vector<PauliOperator<internal::Prec>>& terms) {
    if (terms.size() != _terms.size()) {
        throw std::runtime_error(
            "Operator::load: size of terms does not match the current operator size.");
    }
    auto host_view = internal::wrapped_host_view(terms);
    Kokkos::deep_copy(_terms, host_view);
    _is_hermitian = true;
    for (const auto& term : terms) {
        if (term.coef().imag() != 0) {
            _is_hermitian = false;
            break;
        }
    }
}

template <>
void Operator<internal::Prec, internal::Space>::optimize() {
    if (_is_view) [[unlikely]] {
        throw std::runtime_error(
            "Operator::optimize: this operation is not allowed for a view operator.");
    }
    // TODO: use Kokkos::UnorderedMap
    std::map<std::tuple<std::uint64_t, std::uint64_t>, ComplexType> pauli_and_coef;
    auto terms_h = get_terms();
    for (const auto& pauli : terms_h) {
        pauli_and_coef[pauli.get_XZ_mask_representation()] += pauli.coef();
    }
    terms_h.clear();
    for (const auto& [mask, coef] : pauli_and_coef) {
        const auto& [x_mask, z_mask] = mask;
        terms_h.emplace_back(x_mask, z_mask, StdComplex(coef));
    }
    *this = Operator<internal::Prec, internal::Space>(terms_h);
}

template <>
Operator<internal::Prec, internal::Space> Operator<internal::Prec, internal::Space>::get_dagger()
    const {
    auto copy_operator =
        Operator<internal::Prec, internal::Space>::uninitialized_operator(_terms.size());
    copy_operator._is_view = false;
    copy_operator._is_hermitian = _is_hermitian;
    Kokkos::parallel_for(
        "get_dagger",
        Kokkos::RangePolicy<ExecutionSpaceType>(0, _terms.size()),
        KOKKOS_CLASS_LAMBDA(std::uint64_t i) { copy_operator._terms(i) = _terms(i).get_dagger(); });
    return copy_operator;
}

namespace internal {
// CUDA requires the kernel functor to be visible outside the private member function.
template <typename TermsView>
struct CountInvalidOperatorTerms {
    TermsView terms;
    std::uint64_t n_qubits;

    KOKKOS_INLINE_FUNCTION void operator()(std::uint64_t i, std::uint64_t& count) const {
        const auto mask = terms(i)._bit_flip_mask | terms(i)._phase_flip_mask;
        if (n_qubits < 64 && (mask >> n_qubits)) ++count;
    }
};
}  // namespace internal

template <>
void Operator<internal::Prec, internal::Space>::check_qubit_count(std::uint64_t n_qubits) const {
    std::uint64_t invalid_count = 0;
    Kokkos::parallel_reduce("check_operator_qubits",
                            Kokkos::RangePolicy<ExecutionSpaceType>(0, _terms.size()),
                            internal::CountInvalidOperatorTerms{_terms, n_qubits},
                            invalid_count);
    if (invalid_count) throw std::invalid_argument("Operator acts on a qubit outside the state.");
}

template <>
ComplexMatrix Operator<internal::Prec, internal::Space>::get_full_matrix(
    std::uint64_t n_qubits) const {
    if (n_qubits >= 64) throw std::invalid_argument("Matrix qubit count must be less than 64.");
    check_qubit_count(n_qubits);

    std::uint64_t dim = 1ULL << n_qubits;
    ComplexMatrix mat(dim, dim);
    mat.setZero();
    for (const auto& term : this->get_terms()) {
        auto basic_triplets = term.get_full_matrix_triplets_ignoring_coef(n_qubits);
        for (const auto& triplet : basic_triplets) {
            mat(triplet.row(), triplet.col()) += triplet.value() * term.coef();
        }
    }
    return mat;
}

template <>
void Operator<internal::Prec, internal::Space>::apply_to_state(
    StateVector<internal::Prec, internal::Space>& state_vector) const {
    const auto n_qubits = state_vector.n_qubits();
    for (const auto& term : get_terms()) {
        if (std::bit_width(term._bit_flip_mask | term._phase_flip_mask) > n_qubits)
            throw std::invalid_argument("Operator acts on a qubit outside the state.");
    }

    auto input = state_vector.copy();
    auto terms = _terms;
    auto nterms = _terms.size();
    Kokkos::parallel_for(
        "Operator::apply_to_state",
        Kokkos::RangePolicy<ExecutionSpaceType>(0, input.dim()),
        KOKKOS_LAMBDA(std::uint64_t i) {
            ComplexType sum = 0.;
            for (std::uint64_t t = 0; t < nterms; ++t) {
                const auto term = terms(t);
                auto b = i ^ term._bit_flip_mask;
                auto phase = internal::PHASE_90ROT<internal::Prec>()
                    [Kokkos::popcount(term._bit_flip_mask & term._phase_flip_mask) % 4];
                auto value = term._coef * phase * input.at_unsafe(b);
                sum += (Kokkos::popcount(b & term._phase_flip_mask) & 1) ? -value : value;
            }
            state_vector.at_unsafe(i) = sum;
        });
}

template <>
StdComplex Operator<internal::Prec, internal::Space>::get_expectation_value(
    const StateVector<internal::Prec, internal::Space>& state_vector) const {
    check_qubit_count(state_vector.n_qubits());

    std::uint64_t nterms = _terms.size();
    std::uint64_t dim = state_vector.dim();
    ComplexType res;
    Kokkos::parallel_reduce(
        "get_expectation_value",
        Kokkos::MDRangePolicy<internal::SpaceType<internal::Space>, Kokkos::Rank<2>>(
            {0, 0}, {nterms, (dim + 1) >> 1}),
        KOKKOS_CLASS_LAMBDA(std::uint64_t term_id, std::uint64_t state_idx, ComplexType & res_lcl) {
            auto bit_flip_mask = _terms[term_id]._bit_flip_mask;
            auto phase_flip_mask = _terms[term_id]._phase_flip_mask;
            ComplexType coef = _terms[term_id]._coef;
            if (bit_flip_mask == 0) {
                if (dim == 1) {
                    res_lcl += coef * internal::squared_norm(state_vector._raw[0]);
                    return;
                }
                std::uint64_t state_idx1 = state_idx << 1;
                FloatType tmp1 = (scaluq::internal::conj(state_vector._raw[state_idx1]) *
                                  state_vector._raw[state_idx1])
                                     .real();
                if (Kokkos::popcount(state_idx1 & phase_flip_mask) & 1) tmp1 = -tmp1;
                std::uint64_t state_idx2 = state_idx1 | 1;
                FloatType tmp2 = (scaluq::internal::conj(state_vector._raw[state_idx2]) *
                                  state_vector._raw[state_idx2])
                                     .real();
                if (Kokkos::popcount(state_idx2 & phase_flip_mask) & 1) tmp2 = -tmp2;
                res_lcl += coef * (tmp1 + tmp2);
            } else {
                std::uint64_t pivot = Kokkos::bit_width(bit_flip_mask) - 1;
                std::uint64_t global_phase_90rot_count =
                    Kokkos::popcount(bit_flip_mask & phase_flip_mask);
                ComplexType global_phase =
                    internal::PHASE_90ROT<internal::Prec>()[global_phase_90rot_count % 4];
                std::uint64_t basis_0 = internal::insert_zero_to_basis_index(state_idx, pivot);
                std::uint64_t basis_1 = basis_0 ^ bit_flip_mask;
                FloatType tmp =
                    scaluq::internal::real(state_vector._raw[basis_0] *
                                           scaluq::internal::conj(state_vector._raw[basis_1]) *
                                           global_phase * FloatType(2.0f));
                if (Kokkos::popcount(basis_0 & phase_flip_mask) & 1) tmp = -tmp;
                res_lcl += coef * tmp;
            }
        },
        res);
    return static_cast<StdComplex>(res);
}

// 各termの期待値からなるベクトルを返す
template <>
std::vector<StdComplex> Operator<internal::Prec, internal::Space>::get_expectation_values(
    const StateVector<internal::Prec, internal::Space>& state_vector) const {
    check_qubit_count(state_vector.n_qubits());

    const std::uint64_t nterms = _terms.size();
    const std::uint64_t dim = state_vector.dim();

    Kokkos::View<Kokkos::complex<double>*, internal::SpaceType<internal::Space>> res("expvals",
                                                                                     nterms);

    using ExecSpace = internal::SpaceType<internal::Space>;
    using TeamPolicy = Kokkos::TeamPolicy<ExecSpace>;
    using Member = typename TeamPolicy::member_type;

    Kokkos::parallel_for(
        "get_expectation_values",
        TeamPolicy(static_cast<int>(nterms), Kokkos::AUTO),
        KOKKOS_CLASS_LAMBDA(const Member& team) {
            const std::uint64_t term_id = static_cast<std::uint64_t>(team.league_rank());

            const auto bit_flip_mask = _terms[term_id]._bit_flip_mask;
            const auto phase_flip_mask = _terms[term_id]._phase_flip_mask;
            const ComplexType coef = _terms[term_id]._coef;

            ComplexType sum = ComplexType(0.0, 0.0);

            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, static_cast<int>((dim + 1) >> 1)),
                [&](const int state_idx_i, ComplexType& lsum) {
                    const std::uint64_t state_idx = static_cast<std::uint64_t>(state_idx_i);

                    if (bit_flip_mask == 0) {
                        if (dim == 1) {
                            lsum += coef * internal::squared_norm(state_vector._raw[0]);
                            return;
                        }
                        const std::uint64_t state_idx1 = state_idx << 1;
                        FloatType tmp1 = (scaluq::internal::conj(state_vector._raw[state_idx1]) *
                                          state_vector._raw[state_idx1])
                                             .real();
                        if (Kokkos::popcount(state_idx1 & phase_flip_mask) & 1) tmp1 = -tmp1;

                        const std::uint64_t state_idx2 = state_idx1 | 1;
                        FloatType tmp2 = (scaluq::internal::conj(state_vector._raw[state_idx2]) *
                                          state_vector._raw[state_idx2])
                                             .real();
                        if (Kokkos::popcount(state_idx2 & phase_flip_mask) & 1) tmp2 = -tmp2;

                        lsum += coef * (tmp1 + tmp2);
                    } else {
                        const std::uint64_t pivot = Kokkos::bit_width(bit_flip_mask) - 1;
                        const std::uint64_t global_phase_90rot_count =
                            Kokkos::popcount(bit_flip_mask & phase_flip_mask);
                        const ComplexType global_phase =
                            internal::PHASE_90ROT<internal::Prec>()[global_phase_90rot_count % 4];

                        const std::uint64_t basis_0 =
                            internal::insert_zero_to_basis_index(state_idx, pivot);
                        const std::uint64_t basis_1 = basis_0 ^ bit_flip_mask;

                        FloatType tmp = scaluq::internal::real(
                            state_vector._raw[basis_0] *
                            scaluq::internal::conj(state_vector._raw[basis_1]) * global_phase *
                            FloatType(2.0f));

                        if (Kokkos::popcount(basis_0 & phase_flip_mask) & 1) tmp = -tmp;

                        lsum += coef * tmp;
                    }
                },
                sum);

            Kokkos::single(Kokkos::PerTeam(team),
                           [&] { res(term_id) = Kokkos::complex<double>(sum.real(), sum.imag()); });
        });

    auto res_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), res);
    return std::vector<StdComplex>(res_h.data(), res_h.data() + res_h.size());
}

template <>
std::vector<StdComplex> Operator<internal::Prec, internal::Space>::get_expectation_value(
    const StateVectorBatched<internal::Prec, internal::Space>& states) const {
    check_qubit_count(states.n_qubits());

    using TeamPolicy = Kokkos::TeamPolicy<ExecutionSpaceType>;
    const auto batch_size = states.batch_size();
    const auto nterms = _terms.size();
    const auto dim = states.dim();
    const auto pair_count = (dim + 1) >> 1;
    if (batch_size == 0 || nterms == 0 || pair_count == 0) {
        return std::vector<StdComplex>(batch_size);
    }

    // Distribute each (state, Pauli term) across more teams when there are few such pairs.
    constexpr std::uint64_t target_teams = 128;
    const auto term_jobs = batch_size * nterms;
    const auto desired_tiles = 1 + (target_teams - 1) / term_jobs;
    const auto desired_width = 1 + (pair_count - 1) / desired_tiles;
    const auto tile_width =
        std::min(pair_count, std::bit_ceil(std::clamp<std::uint64_t>(desired_width, 1024, 16384)));
    const auto tile_count = pair_count / tile_width;
    const auto partials_per_state = nterms * tile_count;
    Kokkos::View<ComplexType**, Kokkos::LayoutRight, ExecutionSpaceType> partials(
        Kokkos::ViewAllocateWithoutInitializing("expectation_value_partials"),
        batch_size,
        partials_per_state);

    const auto terms = _terms;
    const auto amplitudes = states._raw;
    Kokkos::parallel_for(
        "get_expectation_value_partials",
        TeamPolicy(batch_size * partials_per_state, Kokkos::AUTO),
        KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
            const auto batch_id = team.league_rank() / partials_per_state;
            const auto partial_id = team.league_rank() % partials_per_state;
            const auto begin = (partial_id % tile_count) * tile_width;
            const auto& term = terms(partial_id / tile_count);
            const auto bit_flip_mask = term._bit_flip_mask;
            const auto phase_flip_mask = term._phase_flip_mask;
            const auto coef = term._coef;
            const auto pivot = bit_flip_mask ? Kokkos::bit_width(bit_flip_mask) - 1 : 0;
            const auto phase = internal::PHASE_90ROT<
                internal::Prec>()[Kokkos::popcount(bit_flip_mask & phase_flip_mask) % 4];
            const auto row = Kokkos::subview(amplitudes, batch_id, Kokkos::ALL());

            ComplexType sum;
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, begin, begin + tile_width),
                [&](std::uint64_t state_idx, ComplexType& update) {
                    if (dim == 1) {
                        update += coef * internal::squared_norm(row(0));
                    } else if (bit_flip_mask == 0) {
                        const auto basis_0 = state_idx << 1;
                        const auto basis_1 = basis_0 | 1;
                        auto prob0 = internal::squared_norm(row(basis_0));
                        auto prob1 = internal::squared_norm(row(basis_1));
                        if (Kokkos::popcount(basis_0 & phase_flip_mask) & 1) prob0 = -prob0;
                        if (Kokkos::popcount(basis_1 & phase_flip_mask) & 1) prob1 = -prob1;
                        update += coef * (prob0 + prob1);
                    } else {
                        const auto basis_0 = internal::insert_zero_to_basis_index(state_idx, pivot);
                        const auto basis_1 = basis_0 ^ bit_flip_mask;
                        auto value = internal::real(row(basis_0) * internal::conj(row(basis_1)) *
                                                    phase * FloatType{2.0f});
                        if (Kokkos::popcount(basis_0 & phase_flip_mask) & 1) value = -value;
                        update += coef * value;
                    }
                },
                sum);
            Kokkos::single(Kokkos::PerTeam(team), [&] { partials(batch_id, partial_id) = sum; });
        });

    Kokkos::View<Kokkos::complex<double>*, ExecutionSpaceType> res(
        Kokkos::ViewAllocateWithoutInitializing("expectation_value_res"), batch_size);
    Kokkos::parallel_for(
        "get_expectation_value",
        Kokkos::RangePolicy<ExecutionSpaceType>(0, batch_size),
        KOKKOS_LAMBDA(std::uint64_t batch_id) {
            Kokkos::complex<double> sum{};
            for (std::uint64_t partial_id = 0; partial_id < partials_per_state; ++partial_id) {
                const auto partial = partials(batch_id, partial_id);
                sum += Kokkos::complex<double>(static_cast<double>(partial.real()),
                                               static_cast<double>(partial.imag()));
            }
            res(batch_id) = sum;
        });
    auto res_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), res);
    return std::vector<StdComplex>(res_h.data(), res_h.data() + res_h.size());
}

template <>
StdComplex Operator<internal::Prec, internal::Space>::get_transition_amplitude(
    const StateVector<internal::Prec, internal::Space>& state_vector_bra,
    const StateVector<internal::Prec, internal::Space>& state_vector_ket) const {
    check_qubit_count(state_vector_bra.n_qubits());

    if (state_vector_bra.n_qubits() != state_vector_ket.n_qubits()) {
        throw std::runtime_error(
            "Operator::get_transition_amplitude: n_qubits of state_vector_bra and "
            "state_vector_ket must be same");
    }
    std::uint64_t nterms = _terms.size();
    std::uint64_t dim = state_vector_bra.dim();
    ComplexType res;
    Kokkos::parallel_reduce(
        "get_transition_amplitude",
        Kokkos::MDRangePolicy<internal::SpaceType<internal::Space>, Kokkos::Rank<2>>(
            {0, 0}, {nterms, (dim + 1) >> 1}),
        KOKKOS_CLASS_LAMBDA(std::uint64_t term_id, std::uint64_t state_idx, ComplexType & res_lcl) {
            auto bit_flip_mask = _terms[term_id]._bit_flip_mask;
            auto phase_flip_mask = _terms[term_id]._phase_flip_mask;
            ComplexType coef = _terms[term_id]._coef;
            if (bit_flip_mask == 0) {
                if (dim == 1) {
                    res_lcl +=
                        coef * internal::conj(state_vector_bra._raw[0]) * state_vector_ket._raw[0];
                    return;
                }
                std::uint64_t state_idx1 = state_idx << 1;
                ComplexType tmp1 = (scaluq::internal::conj(state_vector_bra._raw[state_idx1]) *
                                    state_vector_ket._raw[state_idx1]);
                if (Kokkos::popcount(state_idx1 & phase_flip_mask) & 1) tmp1 = -tmp1;
                std::uint64_t state_idx2 = state_idx1 | 1;
                ComplexType tmp2 = (scaluq::internal::conj(state_vector_bra._raw[state_idx2]) *
                                    state_vector_ket._raw[state_idx2]);
                if (Kokkos::popcount(state_idx2 & phase_flip_mask) & 1) tmp2 = -tmp2;
                res_lcl += coef * (tmp1 + tmp2);
            } else {
                std::uint64_t pivot = Kokkos::bit_width(bit_flip_mask) - 1;
                std::uint64_t global_phase_90rot_count =
                    Kokkos::popcount(bit_flip_mask & phase_flip_mask);
                ComplexType global_phase =
                    internal::PHASE_90ROT<internal::Prec>()[global_phase_90rot_count % 4];
                std::uint64_t basis_0 = internal::insert_zero_to_basis_index(state_idx, pivot);
                std::uint64_t basis_1 = basis_0 ^ bit_flip_mask;
                ComplexType tmp1 = scaluq::internal::conj(state_vector_bra._raw[basis_1]) *
                                   state_vector_ket._raw[basis_0] * global_phase;
                if (Kokkos::popcount(basis_0 & phase_flip_mask) & 1) tmp1 = -tmp1;
                ComplexType tmp2 = scaluq::internal::conj(state_vector_bra._raw[basis_0]) *
                                   state_vector_ket._raw[basis_1] * global_phase;
                if (Kokkos::popcount(basis_1 & phase_flip_mask) & 1) tmp2 = -tmp2;
                res_lcl += coef * (tmp1 + tmp2);
            }
        },
        res);
    return static_cast<StdComplex>(res);
}

template <>
std::vector<StdComplex> Operator<internal::Prec, internal::Space>::get_transition_amplitude(
    const StateVectorBatched<internal::Prec, internal::Space>& states_bra,
    const StateVectorBatched<internal::Prec, internal::Space>& states_ket) const {
    check_qubit_count(states_bra.n_qubits());

    if (states_bra.n_qubits() != states_ket.n_qubits()) {
        throw std::runtime_error(
            "Operator::get_transition_amplitude: n_qubits of state_vector_bra and "
            "state_vector_ket must be same");
    }
    if (states_bra.batch_size() != states_ket.batch_size()) {
        throw std::runtime_error(
            "Operator::get_transition_amplitude: batch_size of state_vector_bra and "
            "state_vector_ket must be same");
    }
    std::uint64_t nterms = _terms.size();
    std::uint64_t dim = states_bra.dim();
    Kokkos::View<Kokkos::complex<double>*, internal::SpaceType<internal::Space>> results(
        "transition_amplitude_res", states_bra.batch_size());
    Kokkos::parallel_for(
        "get_transition_amplitude",
        Kokkos::TeamPolicy<internal::SpaceType<internal::Space>>(
            internal::SpaceType<internal::Space>(), states_bra.batch_size(), Kokkos::AUTO),
        KOKKOS_CLASS_LAMBDA(
            const typename Kokkos::TeamPolicy<internal::SpaceType<internal::Space>>::member_type&
                team) {
            ComplexType res = 0;
            std::uint64_t batch_id = team.league_rank();
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadMDRange(team, nterms, ((dim + 1) >> 1)),
                [&](std::uint64_t term_id, std::uint64_t state_idx, ComplexType& res_lcl) {
                    auto bit_flip_mask = _terms[term_id]._bit_flip_mask;
                    auto phase_flip_mask = _terms[term_id]._phase_flip_mask;
                    ComplexType coef = _terms[term_id]._coef;
                    if (bit_flip_mask == 0) {
                        if (dim == 1) {
                            res_lcl += coef * internal::conj(states_bra._raw(batch_id, 0)) *
                                       states_ket._raw(batch_id, 0);
                            return;
                        }
                        std::uint64_t state_idx1 = state_idx << 1;
                        ComplexType tmp1 =
                            (scaluq::internal::conj(states_bra._raw(batch_id, state_idx1)) *
                             states_ket._raw(batch_id, state_idx1));
                        if (Kokkos::popcount(state_idx1 & phase_flip_mask) & 1) tmp1 = -tmp1;
                        std::uint64_t state_idx2 = state_idx1 | 1;
                        ComplexType tmp2 =
                            (scaluq::internal::conj(states_bra._raw(batch_id, state_idx2)) *
                             states_ket._raw(batch_id, state_idx2));
                        if (Kokkos::popcount(state_idx2 & phase_flip_mask) & 1) tmp2 = -tmp2;
                        res_lcl += coef * (tmp1 + tmp2);
                    } else {
                        std::uint64_t pivot = Kokkos::bit_width(bit_flip_mask) - 1;
                        std::uint64_t global_phase_90rot_count =
                            Kokkos::popcount(bit_flip_mask & phase_flip_mask);
                        ComplexType global_phase =
                            internal::PHASE_90ROT<internal::Prec>()[global_phase_90rot_count % 4];
                        std::uint64_t basis_0 =
                            internal::insert_zero_to_basis_index(state_idx, pivot);
                        std::uint64_t basis_1 = basis_0 ^ bit_flip_mask;
                        ComplexType tmp1 =
                            scaluq::internal::conj(states_bra._raw(batch_id, basis_1)) *
                            states_ket._raw(batch_id, basis_0) * global_phase;
                        if (Kokkos::popcount(basis_0 & phase_flip_mask) & 1) tmp1 = -tmp1;
                        ComplexType tmp2 =
                            scaluq::internal::conj(states_bra._raw(batch_id, basis_0)) *
                            states_ket._raw(batch_id, basis_1) * global_phase;
                        if (Kokkos::popcount(basis_1 & phase_flip_mask) & 1) tmp2 = -tmp2;
                        res_lcl += coef * (tmp1 + tmp2);
                    }
                },
                res);
            Kokkos::single(Kokkos::PerTeam(team), [res, batch_id, results]() {
                results(batch_id) = Kokkos::complex<double>(res.real(), res.imag());
            });
        });
    auto res_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), results);
    return std::vector<StdComplex>(res_h.data(), res_h.data() + res_h.size());
}

template <>
Operator<internal::Prec, ExecutionSpace::Default>
Operator<internal::Prec, internal::Space>::copy_to_default_space() const {
    auto op =
        Operator<internal::Prec, ExecutionSpace::Default>::uninitialized_operator(_terms.extent(0));
    Kokkos::deep_copy(op._terms, _terms);
    op._is_view = false;
    op._is_hermitian = _is_hermitian;
    return op;
}

template <>
Operator<internal::Prec, ExecutionSpace::Host>
Operator<internal::Prec, internal::Space>::copy_to_host_space() const {
    auto op =
        Operator<internal::Prec, ExecutionSpace::Host>::uninitialized_operator(_terms.extent(0));
    Kokkos::deep_copy(op._terms, this->_terms);
    op._is_view = false;
    op._is_hermitian = _is_hermitian;
    return op;
}

template <>
StdComplex Operator<internal::Prec, internal::Space>::calculate_default_mu() const {
    FloatType mu{0.0f};
    std::uint64_t nterms = _terms.size();
    Kokkos::parallel_reduce(
        "calculate_default_mu",
        Kokkos::RangePolicy<internal::SpaceType<internal::Space>>(0, nterms),
        KOKKOS_CLASS_LAMBDA(std::uint64_t i, FloatType & res_lcl) {
            res_lcl += internal::abs(_terms(i)._coef.real());
        },
        mu);
    Kokkos::fence();
    return StdComplex(static_cast<double>(mu));
}

template <>
Operator<internal::Prec, internal::Space>::GroundState
Operator<internal::Prec, internal::Space>::solve_ground_state_by_power_method(
    const StateVector<internal::Prec, internal::Space>& initial_state,
    std::uint64_t iter_count,
    std::optional<StdComplex> mu) const {
    if (_terms.size() == 0) {
        throw std::runtime_error(
            "Operator::solve_ground_state_eigenvalue_by_power_method: At least one PauliOperator "
            "is required.");
    }
    if (!this->is_hermitian()) {
        throw std::runtime_error(
            "Operator::solve_ground_state_eigenvalue_by_power_method: The operator must be "
            "Hermitian.");
    }
    std::uint64_t nqubits = initial_state.n_qubits();
    StdComplex mu_realized = mu.value_or(calculate_default_mu());
    auto state = initial_state.copy();
    auto tmp_state = StateVector<internal::Prec, internal::Space>::uninitialized_state(nqubits);
    for (std::uint64_t i = 0; i < iter_count; i++) {
        // |state> <- (A-mu I)|state>
        tmp_state.load(state);
        apply_to_state(state);
        state.add_state_vector_with_coef(-mu_realized, tmp_state);
        state.normalize();
    }
    return {get_expectation_value(state), state};
}

template <>
Operator<internal::Prec, internal::Space>::GroundState
Operator<internal::Prec, internal::Space>::solve_ground_state_by_arnoldi_method(
    const StateVector<internal::Prec, internal::Space>& initial_state,
    std::uint64_t iter_count,
    std::optional<StdComplex> mu) const {
    if (_terms.size() == 0) {
        throw std::runtime_error(
            "Operator::solve_ground_state_eigenvalue_by_arnoldi_method: At least one PauliOperator "
            "is required.");
    }
    if (!this->is_hermitian()) {
        throw std::runtime_error(
            "Operator::solve_ground_state_eigenvalue_by_arnoldi_method: The operator must be "
            "Hermitian.");
    }
    std::uint64_t nqubits = initial_state.n_qubits();
    StdComplex mu_realized = mu.value_or(calculate_default_mu());
    std::vector<StateVector<internal::Prec, internal::Space>> krylov_space_basis;
    krylov_space_basis.reserve(iter_count + 1);
    krylov_space_basis.push_back(initial_state.copy());
    ComplexMatrix hessenberg_matrix = ComplexMatrix::Zero(iter_count, iter_count);
    std::uint64_t effective_iter_count = iter_count;
    // 100 * epsilon(BF16) is 0.78125 and discards independent vectors.
    // For low-precision states only an exactly zero residual is safe to
    // classify as breakdown; keep the near-zero guard for F32/F64.
    constexpr double breakdown_threshold = [] {
        if constexpr (internal::Prec == Precision::F32 || internal::Prec == Precision::F64) {
            return 100.0 * static_cast<double>(std::numeric_limits<FloatType>::epsilon());
        } else {
            return 0.0;
        }
    }();
    for (std::uint64_t i = 0; i < iter_count; i++) {
        // |state> <- (A-muI)|state>
        auto state = krylov_space_basis.back().copy();
        apply_to_state(state);
        state.add_state_vector_with_coef(-mu_realized, krylov_space_basis.back());
        // make |state> orthogonal to others
        for (std::uint64_t j = 0; j <= i; j++) {
            auto coef = internal::inner_product<internal::Prec, internal::Space>(
                krylov_space_basis[j]._raw, state._raw);
            hessenberg_matrix(j, i) = static_cast<StdComplex>(coef);
            state.add_state_vector_with_coef(-coef, krylov_space_basis[j]);
        }
        // normalize |state>
        double norm = std::sqrt(state.get_squared_norm());
        if (!std::isfinite(norm)) {
            throw std::runtime_error(
                "Operator::solve_ground_state_by_arnoldi_method: Non-finite Krylov norm.");
        }
        if (norm <= breakdown_threshold) {
            effective_iter_count = i + 1;
            break;
        }
        if (i + 1 < iter_count) {
            hessenberg_matrix(i + 1, i) = norm;
        }
        state.multiply_coef(1. / norm);
        krylov_space_basis.push_back(state);
    }
    ComplexMatrix effective_hessenberg_matrix =
        hessenberg_matrix.topLeftCorner(effective_iter_count, effective_iter_count);
    Eigen::SelfAdjointEigenSolver<ComplexMatrix> solver(effective_hessenberg_matrix);
    if (solver.info() == Eigen::ComputationInfo::NoConvergence) {
        throw std::runtime_error(
            "Operator::solve_ground_state_eigenvalue_by_arnoldi_method: "
            "Eigenvalue solver did not converge. Please specify smaller iter_count.");
    }
    if (solver.info() != Eigen::ComputationInfo::Success) {
        throw std::runtime_error(
            "Operator::solve_ground_state_eigenvalue_by_arnoldi_method: "
            "Eigenvalue solver failed.");
    }
    auto eigenvalues = solver.eigenvalues();
    auto eigenvectors = solver.eigenvectors();
    auto minimum_eigenvalue_index =
        std::ranges::min_element(eigenvalues,
                                 [](const double& a, const double& b) { return a < b; }) -
        eigenvalues.begin();
    auto ground_state = StateVector<internal::Prec, internal::Space>::uninitialized_state(nqubits);
    ground_state.set_zero_norm_state();
    for (std::uint64_t i = 0; i < effective_iter_count; i++) {
        ground_state.add_state_vector_with_coef(eigenvectors(i, minimum_eigenvalue_index),
                                                krylov_space_basis[i]);
    }
    ground_state.normalize();
    return {StdComplex(eigenvalues[minimum_eigenvalue_index]) + mu_realized, ground_state};
}

template <>
Operator<internal::Prec, internal::Space>& Operator<internal::Prec, internal::Space>::operator*=(
    StdComplex coef) {
    Kokkos::parallel_for(
        "operator*=",
        Kokkos::RangePolicy<internal::SpaceType<internal::Space>>(0, _terms.size()),
        KOKKOS_CLASS_LAMBDA(std::uint64_t i) { _terms(i)._coef *= coef; });
    _is_hermitian &= (coef.imag() == 0);
    return *this;
}

template <>
Operator<internal::Prec, internal::Space> Operator<internal::Prec, internal::Space>::operator*(
    StdComplex coef) const {
    return this->copy() *= coef;
}

template <>
Operator<internal::Prec, internal::Space> Operator<internal::Prec, internal::Space>::operator*(
    const Operator<internal::Prec, internal::Space>& target) const {
    auto ret = Operator<internal::Prec, internal::Space>::uninitialized_operator(
        _terms.size() * target._terms.size());
    std::uint64_t nnz_count = 0;
    Kokkos::parallel_reduce(
        "operator*",
        Kokkos::MDRangePolicy<internal::SpaceType<internal::Space>, Kokkos::Rank<2>>(
            {0, 0}, {_terms.size(), target._terms.size()}),
        KOKKOS_CLASS_LAMBDA(std::uint64_t i, std::uint64_t j, std::uint64_t & nnz_lcl) {
            ret._terms(i * target._terms.size() + j) = _terms(i) * target._terms(j);
            if (static_cast<double>(ret._terms(i * target._terms.size() + j)._coef.imag()) != 0.)
                ++nnz_lcl;
        },
        nnz_count);
    ret._is_view = false;
    ret._is_hermitian = (nnz_count == 0);
    return ret;
}

template <>
Operator<internal::Prec, internal::Space>& Operator<internal::Prec, internal::Space>::operator*=(
    const PauliOperator<internal::Prec>& target) {
    std::uint64_t non_real_count = 0;
    Kokkos::parallel_reduce(
        "operator*=",
        Kokkos::RangePolicy<internal::SpaceType<internal::Space>>(0, _terms.size()),
        KOKKOS_CLASS_LAMBDA(std::uint64_t i, std::uint64_t & count) {
            _terms(i) *= target;
            if (static_cast<double>(_terms(i)._coef.imag()) != 0.) ++count;
        },
        non_real_count);
    _is_hermitian = (non_real_count == 0);
    return *this;
}

template <>
Operator<internal::Prec, internal::Space> Operator<internal::Prec, internal::Space>::operator*(
    const PauliOperator<internal::Prec>& target) const {
    return this->copy() *= target;
}

template <>
Operator<internal::Prec, internal::Space> Operator<internal::Prec, internal::Space>::operator+(
    const Operator<internal::Prec, internal::Space>& target) const {
    auto ret = Operator<internal::Prec, internal::Space>::uninitialized_operator(
        _terms.size() + target._terms.size());
    ret._is_view = false;
    Kokkos::parallel_for(
        "operator+",
        Kokkos::RangePolicy<internal::SpaceType<internal::Space>>(
            0, _terms.size() + target._terms.size()),
        KOKKOS_CLASS_LAMBDA(std::uint64_t i) {
            if (i < _terms.size()) {
                ret._terms(i) = _terms(i);
            } else {
                ret._terms(i) = target._terms(i - _terms.size());
            }
        });
    ret._is_hermitian = _is_hermitian && target._is_hermitian;
    return ret;
}

template <>
Operator<internal::Prec, internal::Space> Operator<internal::Prec, internal::Space>::operator+(
    const PauliOperator<internal::Prec>& target) const {
    auto ret = Operator<internal::Prec, internal::Space>::uninitialized_operator(_terms.size() + 1);
    ret._is_view = false;
    Kokkos::parallel_for(
        "operator+",
        Kokkos::RangePolicy<internal::SpaceType<internal::Space>>(0, _terms.size() + 1),
        KOKKOS_CLASS_LAMBDA(std::uint64_t i) {
            if (i < _terms.size()) {
                ret._terms(i) = _terms(i);
            } else {
                ret._terms(i) = target;
            }
        });
    ret._is_hermitian = _is_hermitian && (target.coef().imag() == 0.);
    return ret;
}

template class Operator<internal::Prec, internal::Space>;

}  // namespace scaluq
