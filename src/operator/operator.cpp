#include <Eigen/Eigenvalues>
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <scaluq/operator/operator.hpp>
#include <scaluq/prec_space.hpp>
#include <scaluq/util/math.hpp>
#include <utility>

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
    Kokkos::parallel_reduce(
        "check_operator_qubits",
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

    using AccumComplex = Kokkos::complex<double>;
    std::uint64_t nterms = _terms.size();
    std::uint64_t dim = state_vector.dim();
    AccumComplex res;
    Kokkos::parallel_reduce(
        "get_expectation_value",
        Kokkos::MDRangePolicy<internal::SpaceType<internal::Space>, Kokkos::Rank<2>>(
            {0, 0}, {nterms, (dim + 1) >> 1}),
        KOKKOS_CLASS_LAMBDA(std::uint64_t term_id, std::uint64_t state_idx, AccumComplex & res_lcl) {
            auto bit_flip_mask = _terms[term_id]._bit_flip_mask;
            auto phase_flip_mask = _terms[term_id]._phase_flip_mask;
            ComplexType coef = _terms[term_id]._coef;
            if (bit_flip_mask == 0) {
                if (dim == 1) {
                    res_lcl += internal::to_complex_double(
                        coef * internal::squared_norm(state_vector._raw[0]));
                    return;
                }
                std::uint64_t state_idx1 = state_idx << 1;
                FloatType tmp1 = internal::squared_norm(state_vector._raw[state_idx1]);
                if (Kokkos::popcount(state_idx1 & phase_flip_mask) & 1) tmp1 = -tmp1;
                std::uint64_t state_idx2 = state_idx1 | 1;
                FloatType tmp2 = internal::squared_norm(state_vector._raw[state_idx2]);
                if (Kokkos::popcount(state_idx2 & phase_flip_mask) & 1) tmp2 = -tmp2;
                res_lcl += internal::to_complex_double(coef * (tmp1 + tmp2));
            } else {
                std::uint64_t pivot = Kokkos::bit_width(bit_flip_mask) - 1;
                std::uint64_t global_phase_90rot_count =
                    Kokkos::popcount(bit_flip_mask & phase_flip_mask);
                ComplexType global_phase =
                    internal::PHASE_90ROT<internal::Prec>()[global_phase_90rot_count % 4];
                std::uint64_t basis_0 = internal::insert_zero_to_basis_index(state_idx, pivot);
                std::uint64_t basis_1 = basis_0 ^ bit_flip_mask;
                FloatType tmp = internal::real(state_vector._raw[basis_0] *
                                               internal::conj(state_vector._raw[basis_1]) *
                                               global_phase * FloatType{2.0f});
                if (Kokkos::popcount(basis_0 & phase_flip_mask) & 1) tmp = -tmp;
                res_lcl += internal::to_complex_double(coef * tmp);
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

    using AccumComplex = Kokkos::complex<double>;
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

            AccumComplex sum = AccumComplex(0.0, 0.0);

            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, static_cast<int>((dim + 1) >> 1)),
                [&](const int state_idx_i, AccumComplex& lsum) {
                    const std::uint64_t state_idx = static_cast<std::uint64_t>(state_idx_i);

                    if (bit_flip_mask == 0) {
                        if (dim == 1) {
                            lsum += internal::to_complex_double(
                                coef * internal::squared_norm(state_vector._raw[0]));
                            return;
                        }
                        const std::uint64_t state_idx1 = state_idx << 1;
                        FloatType tmp1 = internal::squared_norm(state_vector._raw[state_idx1]);
                        if (Kokkos::popcount(state_idx1 & phase_flip_mask) & 1) tmp1 = -tmp1;

                        const std::uint64_t state_idx2 = state_idx1 | 1;
                        FloatType tmp2 = internal::squared_norm(state_vector._raw[state_idx2]);
                        if (Kokkos::popcount(state_idx2 & phase_flip_mask) & 1) tmp2 = -tmp2;

                        lsum += internal::to_complex_double(coef * (tmp1 + tmp2));
                    } else {
                        const std::uint64_t pivot = Kokkos::bit_width(bit_flip_mask) - 1;
                        const std::uint64_t global_phase_90rot_count =
                            Kokkos::popcount(bit_flip_mask & phase_flip_mask);
                        const ComplexType global_phase =
                            internal::PHASE_90ROT<internal::Prec>()[global_phase_90rot_count % 4];

                        const std::uint64_t basis_0 =
                            internal::insert_zero_to_basis_index(state_idx, pivot);
                        const std::uint64_t basis_1 = basis_0 ^ bit_flip_mask;

                        FloatType tmp = internal::real(state_vector._raw[basis_0] *
                                                       internal::conj(state_vector._raw[basis_1]) *
                                                       global_phase * FloatType{2.0f});

                        if (Kokkos::popcount(basis_0 & phase_flip_mask) & 1) tmp = -tmp;

                        lsum += internal::to_complex_double(coef * tmp);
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

    using AccumComplex = Kokkos::complex<double>;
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
    Kokkos::View<AccumComplex**, Kokkos::LayoutRight, ExecutionSpaceType> partials(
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

            AccumComplex sum;
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, begin, begin + tile_width),
                [&](std::uint64_t state_idx, AccumComplex& update) {
                    if (dim == 1) {
                        update += internal::to_complex_double(
                            coef * internal::squared_norm(row(0)));
                    } else if (bit_flip_mask == 0) {
                        const auto basis_0 = state_idx << 1;
                        const auto basis_1 = basis_0 | 1;
                        auto prob0 = internal::squared_norm(row(basis_0));
                        auto prob1 = internal::squared_norm(row(basis_1));
                        if (Kokkos::popcount(basis_0 & phase_flip_mask) & 1) prob0 = -prob0;
                        if (Kokkos::popcount(basis_1 & phase_flip_mask) & 1) prob1 = -prob1;
                        update += internal::to_complex_double(coef * (prob0 + prob1));
                    } else {
                        const auto basis_0 = internal::insert_zero_to_basis_index(state_idx, pivot);
                        const auto basis_1 = basis_0 ^ bit_flip_mask;
                        auto value = internal::real(row(basis_0) * internal::conj(row(basis_1)) *
                                                    phase * FloatType{2.0f});
                        if (Kokkos::popcount(basis_0 & phase_flip_mask) & 1) value = -value;
                        update += internal::to_complex_double(coef * value);
                    }
                },
                sum);
            Kokkos::single(Kokkos::PerTeam(team), [&] { partials(batch_id, partial_id) = sum; });
        });

    Kokkos::View<AccumComplex*, ExecutionSpaceType> res(
        Kokkos::ViewAllocateWithoutInitializing("expectation_value_res"), batch_size);
    Kokkos::parallel_for(
        "get_expectation_value",
        Kokkos::RangePolicy<ExecutionSpaceType>(0, batch_size),
        KOKKOS_LAMBDA(std::uint64_t batch_id) {
            AccumComplex sum{};
            for (std::uint64_t partial_id = 0; partial_id < partials_per_state; ++partial_id) {
                sum += partials(batch_id, partial_id);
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

    using AccumComplex = Kokkos::complex<double>;
    if (state_vector_bra.n_qubits() != state_vector_ket.n_qubits()) {
        throw std::runtime_error(
            "Operator::get_transition_amplitude: n_qubits of state_vector_bra and "
            "state_vector_ket must be same");
    }
    std::uint64_t nterms = _terms.size();
    std::uint64_t dim = state_vector_bra.dim();
    AccumComplex res;
    Kokkos::parallel_reduce(
        "get_transition_amplitude",
        Kokkos::MDRangePolicy<internal::SpaceType<internal::Space>, Kokkos::Rank<2>>(
            {0, 0}, {nterms, (dim + 1) >> 1}),
        KOKKOS_CLASS_LAMBDA(std::uint64_t term_id, std::uint64_t state_idx, AccumComplex & res_lcl) {
            auto bit_flip_mask = _terms[term_id]._bit_flip_mask;
            auto phase_flip_mask = _terms[term_id]._phase_flip_mask;
            ComplexType coef = _terms[term_id]._coef;
            if (bit_flip_mask == 0) {
                if (dim == 1) {
                    res_lcl += internal::to_complex_double(
                        coef * internal::conj(state_vector_bra._raw[0]) * state_vector_ket._raw[0]);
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
                res_lcl += internal::to_complex_double(coef * (tmp1 + tmp2));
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
                res_lcl += internal::to_complex_double(coef * (tmp1 + tmp2));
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

    using AccumComplex = Kokkos::complex<double>;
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
            AccumComplex res = 0;
            std::uint64_t batch_id = team.league_rank();
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadMDRange(team, nterms, ((dim + 1) >> 1)),
                [&](std::uint64_t term_id, std::uint64_t state_idx, AccumComplex& res_lcl) {
                    auto bit_flip_mask = _terms[term_id]._bit_flip_mask;
                    auto phase_flip_mask = _terms[term_id]._phase_flip_mask;
                    ComplexType coef = _terms[term_id]._coef;
                    if (bit_flip_mask == 0) {
                        if (dim == 1) {
                            res_lcl += internal::to_complex_double(
                                coef * internal::conj(states_bra._raw(batch_id, 0)) *
                                states_ket._raw(batch_id, 0));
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
                        res_lcl += internal::to_complex_double(coef * (tmp1 + tmp2));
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
                        res_lcl += internal::to_complex_double(coef * (tmp1 + tmp2));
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
    double mu = 0.;
    for (const auto& term : get_terms()) mu += std::abs(term.coef().real());
    return StdComplex(mu);
}

namespace {
template <Precision Prec, ExecutionSpace Space>
double validate_ground_state_input(const Operator<Prec, Space>& op,
                                   const StateVector<Prec, Space>& initial_state,
                                   std::uint64_t iter_count,
                                   std::optional<StdComplex> mu,
                                   std::optional<double> tolerance) {
    if (!op.n_terms() || !op.is_hermitian()) {
        throw std::runtime_error("Ground state solver requires a nonempty Hermitian operator.");
    }
    if (!iter_count) throw std::invalid_argument("Ground state solver requires iterations > 0.");
    if (mu && (!std::isfinite(mu->real()) || !std::isfinite(mu->imag()))) {
        throw std::invalid_argument("Ground state solver requires a finite shift.");
    }
    if (tolerance && (!std::isfinite(*tolerance) || *tolerance <= 0.)) {
        throw std::invalid_argument("Ground state solver requires a positive finite tolerance.");
    }
    if (initial_state.dim() == 0) {
        throw std::invalid_argument("Ground state solver requires an initialized state.");
    }
    double bound = 0.;
    for (const auto& term : op.get_terms()) {
        const auto coef = term.coef();
        if (!std::isfinite(coef.real()) || !std::isfinite(coef.imag())) {
            throw std::invalid_argument("Ground state solver requires finite coefficients.");
        }
        bound += std::abs(coef.real());
    }
    if (!std::isfinite(bound)) {
        throw std::invalid_argument("Ground state solver requires a finite operator bound.");
    }
    return bound;
}

template <Precision Prec>
constexpr double ground_state_default_tolerance() {
    if constexpr (Prec == Precision::F64) return 1e-10;
    if constexpr (Prec == Precision::F32) return 1e-5;
    return 0.05;
}

template <Precision Prec, ExecutionSpace Space>
typename Operator<Prec, Space>::GroundState ground_state_result(
    const Operator<Prec, Space>& op,
    const StateVector<Prec, Space>& state,
    StateVector<Prec, Space> residual,
    std::uint64_t iterations,
    double bound,
    double tolerance) {
    const auto eigenvalue = op.get_expectation_value(state);
    residual.add_state_vector_with_coef(-eigenvalue, state);
    double residual_squared_norm = 0.;
    if constexpr (Prec == Precision::F16 || Prec == Precision::BF16) {
        // Squaring in the state precision can underflow before the sum.
        float squared_norm = 0.f;
        Kokkos::parallel_reduce(
            "ground_state_residual_squared_norm",
            Kokkos::RangePolicy<internal::SpaceType<Space>>(0, residual.dim()),
            KOKKOS_LAMBDA(std::uint64_t i, float& sum) {
                const auto amplitude = residual.at_unsafe(i);
                const auto real = static_cast<float>(amplitude.real());
                const auto imag = static_cast<float>(amplitude.imag());
                sum += real * real + imag * imag;
            },
            squared_norm);
        residual_squared_norm = static_cast<double>(squared_norm);
    } else {
        residual_squared_norm = residual.get_squared_norm();
    }
    const double residual_norm = std::sqrt(residual_squared_norm);
    const bool converged =
        std::isfinite(residual_norm) && residual_norm <= tolerance * (bound > 0. ? bound : 1.);
    return {eigenvalue, state, residual_norm, iterations, converged};
}
}  // namespace

template <>
Operator<internal::Prec, internal::Space>::GroundState
Operator<internal::Prec, internal::Space>::solve_ground_state_by_power_method(
    const StateVector<internal::Prec, internal::Space>& initial_state,
    std::uint64_t iter_count,
    std::optional<StdComplex> mu,
    std::optional<double> tolerance) const {
    const double bound =
        validate_ground_state_input(*this, initial_state, iter_count, mu, tolerance);
    const double tol = tolerance.value_or(ground_state_default_tolerance<internal::Prec>());
    const StdComplex shift = mu.value_or(StdComplex(bound));
    auto state = initial_state.copy();
    state.normalize();
    for (std::uint64_t i = 0;; ++i) {
        auto next = state.copy();
        apply_to_state(next);
        const bool exhausted = i == iter_count;
        auto result = ground_state_result(
            *this, state, exhausted ? std::move(next) : next.copy(), i, bound, tol);
        if (result.converged || exhausted) return result;
        next.add_state_vector_with_coef(-shift, state);
        next.normalize();
        state = next;
    }
}

template <>
Operator<internal::Prec, internal::Space>::GroundState
Operator<internal::Prec, internal::Space>::solve_ground_state_by_arnoldi_method(
    const StateVector<internal::Prec, internal::Space>& initial_state,
    std::uint64_t iter_count,
    std::optional<StdComplex> mu,
    std::optional<double> tolerance) const {
    const double bound =
        validate_ground_state_input(*this, initial_state, iter_count, mu, tolerance);
    if (mu && mu->imag() != 0.) {
        throw std::invalid_argument("Arnoldi method requires a real shift.");
    }
    const double tol = tolerance.value_or(ground_state_default_tolerance<internal::Prec>());
    const std::uint64_t count = std::min(iter_count, initial_state.dim());
    std::vector<StateVector<internal::Prec, internal::Space>> krylov_space_basis;
    krylov_space_basis.reserve(count);
    krylov_space_basis.push_back(initial_state.copy());
    krylov_space_basis.back().normalize();
    ComplexMatrix hessenberg_matrix = ComplexMatrix::Zero(count, count);
    std::uint64_t effective_iter_count = count;
    constexpr double epsilon = [] {
        if constexpr (internal::Prec == Precision::F64)
            return std::numeric_limits<double>::epsilon();
        if constexpr (internal::Prec == Precision::F32)
            return static_cast<double>(std::numeric_limits<float>::epsilon());
        return 0.;
    }();
    for (std::uint64_t i = 0; i < count; ++i) {
        auto state = krylov_space_basis.back().copy();
        // A real shift does not change the Krylov space; omitting it avoids cancellation.
        apply_to_state(state);
        for (int pass = 0; pass < 2; ++pass) {
            for (std::uint64_t j = 0; j <= i; ++j) {
                const auto coef = internal::inner_product<internal::Prec, internal::Space>(
                    krylov_space_basis[j]._raw, state._raw);
                hessenberg_matrix(j, i) += static_cast<StdComplex>(coef);
                state.add_state_vector_with_coef(-coef, krylov_space_basis[j]);
            }
        }
        const double norm = std::sqrt(state.get_squared_norm());
        if (!std::isfinite(norm)) throw std::runtime_error("Non-finite Krylov norm.");
        if (i + 1 == count || norm <= 10. * epsilon * bound) {
            effective_iter_count = i + 1;
            break;
        }
        hessenberg_matrix(i + 1, i) = norm;
        state.multiply_coef(1. / norm);
        krylov_space_basis.push_back(state);
    }
    Eigen::SelfAdjointEigenSolver<ComplexMatrix> solver(
        hessenberg_matrix.topLeftCorner(effective_iter_count, effective_iter_count));
    if (solver.info() != Eigen::ComputationInfo::Success)
        throw std::runtime_error("Krylov eigenvalue solver failed.");
    auto state =
        StateVector<internal::Prec, internal::Space>::uninitialized_state(initial_state.n_qubits());
    state.set_zero_norm_state();
    for (std::uint64_t i = 0; i < effective_iter_count; ++i) {
        state.add_state_vector_with_coef(solver.eigenvectors()(i, 0), krylov_space_basis[i]);
    }
    state.normalize();
    auto applied = state.copy();
    apply_to_state(applied);
    return ground_state_result(*this, state, std::move(applied), effective_iter_count, bound, tol);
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
