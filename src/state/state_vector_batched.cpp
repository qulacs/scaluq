#include <algorithm>
#include <scaluq/prec_space.hpp>
#include <scaluq/state/state_vector_batched.hpp>
#include <scaluq/util/device_random.hpp>
#include <scaluq/util/math.hpp>
#include <type_traits>

#include "sampling.hpp"

namespace scaluq {

// バッチサイズが小さいときに view_state_vector_at を呼ぶと，Alignment
// が崩れて実行時エラーになる．各 batch の先頭を 64 byte 境界に揃える
template <Precision Prec>
static Kokkos::LayoutStride make_aligned_batched_layout(std::uint64_t batch_size,
                                                        std::uint64_t dim) {
    constexpr std::uint64_t alignment_bytes = 64;
    constexpr std::uint64_t min_stride = alignment_bytes / sizeof(internal::Complex<Prec>);
    const std::uint64_t stride = std::max(dim, min_stride);
    return Kokkos::LayoutStride(batch_size, stride, dim, 1);
}

template <Precision Prec, ExecutionSpace Space>
StateVectorBatched<Prec, Space>::StateVectorBatched(std::uint64_t batch_size,
                                                    std::uint64_t n_qubits)
    : _batch_size(batch_size),
      _n_qubits(n_qubits),
      _dim(1ULL << _n_qubits),
      _raw(Kokkos::ViewAllocateWithoutInitializing("states"),
           make_aligned_batched_layout<Prec>(_batch_size, _dim)) {
    set_zero_state();
}

template <Precision Prec, ExecutionSpace Space>
void StateVectorBatched<Prec, Space>::set_state_vector(const StateVector<Prec, Space>& state) {
    if (_raw.extent(1) != state._raw.extent(0)) [[unlikely]] {
        throw std::runtime_error(
            "Error: StateVectorBatched::set_state_vector(const StateVector&): Dimensions of "
            "source and destination views do not match.");
    }
    const auto input = state._raw;
    const auto output = _raw;
    const auto n_qubits = _n_qubits;
    const auto basis_mask = _dim - 1;
    const auto* input_data = input.data();
    Kokkos::parallel_for(
        "set_state_vector",
        Kokkos::RangePolicy<ExecutionSpaceType>(0, flat_dim()),
        KOKKOS_LAMBDA(std::uint64_t idx) {
            const auto b = idx >> n_qubits;
            const auto i = idx & basis_mask;
            // A source row in this batch must stay read-only during the broadcast.
            if (&output(b, 0) != input_data) {
                output(b, i) = input(i);
            }
        });
}

template <Precision Prec, ExecutionSpace Space>
void StateVectorBatched<Prec, Space>::set_state_vector_at(std::uint64_t batch_id,
                                                          const StateVector<Prec, Space>& state) {
    if (batch_id >= _batch_size) [[unlikely]] {
        throw std::runtime_error(
            "Error: StateVectorBatched::set_state_vector_at(std::uint64_t, const StateVector&): "
            "batch_id must be smaller than batch_size");
    }
    if (_raw.extent(1) != state._raw.extent(0)) [[unlikely]] {
        throw std::runtime_error(
            "Error: StateVectorBatched::set_state_vector(std::uint64_t, const StateVector&): "
            "Dimensions of source and destination views do not match.");
    }
    Kokkos::parallel_for(
        "set_state_vector_at",
        Kokkos::RangePolicy<internal::SpaceType<Space>>(0, _dim),
        KOKKOS_CLASS_LAMBDA(std::uint64_t i) { _raw(batch_id, i) = state._raw(i); });
}

template <Precision Prec, ExecutionSpace Space>
StateVector<Prec, Space> StateVectorBatched<Prec, Space>::view_state_vector_at(
    std::uint64_t batch_id) {
    if (batch_id >= _batch_size) [[unlikely]] {
        throw std::runtime_error(
            "Error: StateVectorBatched::view_state_vector_at(std::uint64_t): "
            "batch_id must be smaller than batch_size");
    }
    return StateVector<Prec, Space>(Kokkos::subview(_raw, batch_id, Kokkos::ALL()));
}

template <Precision Prec, ExecutionSpace Space>
StateVector<Prec, Space> StateVectorBatched<Prec, Space>::get_state_vector_at(
    std::uint64_t batch_id) const {
    if (batch_id >= _batch_size) [[unlikely]] {
        throw std::runtime_error(
            "Error: StateVectorBatched::get_state_vector_at(std::uint64_t): "
            "batch_id must be smaller than batch_size");
    }
    auto ret = StateVector<Prec, Space>::uninitialized_state(_n_qubits);
    Kokkos::parallel_for(
        "get_state_vector_at",
        Kokkos::RangePolicy<internal::SpaceType<Space>>(0, _dim),
        KOKKOS_CLASS_LAMBDA(std::uint64_t i) { ret._raw(i) = _raw(batch_id, i); });
    return ret;
}

template <Precision Prec, ExecutionSpace Space>
void StateVectorBatched<Prec, Space>::set_computational_basis(std::uint64_t basis) {
    if (basis >= _dim) [[unlikely]] {
        throw std::runtime_error(
            "Error: StateVectorBatched::set_computational_basis(std::uint64_t): "
            "index of computational basis must be smaller than 2^qubit_count");
    }
    // First-touch pages in the same logical order as the flat gate kernels.
    Kokkos::parallel_for(
        "set_computational_basis",
        Kokkos::RangePolicy<ExecutionSpaceType>(0, flat_dim()),
        KOKKOS_CLASS_LAMBDA(std::uint64_t idx) { at_unsafe(idx) = ((idx & (_dim - 1)) == basis); });
}

template <Precision Prec, ExecutionSpace Space>
void StateVectorBatched<Prec, Space>::set_zero_norm_state() {
    Kokkos::deep_copy(_raw, 0.);
}

template <Precision Prec, ExecutionSpace Space>
void StateVectorBatched<Prec, Space>::set_Haar_random_state(bool set_same_state,
                                                            std::optional<std::uint64_t> seed) {
    *this = Haar_random_state(_batch_size, _n_qubits, set_same_state, seed);
}

template <Precision Prec, ExecutionSpace Space>
std::vector<std::vector<std::uint64_t>> StateVectorBatched<Prec, Space>::sampling(
    std::uint64_t sampling_count, std::optional<std::uint64_t> seed) const {
    const auto amplitudes = _raw;
    using Accum = internal::DeviceReductionFloat<Space>;
    return internal::sample_probabilities<Space>(
        _batch_size, _dim, sampling_count, seed, KOKKOS_LAMBDA(std::uint64_t b, std::uint64_t i) {
            const Accum re = static_cast<Accum>(amplitudes(b, i).real());
            const Accum im = static_cast<Accum>(amplitudes(b, i).imag());
            return re * re + im * im;
        });
}

template <Precision Prec, ExecutionSpace Space>
StateVectorBatched<Prec, Space> StateVectorBatched<Prec, Space>::Haar_random_state(
    std::uint64_t batch_size,
    std::uint64_t n_qubits,
    bool set_same_state,
    std::optional<std::uint64_t> seed) {
    auto states(StateVectorBatched<Prec, Space>::uninitialized_state(batch_size, n_qubits));
    if (batch_size == 0) return states;
    std::uint64_t actual_seed = internal::resolve_seed(seed);
    internal::RandomSource<ExecutionSpaceType> rand_src(actual_seed);
    if (set_same_state) {
        states.set_state_vector(StateVector<Prec, Space>::Haar_random_state(n_qubits, actual_seed));
    } else {
        Kokkos::parallel_for(
            "Haar_random_state",
            Kokkos::RangePolicy<ExecutionSpaceType>(0, states.flat_dim()),
            KOKKOS_LAMBDA(std::uint64_t idx) {
                auto rand_gen = rand_src.get(idx, internal::RANDOM_STREAM_HAAR);
                states.at_unsafe(idx) = ComplexType(internal::standard_normal<FloatType>(rand_gen),
                                                    internal::standard_normal<FloatType>(rand_gen));
                rand_src.release(rand_gen);
            });
        states.normalize();
    }
    return states;
}

template <Precision Prec, ExecutionSpace Space>
StateVectorBatched<Prec, Space> StateVectorBatched<Prec, Space>::uninitialized_state(
    std::uint64_t batch_size, std::uint64_t n_qubits) {
    StateVectorBatched states;
    states._n_qubits = n_qubits;
    states._dim = 1ULL << n_qubits;
    states._batch_size = batch_size;
    states._raw = typename StateVectorBatched<Prec, Space>::RawView(
        Kokkos::ViewAllocateWithoutInitializing("states"),
        make_aligned_batched_layout<Prec>(states._batch_size, states._dim));
    return states;
}

template <Precision Prec, ExecutionSpace Space>
std::vector<std::vector<StdComplex>> StateVectorBatched<Prec, Space>::get_amplitudes() const {
    Kokkos::View<ComplexType**, Kokkos::LayoutRight, internal::SpaceType<Space>> device_contiguous(
        "device_contiguous", _batch_size, _dim);
    Kokkos::deep_copy(device_contiguous, _raw);
    auto view_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), device_contiguous);
    std::vector vv(_raw.extent(0), std::vector(_raw.extent(1), StdComplex(0.)));
    for (size_t i = 0; i < view_h.extent(0); ++i) {
        for (size_t j = 0; j < view_h.extent(1); ++j) {
            vv[i][j] = static_cast<StdComplex>(view_h(i, j));
        }
    }
    return vv;
}

template <Precision Prec, ExecutionSpace Space>
std::vector<double> StateVectorBatched<Prec, Space>::get_squared_norm() const {
    using Accum = internal::DeviceReductionFloat<Space>;
    Kokkos::View<Accum*, internal::SpaceType<Space>> norms(
        Kokkos::ViewAllocateWithoutInitializing("norms"), _batch_size);
    Kokkos::parallel_for(
        "get_squared_norm",
        Kokkos::TeamPolicy<internal::SpaceType<Space>>(
            internal::SpaceType<Space>(), _batch_size, Kokkos::AUTO),
        KOKKOS_CLASS_LAMBDA(
            const Kokkos::TeamPolicy<internal::SpaceType<Space>>::TeamPolicy::member_type& team) {
            Accum nrm{0.0f};
            std::uint64_t batch_id = team.league_rank();
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, _dim),
                [&](const std::uint64_t& i, Accum& lcl) {
                    lcl += static_cast<Accum>(internal::squared_norm(_raw(batch_id, i)));
                },
                internal::Sum<Accum, Space>(nrm));
            team.team_barrier();
            Kokkos::single(Kokkos::PerTeam(team), [&] { norms[batch_id] = nrm; });
        });
    const auto host = internal::convert_view_to_vector<Accum, Space>(norms);
    return {host.begin(), host.end()};
}

template <Precision Prec, ExecutionSpace Space>
void StateVectorBatched<Prec, Space>::normalize() {
    using Accum = internal::DeviceReductionFloat<Space>;
    for (const double norm : get_squared_norm()) {
        if (!std::isfinite(norm) || norm <= 0.) {
            throw std::invalid_argument(
                "Cannot normalize a batch containing non-finite or zero norm.");
        }
    }

    Kokkos::parallel_for(
        "normalize",
        Kokkos::TeamPolicy<internal::SpaceType<Space>>(
            internal::SpaceType<Space>(), _batch_size, Kokkos::AUTO),
        KOKKOS_CLASS_LAMBDA(
            const Kokkos::TeamPolicy<internal::SpaceType<Space>>::TeamPolicy::member_type& team) {
            Accum nrm{0.0f};
            std::uint64_t batch_id = team.league_rank();
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, _dim),
                [&](const std::uint64_t& i, Accum& lcl) {
                    lcl += static_cast<Accum>(internal::squared_norm(_raw(batch_id, i)));
                },
                internal::Sum<Accum, Space>(nrm));
            team.team_barrier();
            const auto norm = static_cast<FloatType>(Kokkos::sqrt(nrm));
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, _dim),
                                 [&](const std::uint64_t& i) { _raw(batch_id, i) /= norm; });
        });
}

template <Precision Prec, ExecutionSpace Space>
std::vector<double> StateVectorBatched<Prec, Space>::get_zero_probability(
    std::uint64_t target_qubit_index) const {
    using Accum = internal::DeviceReductionFloat<Space>;
    if (target_qubit_index >= _n_qubits) {
        throw std::runtime_error(
            "Error: StateVectorBatched::get_zero_probability(std::uint64_t): index "
            "of target qubit must be smaller than qubit_count");
    }
    Kokkos::View<Accum*, internal::SpaceType<Space>> probs("probs", _batch_size);
    Kokkos::parallel_for(
        "get_zero_probability",
        Kokkos::TeamPolicy<internal::SpaceType<Space>>(
            internal::SpaceType<Space>(), _batch_size, Kokkos::AUTO),
        KOKKOS_CLASS_LAMBDA(
            const Kokkos::TeamPolicy<internal::SpaceType<Space>>::TeamPolicy::member_type& team) {
            Accum sum{0.0f};
            std::uint64_t batch_id = team.league_rank();
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, _dim >> 1),
                [&](std::uint64_t i, Accum& lsum) {
                    std::uint64_t basis_0 =
                        internal::insert_zero_to_basis_index(i, target_qubit_index);
                    lsum += static_cast<Accum>(internal::squared_norm(_raw(batch_id, basis_0)));
                },
                internal::Sum<Accum, Space>(sum));
            team.team_barrier();
            Kokkos::single(Kokkos::PerTeam(team), [&] { probs[batch_id] = sum; });
        });
    const auto host = internal::convert_view_to_vector<Accum, Space>(probs);
    return {host.begin(), host.end()};
}

template <Precision Prec, ExecutionSpace Space>
std::vector<double> StateVectorBatched<Prec, Space>::get_marginal_probability(
    const std::vector<std::uint64_t>& measured_values) const {
    using Accum = internal::DeviceReductionFloat<Space>;
    if (measured_values.size() != _n_qubits) {
        throw std::runtime_error(
            "Error: StateVectorBatched::get_marginal_probability(const "
            "vector<std::uint64_t>&): the length of measured_values must be equal to "
            "qubit_count");
    }

    std::vector<std::uint64_t> target_index;
    std::vector<std::uint64_t> target_value;
    for (std::uint64_t i = 0; i < measured_values.size(); ++i) {
        std::uint64_t measured_value = measured_values[i];
        if (measured_value == 0 || measured_value == 1) {
            target_index.push_back(i);
            target_value.push_back(measured_value);
        } else if (measured_value != StateVector<Prec, Space>::UNMEASURED) {
            throw std::runtime_error(
                "Error:StateVectorBatched::get_marginal_probability(const "
                "vector<std::uint64_t>&): Invalid qubit state specified. Each qubit state must "
                "be 0, 1, or StateVector::UNMEASURED.");
        }
    }

    auto target_index_d = internal::convert_vector_to_view<std::uint64_t, Space>(target_index);
    auto target_value_d = internal::convert_vector_to_view<std::uint64_t, Space>(target_value);
    Kokkos::View<Accum*, internal::SpaceType<Space>> probs("probs", _batch_size);
    Kokkos::parallel_for(
        "get_marginal_probability",
        Kokkos::TeamPolicy<internal::SpaceType<Space>>(
            internal::SpaceType<Space>(), _batch_size, Kokkos::AUTO),
        KOKKOS_CLASS_LAMBDA(
            const Kokkos::TeamPolicy<internal::SpaceType<Space>>::TeamPolicy::member_type& team) {
            Accum sum{0.0f};
            std::uint64_t batch_id = team.league_rank();
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, _dim >> target_index_d.size()),
                [&](std::uint64_t i, Accum& lsum) {
                    std::uint64_t basis = i;
                    for (std::uint64_t cursor = 0; cursor < target_index_d.size(); cursor++) {
                        std::uint64_t insert_index = target_index_d[cursor];
                        basis = internal::insert_zero_to_basis_index(basis, insert_index);
                        basis ^= target_value_d[cursor] << insert_index;
                    }
                    lsum += static_cast<Accum>(internal::squared_norm(_raw(batch_id, basis)));
                },
                internal::Sum<Accum, Space>(sum));
            team.team_barrier();
            Kokkos::single(Kokkos::PerTeam(team), [&] { probs[batch_id] = sum; });
        });
    const auto host = internal::convert_view_to_vector<Accum, Space>(probs);
    return {host.begin(), host.end()};
}

template <Precision Prec, ExecutionSpace Space>
std::vector<double> StateVectorBatched<Prec, Space>::get_computational_basis_entropy() const {
    using Accum = internal::DeviceReductionFloat<Space>;
    Kokkos::View<Accum*, internal::SpaceType<Space>> ents("ents", _batch_size);
    Kokkos::parallel_for(
        "get_computational_basis_entropy",
        Kokkos::TeamPolicy<internal::SpaceType<Space>>(
            internal::SpaceType<Space>(), _batch_size, Kokkos::AUTO),
        KOKKOS_CLASS_LAMBDA(
            const Kokkos::TeamPolicy<internal::SpaceType<Space>>::TeamPolicy::member_type& team) {
            Accum sum{0.0f};
            std::uint64_t batch_id = team.league_rank();
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, _dim),
                [&](std::uint64_t idx, Accum& lsum) {
                    const FloatType prob = internal::squared_norm(_raw(batch_id, idx));
                    if (prob > FloatType{0.0f})
                        lsum += static_cast<Accum>(-prob * internal::log2(prob));
                },
                internal::Sum<Accum, Space>(sum));
            team.team_barrier();
            Kokkos::single(Kokkos::PerTeam(team), [&] { ents[batch_id] = sum; });
        });
    const auto host = internal::convert_view_to_vector<Accum, Space>(ents);
    return {host.begin(), host.end()};
}

template <Precision Prec, ExecutionSpace Space>
void StateVectorBatched<Prec, Space>::add_state_vector_with_coef(const StdComplex& coef,
                                                                 const StateVectorBatched& states) {
    if (n_qubits() != states.n_qubits() || batch_size() != states.batch_size()) [[unlikely]] {
        throw std::runtime_error(
            "Error: StateVectorBatched::add_state_vector(const StateVectorBatched&): invalid "
            "states");
    }
    const ComplexType weight(coef);
    const auto input = states._raw;
    Kokkos::parallel_for(
        "add_state_vector_with_coef",
        Kokkos::RangePolicy<ExecutionSpaceType>(0, flat_dim()),
        KOKKOS_CLASS_LAMBDA(std::uint64_t idx) {
            at_unsafe(idx) += weight * input(idx >> _n_qubits, idx & (_dim - 1));
        });
}

template <Precision Prec, ExecutionSpace Space>
void StateVectorBatched<Prec, Space>::multiply_coef(const StdComplex& coef) {
    const ComplexType weight(coef);
    Kokkos::parallel_for(
        "multiply_coef",
        Kokkos::RangePolicy<ExecutionSpaceType>(0, flat_dim()),
        KOKKOS_CLASS_LAMBDA(std::uint64_t idx) { at_unsafe(idx) *= weight; });
}

template <Precision Prec, ExecutionSpace Space>
void StateVectorBatched<Prec, Space>::multiply_coef(const std::vector<StdComplex>& coefs) {
    if (coefs.size() != _batch_size) {
        throw std::invalid_argument("multiply_coef: coefficient count must equal batch size");
    }
    if (_batch_size == 0) return;
    auto weights = internal::convert_vector_to_view<ComplexType, Space>(
        std::vector<ComplexType>(coefs.begin(), coefs.end()));
    Kokkos::parallel_for(
        "multiply_batch_coefs",
        Kokkos::RangePolicy<ExecutionSpaceType>(0, flat_dim()),
        KOKKOS_CLASS_LAMBDA(std::uint64_t idx) { at_unsafe(idx) *= weights(idx >> _n_qubits); });
}

template <Precision Prec, ExecutionSpace Space>
void StateVectorBatched<Prec, Space>::add_state_vector_with_coef(
    const std::vector<StdComplex>& coefs, const StateVectorBatched& states) {
    if (coefs.size() != _batch_size || states.batch_size() != _batch_size ||
        states.n_qubits() != _n_qubits) {
        throw std::invalid_argument("add_state_vector_with_coef: batch dimensions must match");
    }
    if (_batch_size == 0) return;
    auto weights = internal::convert_vector_to_view<ComplexType, Space>(
        std::vector<ComplexType>(coefs.begin(), coefs.end()));
    auto input = states._raw;
    Kokkos::parallel_for(
        "add_batch_coefs",
        Kokkos::RangePolicy<ExecutionSpaceType>(0, flat_dim()),
        KOKKOS_CLASS_LAMBDA(std::uint64_t idx) {
            const auto b = idx >> _n_qubits;
            const auto i = idx & (_dim - 1);
            _raw(b, i) += weights(b) * input(b, i);
        });
}

template <Precision Prec, ExecutionSpace Space>
StateVector<Prec, Space> StateVectorBatched<Prec, Space>::get_linear_combination(
    const std::vector<StdComplex>& coefs) const {
    if (coefs.size() != _batch_size) {
        throw std::invalid_argument(
            "get_linear_combination: coefficient count must equal batch size");
    }
    auto result = StateVector<Prec, Space>::uninitialized_state(_n_qubits);
    if (_batch_size == 0) {
        result.set_zero_norm_state();
        return result;
    }
    using AccFloat = std::conditional_t<Prec == Precision::F64, double, float>;
    using AccComplex = Kokkos::complex<AccFloat>;
    std::vector<AccComplex> host_weights;
    host_weights.reserve(coefs.size());
    for (const auto& coef : coefs) host_weights.emplace_back(coef.real(), coef.imag());
    auto weights = internal::convert_vector_to_view<AccComplex, Space>(host_weights);
    auto raw = _raw;
    const auto batch_size = _batch_size;
    Kokkos::parallel_for(
        "batch_linear_combination",
        Kokkos::RangePolicy<ExecutionSpaceType>(0, _dim),
        KOKKOS_LAMBDA(std::uint64_t i) {
            AccComplex sum(0, 0);
            for (std::uint64_t b = 0; b < batch_size; ++b) {
                const auto value = raw(b, i);
                sum += weights(b) * AccComplex(static_cast<AccFloat>(value.real()),
                                               static_cast<AccFloat>(value.imag()));
            }
            result._raw(i) = ComplexType(sum.real(), sum.imag());
        });
    return result;
}

template <Precision Prec, ExecutionSpace Space>
std::vector<StdComplex> StateVectorBatched<Prec, Space>::inner_product(
    const StateVectorBatched& bra, const StateVectorBatched& ket) {
    if (bra.batch_size() != ket.batch_size() || bra.n_qubits() != ket.n_qubits()) {
        throw std::invalid_argument("inner_product: batch dimensions must match");
    }
    if (bra.batch_size() == 0) return {};
#ifdef SCALUQ_NO_DEVICE_DOUBLE
    if constexpr (Space == ExecutionSpace::Default) {
        // This API accumulates products in double even for FP32 state vectors.
        const auto host_bra = bra.copy_to_host_space();
        const auto host_ket = ket.copy_to_host_space();
        return StateVectorBatched<Prec, ExecutionSpace::Host>::inner_product(host_bra, host_ket);
    }
#endif
    using Accum = internal::DeviceReductionFloat<Space>;
    using AccComplex = Kokkos::complex<Accum>;
    Kokkos::View<AccComplex*, ExecutionSpaceType> result("batch_inner_products", bra.batch_size());
    const auto dim = bra.dim();
    auto bra_raw = bra._raw;
    auto ket_raw = ket._raw;
    Kokkos::parallel_for(
        "batch_inner_product",
        Kokkos::TeamPolicy<ExecutionSpaceType>(bra.batch_size(), Kokkos::AUTO),
        KOKKOS_LAMBDA(const typename Kokkos::TeamPolicy<ExecutionSpaceType>::member_type& team) {
            const auto b = team.league_rank();
            AccComplex sum(0, 0);
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, dim),
                [&](std::uint64_t i, AccComplex& local) {
                    const auto product = internal::conj(bra_raw(b, i)) * ket_raw(b, i);
                    local += internal::to_reduction_complex<Accum>(product);
                },
                internal::Sum<AccComplex, Space>(sum));
            Kokkos::single(Kokkos::PerTeam(team), [&] { result(b) = sum; });
        });
    auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), result);
    std::vector<StdComplex> output(bra.batch_size());
    for (std::size_t b = 0; b < output.size(); ++b)
        output[b] = StdComplex(host(b).real(), host(b).imag());
    return output;
}

namespace internal {

template <class Exec, class InputView, class OutputView>
static void copy_batched_views(const InputView& input,
                               const OutputView& output,
                               std::uint64_t n_qubits,
                               std::uint64_t dim,
                               std::uint64_t flat_dim) {
    const auto basis_mask = dim - 1;
    const Exec exec;
    Kokkos::parallel_for(
        "copy_batched_views",
        Kokkos::RangePolicy<Exec>(exec, 0, flat_dim),
        KOKKOS_LAMBDA(std::uint64_t idx) {
            const auto b = idx >> n_qubits;
            const auto i = idx & basis_mask;
            output(b, i) = input(b, i);
        });
    // Like two-argument Kokkos::deep_copy, complete the copy before returning.
    exec.fence();
}

template <ExecutionSpace DestSpace, Precision Prec, ExecutionSpace Space>
static StateVectorBatched<Prec, DestSpace> copy_to_space(
    const StateVectorBatched<Prec, Space>& source) {
    auto dest = StateVectorBatched<Prec, DestSpace>::uninitialized_state(source.batch_size(),
                                                                         source.n_qubits());
    if (source.batch_size() == 0) return dest;

    using SourceExec = SpaceType<Space>;
    using DestExec = SpaceType<DestSpace>;
    if constexpr (std::is_same_v<typename SourceExec::memory_space,
                                 typename DestExec::memory_space>) {
        if constexpr (!std::is_same_v<SourceExec, DestExec>) SourceExec{}.fence();
        copy_batched_views<DestExec>(
            source._raw, dest._raw, source.n_qubits(), source.dim(), source.flat_dim());
    } else {
        using Value = Complex<Prec>;
        Kokkos::View<Value**, Kokkos::LayoutRight, SourceExec> source_contiguous(
            Kokkos::ViewAllocateWithoutInitializing("source_contiguous"),
            source.batch_size(),
            source.dim());
        copy_batched_views<SourceExec>(
            source._raw, source_contiguous, source.n_qubits(), source.dim(), source.flat_dim());
        Kokkos::View<Value**, Kokkos::LayoutRight, DestExec> dest_contiguous(
            Kokkos::ViewAllocateWithoutInitializing("destination_contiguous"),
            source.batch_size(),
            source.dim());
        Kokkos::deep_copy(dest_contiguous, source_contiguous);
        copy_batched_views<DestExec>(
            dest_contiguous, dest._raw, source.n_qubits(), source.dim(), source.flat_dim());
    }
    return dest;
}

}  // namespace internal

template <Precision Prec, ExecutionSpace Space>
void StateVectorBatched<Prec, Space>::load(const std::vector<std::vector<StdComplex>>& states) {
    if (states.size() != _batch_size) {
        throw std::runtime_error(
            "Error: StateVectorBatched::load(const std::vector<std::vector<Complex<Prec>>>&): "
            "invalid batch_size");
    }
    for (std::uint64_t b = 0; b < states.size(); ++b) {
        if (states[b].size() != _dim) {
            throw std::runtime_error(
                "Error: "
                "StateVectorBatched::load(const std::vector<std::vector<Complex<Prec>>>&): "
                "invalid length of state");
        }
    }

    if (_batch_size == 0) return;
    if constexpr (std::is_same_v<typename ExecutionSpaceType::memory_space, Kokkos::HostSpace>) {
        const ExecutionSpaceType exec;
        Kokkos::parallel_for("load_batched_host",
                             Kokkos::RangePolicy<ExecutionSpaceType>(exec, 0, flat_dim()),
                             [&](std::uint64_t idx) {
                                 at_unsafe(idx) = states[idx >> _n_qubits][idx & (_dim - 1)];
                             });
        exec.fence();
    } else {
        Kokkos::View<ComplexType**, Kokkos::LayoutRight, Kokkos::HostSpace> host_contiguous(
            Kokkos::ViewAllocateWithoutInitializing("host_contiguous"), _batch_size, _dim);
        for (std::uint64_t b = 0; b < _batch_size; ++b) {
            for (std::uint64_t i = 0; i < _dim; ++i) {
                host_contiguous(b, i) = states[b][i];
            }
        }
        Kokkos::View<ComplexType**, Kokkos::LayoutRight, ExecutionSpaceType> device_contiguous(
            Kokkos::ViewAllocateWithoutInitializing("device_contiguous"), _batch_size, _dim);
        Kokkos::deep_copy(device_contiguous, host_contiguous);
        internal::copy_batched_views<ExecutionSpaceType>(
            device_contiguous, _raw, _n_qubits, _dim, flat_dim());
    }
}

template <Precision Prec, ExecutionSpace Space>
void StateVectorBatched<Prec, Space>::load(const StateVectorBatched<Prec, Space>& other) {
    if (other._batch_size != _batch_size) {
        throw std::runtime_error(
            "Error: StateVectorBatched::load(const StateVectorBatched<Prec, Space>&): "
            "invalid batch_size");
    }
    if (other._dim != _dim) {
        throw std::runtime_error(
            "Error: "
            "StateVectorBatched::load(const StateVectorBatched<Prec, Space>&): "
            "invalid length of state");
    }

    Kokkos::deep_copy(_raw, other._raw);
}

template <Precision Prec, ExecutionSpace Space>
StateVectorBatched<Prec, Space> StateVectorBatched<Prec, Space>::copy() const {
    auto cp = StateVectorBatched<Prec, Space>::uninitialized_state(_batch_size, _n_qubits);
    Kokkos::deep_copy(cp._raw, _raw);
    return cp;
}

template <Precision Prec, ExecutionSpace Space>
StateVectorBatched<Prec, ExecutionSpace::Default>
StateVectorBatched<Prec, Space>::copy_to_default_space() const {
    return internal::copy_to_space<ExecutionSpace::Default>(*this);
}

template <Precision Prec, ExecutionSpace Space>
StateVectorBatched<Prec, ExecutionSpace::Host> StateVectorBatched<Prec, Space>::copy_to_host_space()
    const {
    return internal::copy_to_space<ExecutionSpace::Host>(*this);
}

template <Precision Prec, ExecutionSpace Space>
StateVector<Prec, Space> StateVectorBatched<Prec, Space>::get_reduced_state() const {
    StateVector<Prec, Space> reduced_state =
        StateVector<Prec, Space>::uninitialized_state(_n_qubits);
    Kokkos::parallel_for(
        "get_reduced_state",
        Kokkos::TeamPolicy<internal::SpaceType<Space>>(
            internal::SpaceType<Space>(), _dim, Kokkos::AUTO),
        KOKKOS_CLASS_LAMBDA(
            const Kokkos::TeamPolicy<internal::SpaceType<Space>>::member_type& team) {
            std::uint64_t i = team.league_rank();
            ComplexType sum = 0;
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, _batch_size),
                [&](std::uint64_t b, ComplexType& lsum) { lsum += _raw(b, i); },
                internal::Sum<ComplexType, Space>(sum));
            Kokkos::single(Kokkos::PerTeam(team), [&] { reduced_state._raw(i) = sum; });
        });
    return reduced_state;
}

template <Precision Prec, ExecutionSpace Space>
std::string StateVectorBatched<Prec, Space>::to_string() const {
    std::stringstream os;
    auto amp = this->get_amplitudes();

    os << "Qubit Count : " << _n_qubits << '\n';
    os << "Dimension : " << _dim << '\n';
    for (std::uint64_t b = 0; b < _batch_size; ++b) {
        os << "--------------------\n";
        os << "Batch_id : " << b << '\n';
        os << "State vector : \n";
        for (std::uint64_t i = 0; i < _dim; ++i) {
            os << "  " <<
                [](std::uint64_t n, std::uint64_t len) {
                    std::string tmp;
                    while (len--) {
                        tmp += ((n >> len) & 1) + '0';
                    }
                    return tmp;
                }(i, _n_qubits)
               << " : " << amp[b][i] << std::endl;
        }
    }
    return os.str();
}

template class StateVectorBatched<internal::Prec, internal::Space>;

}  // namespace scaluq
