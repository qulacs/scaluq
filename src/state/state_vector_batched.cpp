#include <algorithm>
#include <array>
#include <bit>
#include <scaluq/prec_space.hpp>
#include <scaluq/state/state_vector_batched.hpp>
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
    Kokkos::parallel_for(
        "set_state_vector",
        Kokkos::MDRangePolicy<internal::SpaceType<Space>, Kokkos::Rank<2>>({0, 0},
                                                                           {_batch_size, _dim}),
        KOKKOS_CLASS_LAMBDA(std::uint64_t batch_id, std::uint64_t i) {
            _raw(batch_id, i) = state._raw(i);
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
    Kokkos::deep_copy(
        ExecutionSpaceType{}, Kokkos::subview(_raw, batch_id, Kokkos::ALL()), state._raw);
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
    Kokkos::deep_copy(
        ExecutionSpaceType{}, ret._raw, Kokkos::subview(_raw, batch_id, Kokkos::ALL()));
    return ret;
}

template <Precision Prec, ExecutionSpace Space>
void StateVectorBatched<Prec, Space>::set_computational_basis(std::uint64_t basis) {
    if (basis >= _dim) [[unlikely]] {
        throw std::runtime_error(
            "Error: StateVectorBatched::set_computational_basis(std::uint64_t): "
            "index of computational basis must be smaller than 2^qubit_count");
    }
    Kokkos::parallel_for(
        "set_computational_basis",
        Kokkos::MDRangePolicy<internal::SpaceType<Space>, Kokkos::Rank<2>>({0, 0},
                                                                           {_batch_size, _dim}),
        KOKKOS_CLASS_LAMBDA(std::uint64_t b, std::uint64_t i) { _raw(b, i) = (i == basis); });
}

template <Precision Prec, ExecutionSpace Space>
void StateVectorBatched<Prec, Space>::set_zero_norm_state() {
    Kokkos::deep_copy(_raw, 0.);
}

template <Precision Prec, ExecutionSpace Space>
void StateVectorBatched<Prec, Space>::set_Haar_random_state(bool set_same_state,
                                                            std::optional<std::uint64_t> seed) {
    const auto actual_seed = internal::resolve_seed(seed);
    if (set_same_state) {
        set_state_vector(StateVector<Prec, Space>::Haar_random_state(_n_qubits, actual_seed));
    } else {
        Kokkos::Random_XorShift64_Pool<internal::SpaceType<Space>> rand_pool(actual_seed);
        const auto raw = _raw;
        Kokkos::parallel_for(
            "Haar_random_state",
            Kokkos::MDRangePolicy<internal::SpaceType<Space>, Kokkos::Rank<2>>({0, 0},
                                                                               {_batch_size, _dim}),
            KOKKOS_LAMBDA(std::uint64_t b, std::uint64_t i) {
                raw(b, i) = internal::normal_complex<Prec>(rand_pool);
            });
        normalize();
    }
}

template <Precision Prec, ExecutionSpace Space>
std::vector<std::vector<std::uint64_t>> StateVectorBatched<Prec, Space>::sampling(
    std::uint64_t sampling_count, std::optional<std::uint64_t> seed) const {
    const auto amplitudes = _raw;
    return internal::sample_probabilities<Space>(
        _batch_size, _dim, sampling_count, seed, KOKKOS_LAMBDA(std::uint64_t b, std::uint64_t i) {
            const double re = static_cast<double>(amplitudes(b, i).real());
            const double im = static_cast<double>(amplitudes(b, i).imag());
            return re * re + im * im;
        });
}

template <Precision Prec, ExecutionSpace Space>
StateVectorBatched<Prec, Space> StateVectorBatched<Prec, Space>::Haar_random_state(
    std::uint64_t batch_size,
    std::uint64_t n_qubits,
    bool set_same_state,
    std::optional<std::uint64_t> seed) {
    auto states = uninitialized_state(batch_size, n_qubits);
    states.set_Haar_random_state(set_same_state, seed);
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
    const auto to_vector = [](const auto& host_view) {
        std::vector<std::vector<StdComplex>> result;
        result.reserve(host_view.extent(0));
        for (std::uint64_t b = 0; b < host_view.extent(0); ++b) {
            const auto row = Kokkos::subview(host_view, b, Kokkos::ALL());
            result.emplace_back(row.data(), row.data() + row.extent(0));
        }
        return result;
    };

    if (std::is_same_v<typename internal::SpaceType<Space>::memory_space, Kokkos::HostSpace> ||
        _raw.span_is_contiguous()) {
        return to_vector(Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, _raw));
    }

    Kokkos::View<ComplexType**, Kokkos::LayoutRight, internal::SpaceType<Space>> device_view(
        Kokkos::ViewAllocateWithoutInitializing("device_view"), _batch_size, _dim);
    Kokkos::deep_copy(device_view, _raw);
    return to_vector(Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, device_view));
}

namespace {

template <ExecutionSpace Space, std::uint64_t Lanes = 1, class Accum = double, class Contribution>
std::vector<double> reduce_state_batches(const char* label,
                                         std::uint64_t batch_size,
                                         std::uint64_t count,
                                         Contribution contribution) {
    if (batch_size == 0) return {};

    constexpr std::uint64_t target_teams = 128;
    const auto tiles_per_state = 1 + (target_teams - 1) / batch_size;
    const auto desired_width = 1 + (count - 1) / tiles_per_state;
    // The number of contributions is a power of two, so all tiles have the same width.
    const auto width =
        std::min(count, std::bit_ceil(std::clamp<std::uint64_t>(desired_width, 4096, 16384)));
    const auto tile_count = count / width;

    using ExecSpace = internal::SpaceType<Space>;
    using TeamPolicy = Kokkos::TeamPolicy<ExecSpace>;
    using ResultView = Kokkos::View<double*, ExecSpace>;
    const ResultView partials(Kokkos::ViewAllocateWithoutInitializing(label),
                              batch_size * tile_count);
    Kokkos::parallel_for(
        label,
        TeamPolicy(batch_size * tile_count, Kokkos::AUTO),
        KOKKOS_LAMBDA(const typename TeamPolicy::member_type& team) {
            const auto rank = static_cast<std::uint64_t>(team.league_rank());
            const auto batch = rank / tile_count;
            const auto begin = rank % tile_count * width;
            Accum sum{0.};
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, begin / Lanes, (begin + width) / Lanes),
                [&](std::uint64_t i, Accum& local) {
                    local = local + contribution(batch, i * Lanes);
                },
                internal::Sum<Accum, Space>(sum));
            Kokkos::single(Kokkos::PerTeam(team), [&] {
                auto& partial = partials(rank);
                if constexpr (std::is_same_v<Accum, double>)
                    partial = sum;
#if (defined(KOKKOS_ARCH_AVX2) || defined(KOKKOS_ARCH_AVX512XEON)) && !defined(__CUDACC__)
                else
                    partial = Kokkos::Experimental::reduce(sum);
#endif
            });
        });

    auto result = partials;
    if (tile_count > 1) {
        result = ResultView(Kokkos::ViewAllocateWithoutInitializing("batch_sums"), batch_size);
        Kokkos::parallel_for(
            "sum_batch_tiles",
            Kokkos::RangePolicy<ExecSpace>(0, batch_size),
            KOKKOS_LAMBDA(std::uint64_t batch) {
                const auto begin = batch * tile_count;
                double sum = 0.;
                for (std::uint64_t tile = 0; tile < tile_count; ++tile)
                    sum += partials(begin + tile);
                result(batch) = sum;
            });
    }
    return internal::convert_view_to_vector<double, Space>(result);
}

template <Precision Prec, ExecutionSpace Space, class RawView, class Basis>
std::vector<double> reduce_batch_probabilities(const char* label,
                                               std::uint64_t batch_size,
                                               std::uint64_t count,
                                               std::uint64_t fixed_mask,
                                               RawView raw,
                                               Basis basis_index) {
    if constexpr (internal::supports_simd<Prec, Space>) {
        using Pack = internal::SimdComplex<Prec>;
        constexpr std::uint64_t lanes = Pack::complex_lanes;
        if (count >= lanes && (fixed_mask & (lanes - 1)) == 0) {
            using Accum = internal::simd_ops::Simd<double>;
            return reduce_state_batches<Space, lanes, Accum>(
                label, batch_size, count, KOKKOS_LAMBDA(std::uint64_t batch, std::uint64_t i) {
                    return Pack::load_aligned(&raw(batch, basis_index(i)))
                        .template squared_norms<double>();
                });
        }
    }
    return reduce_state_batches<Space>(
        label, batch_size, count, KOKKOS_LAMBDA(std::uint64_t batch, std::uint64_t i) {
            return static_cast<double>(internal::squared_norm(raw(batch, basis_index(i))));
        });
}

}  // namespace

template <Precision Prec, ExecutionSpace Space>
std::vector<double> StateVectorBatched<Prec, Space>::get_squared_norm() const {
    const auto raw = _raw;
    return reduce_batch_probabilities<Prec, Space>(
        "get_squared_norm", _batch_size, _dim, 0, raw, KOKKOS_LAMBDA(std::uint64_t i) {
            return i;
        });
}

template <Precision Prec, ExecutionSpace Space>
void StateVectorBatched<Prec, Space>::normalize() {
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
            double nrm{0.0f};
            std::uint64_t batch_id = team.league_rank();
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, _dim),
                [&](const std::uint64_t& i, double& lcl) {
                    lcl += static_cast<double>(internal::squared_norm(_raw(batch_id, i)));
                },
                internal::Sum<double, Space>(nrm));
            team.team_barrier();
            const auto norm = static_cast<FloatType>(Kokkos::sqrt(nrm));
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, _dim),
                                 [&](const std::uint64_t& i) { _raw(batch_id, i) /= norm; });
        });
}

template <Precision Prec, ExecutionSpace Space>
std::vector<double> StateVectorBatched<Prec, Space>::get_zero_probability(
    std::uint64_t target_qubit_index) const {
    if (target_qubit_index >= _n_qubits) {
        throw std::runtime_error(
            "Error: StateVectorBatched::get_zero_probability(std::uint64_t): index "
            "of target qubit must be smaller than qubit_count");
    }
    const auto raw = _raw;
    const auto fixed_mask = 1ULL << target_qubit_index;
    return reduce_batch_probabilities<Prec, Space>(
        "get_zero_probability",
        _batch_size,
        _dim >> 1,
        fixed_mask,
        raw,
        KOKKOS_LAMBDA(std::uint64_t i) {
            return internal::insert_zero_to_basis_index(i, target_qubit_index);
        });
}

template <Precision Prec, ExecutionSpace Space>
std::vector<double> StateVectorBatched<Prec, Space>::get_marginal_probability(
    const std::vector<std::uint64_t>& measured_values) const {
    if (measured_values.size() != _n_qubits) {
        throw std::runtime_error(
            "Error: StateVectorBatched::get_marginal_probability(const "
            "vector<std::uint64_t>&): the length of measured_values must be equal to "
            "qubit_count");
    }

    std::vector<std::uint64_t> fixed_indices, fixed_values;
    fixed_indices.reserve(measured_values.size());
    fixed_values.reserve(measured_values.size());
    for (std::uint64_t i = 0; i < measured_values.size(); ++i) {
        const auto measured_value = measured_values[i];
        if (measured_value == 0 || measured_value == 1) {
            fixed_indices.push_back(i);
            fixed_values.push_back(measured_value);
        } else if (measured_value != StateVector<Prec, Space>::UNMEASURED) {
            throw std::runtime_error(
                "Error: StateVectorBatched::get_marginal_probability(const "
                "vector<std::uint64_t>&): Invalid qubit state specified. Each qubit state must "
                "be 0, 1, or StateVector::UNMEASURED.");
        }
    }
    const auto fixed_mask = internal::vector_to_mask<false>(fixed_indices);
    const auto fixed_bits = internal::vector_to_mask<false>(fixed_indices, fixed_values);

    const auto raw = _raw;
    return reduce_batch_probabilities<Prec, Space>(
        "get_marginal_probability",
        _batch_size,
        _dim >> std::popcount(fixed_mask),
        fixed_mask,
        raw,
        KOKKOS_LAMBDA(std::uint64_t i) {
            return internal::insert_zero_at_mask_positions(i, fixed_mask) | fixed_bits;
        });
}

template <Precision Prec, ExecutionSpace Space>
std::vector<double> StateVectorBatched<Prec, Space>::get_computational_basis_entropy() const {
    const auto raw = _raw;
    return reduce_state_batches<Space>(
        "get_computational_basis_entropy",
        _batch_size,
        _dim,
        KOKKOS_LAMBDA(std::uint64_t batch, std::uint64_t i) {
            const FloatType prob = internal::squared_norm(raw(batch, i));
            return prob > FloatType{0.0f} ? static_cast<double>(-prob * internal::log2(prob)) : 0.;
        });
}

template <Precision Prec, ExecutionSpace Space>
void StateVectorBatched<Prec, Space>::add_state_vector_with_coef(const StdComplex& coef,
                                                                 const StateVectorBatched& states) {
    if (n_qubits() != states.n_qubits() || batch_size() != states.batch_size()) [[unlikely]] {
        throw std::runtime_error(
            "Error: StateVectorBatched::add_state_vector(const StateVectorBatched&): invalid "
            "states");
    }
    Kokkos::parallel_for(
        "add_state_vector_with_coef",
        Kokkos::MDRangePolicy<internal::SpaceType<Space>, Kokkos::Rank<2>>({0, 0},
                                                                           {_batch_size, _dim}),
        KOKKOS_CLASS_LAMBDA(std::uint64_t batch_id, std::uint64_t i) {
            _raw(batch_id, i) += ComplexType(coef) * states._raw(batch_id, i);
        });
}

template <Precision Prec, ExecutionSpace Space>
void StateVectorBatched<Prec, Space>::multiply_coef(const StdComplex& coef) {
    Kokkos::parallel_for(
        "multiply_coef",
        Kokkos::MDRangePolicy<internal::SpaceType<Space>, Kokkos::Rank<2>>({0, 0},
                                                                           {_batch_size, _dim}),
        KOKKOS_CLASS_LAMBDA(std::uint64_t batch_id, std::uint64_t i) {
            _raw(batch_id, i) *= ComplexType(coef);
        });
}

template <Precision Prec, ExecutionSpace Space>
void StateVectorBatched<Prec, Space>::load(const std::vector<std::vector<StdComplex>>& states) {
    if (states.size() != _batch_size) {
        throw std::runtime_error(
            "Error: StateVectorBatched::load(const std::vector<std::vector<Complex<Prec>>>&): "
            "invalid batch_size");
    }
    if (std::ranges::any_of(states, [this](const auto& state) { return state.size() != _dim; })) {
        throw std::runtime_error(
            "Error: "
            "StateVectorBatched::load(const std::vector<std::vector<Complex<Prec>>>&): "
            "invalid length of state");
    }

    Kokkos::View<ComplexType**, Kokkos::LayoutRight, Kokkos::HostSpace> host_view(
        "host_view", _batch_size, _dim);
    for (std::uint64_t b = 0; b < _batch_size; ++b) {
        std::ranges::copy(states[b], Kokkos::subview(host_view, b, Kokkos::ALL()).data());
    }
    auto device_view = Kokkos::create_mirror_view_and_copy(
        typename internal::SpaceType<Space>::memory_space{}, host_view);
    Kokkos::deep_copy(_raw, device_view);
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

namespace {

template <ExecutionSpace Target, Precision Prec, ExecutionSpace Source>
auto copy_to_space(const StateVectorBatched<Prec, Source>& src) {
    using SrcSpace = internal::SpaceType<Source>;
    using DstSpace = internal::SpaceType<Target>;

    auto dst =
        StateVectorBatched<Prec, Target>::uninitialized_state(src.batch_size(), src.n_qubits());

    if (std::is_same_v<typename SrcSpace::memory_space, typename DstSpace::memory_space> ||
        src._raw.span_is_contiguous()) {
        Kokkos::deep_copy(dst._raw, src._raw);
    } else {
        Kokkos::View<internal::Complex<Prec>**, Kokkos::LayoutRight, SrcSpace> src_view(
            Kokkos::ViewAllocateWithoutInitializing("src_view"), src.batch_size(), src.dim());
        Kokkos::deep_copy(src_view, src._raw);
        auto dst_view =
            Kokkos::create_mirror_view_and_copy(typename DstSpace::memory_space{}, src_view);
        Kokkos::deep_copy(dst._raw, dst_view);
    }
    return dst;
}

}  // namespace

template <Precision Prec, ExecutionSpace Space>
StateVectorBatched<Prec, Space> StateVectorBatched<Prec, Space>::copy() const {
    return copy_to_space<Space>(*this);
}

template <Precision Prec, ExecutionSpace Space>
StateVectorBatched<Prec, ExecutionSpace::Default>
StateVectorBatched<Prec, Space>::copy_to_default_space() const {
    return copy_to_space<ExecutionSpace::Default>(*this);
}

template <Precision Prec, ExecutionSpace Space>
StateVectorBatched<Prec, ExecutionSpace::Host> StateVectorBatched<Prec, Space>::copy_to_host_space()
    const {
    return copy_to_space<ExecutionSpace::Host>(*this);
}

template <Precision Prec, ExecutionSpace Space>
StateVector<Prec, Space> StateVectorBatched<Prec, Space>::get_reduced_state() const {
    StateVector<Prec, Space> reduced_state =
        StateVector<Prec, Space>::uninitialized_state(_n_qubits);
    if constexpr (internal::supports_simd<Prec, Space>) {
        using Simd = internal::SimdComplex<Prec>;
        constexpr std::uint64_t lanes = Simd::complex_lanes;
        constexpr std::uint64_t packs = 4;
        constexpr auto width = packs * lanes;
        if (_dim >= width) {
            const auto src = _raw;
            const auto dst = reduced_state._raw;
            const auto batch_size = _batch_size;
            Kokkos::parallel_for(
                "get_reduced_state",
                Kokkos::RangePolicy<ExecutionSpaceType>(0, _dim / width),
                KOKKOS_LAMBDA(std::uint64_t group) {
                    const auto i = group * width;
                    std::array<Simd, packs> sums{};
                    for (std::uint64_t b = 0; b < batch_size; ++b) {
                        for (std::uint64_t p = 0; p < packs; ++p) {
                            sums[p] = sums[p] + Simd::load_aligned(&src(b, i + p * lanes));
                        }
                    }
                    for (std::uint64_t p = 0; p < packs; ++p) {
                        sums[p].store_aligned(&dst(i + p * lanes));
                    }
                });
            return reduced_state;
        }
    }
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
