#pragma once

#include "matrix_ops.hpp"
#include "update_ops.hpp"

namespace scaluq::internal {

// The low matrix-index bits select lanes within a packet. The remaining bits
// select packets in memory. A scalar packet has no in-lane targets.
template <typename Rows, typename Packet, std::uint64_t LaneMask = 0>
struct FixedMatrixKernel {
    static constexpr std::size_t n = Rows::dimension;
    static constexpr std::size_t step = 1ULL << std::popcount(LaneMask);
    static constexpr std::size_t packets = n / step;
    static constexpr std::size_t lanes = Packet::complex_lanes;
    static_assert(n == 1 || n == 2 || n == 4 || n == 8);
    static_assert(step <= n && LaneMask < lanes);

    using Offsets = Kokkos::Array<std::uint64_t, packets>;

    // With no lane targets the loaded packets already are the full row input.
    template <std::size_t... Cols>
    KOKKOS_FORCEINLINE_FUNCTION static decltype(auto) columns(
        const Kokkos::Array<Packet, packets>& input, std::index_sequence<Cols...>) {
        if constexpr (step == 1)
            return input;
        else
            return Kokkos::Array<Packet, n>{
                input[Cols / step]
                    .template permute_complex_lanes_xor<deposit_bits(Cols, LaneMask)>()...};
    }

    template <typename State, typename Prepared, std::size_t... I>
    KOKKOS_FORCEINLINE_FUNCTION static void apply(const State& state,
                                                  std::uint64_t base,
                                                  const Offsets& offsets,
                                                  const Prepared& prepared,
                                                  std::index_sequence<I...>) {
        // Resolve the batch stride once. Folding controls into the base saves an address add.
        auto* first = &state.at_unsafe(base | offsets[0]);
        const Kokkos::Array<Complex<State::prec>*, packets> ptrs{
            (I == 0 ? first : first + offsets[I])...};
        // Load all inputs before the first in-place store. Each packet supplies
        // step columns, paired with the lane-selected coefficients of one row.
        const Kokkos::Array<Packet, packets> input{Packet::load_aligned(ptrs[I])...};
        const auto& values = columns(input, std::make_index_sequence<n>{});
        (prepared.template dot<I * step>(values, std::make_index_sequence<n>{})
             .store_aligned(ptrs[I]),
         ...);
    }

    template <typename State, typename Prepared>
    struct Apply {
        std::uint64_t skip_mask;
        State state;
        Offsets offsets;
        Prepared prepared;

        // Force-inlining lets GCC hoist coefficient shuffles out of large scalar loops.
        KOKKOS_FORCEINLINE_FUNCTION void operator()(std::uint64_t g) const {
            const auto base = insert_zero_at_mask_positions(g * lanes, skip_mask);
            apply(state, base, offsets, prepared, std::make_index_sequence<packets>{});
        }
    };

    template <UpdatableStateVector State>
    static void run(std::uint64_t target_mask,
                    std::uint64_t control_mask,
                    std::uint64_t control_value_mask,
                    const FixedMatrix<State::prec, n>& matrix,
                    State& state) {
        const auto outer_targets = target_mask ^ LaneMask;
        const auto skip_mask = outer_targets | control_mask;
        Offsets offsets{control_value_mask};
        for (std::size_t i = 1; i < packets; ++i) offsets[i] = deposit_bits(i, outer_targets);
        const auto prepared = Rows::template prepare<Packet, LaneMask>(matrix);
        const auto blocks = (state.flat_dim() >> std::popcount(skip_mask)) / lanes;
        constexpr auto label = n == 1   ? "dense_matrix_gate_1x1"
                               : n == 2 ? "dense_matrix_gate_2x2"
                               : n == 4 ? "dense_matrix_gate_4x4"
                                        : "dense_matrix_gate_8x8";
        Kokkos::parallel_for(label,
                             Kokkos::RangePolicy<SpaceType<State::space>>(0, blocks),
                             Apply<State, std::remove_cv_t<decltype(prepared)>>{
                                 skip_mask, state, offsets, prepared});
    }
};

template <CoefKind... Kinds, UpdatableStateVector State, std::size_t N>
void fixed_dense_matrix_gate(std::uint64_t target_mask,
                             std::uint64_t control_mask,
                             std::uint64_t control_value_mask,
                             const FixedMatrix<State::prec, N>& matrix,
                             State& state) {
    using Rows = MatrixRows<N, Kinds...>;
    if constexpr (supports_host_simd<State>) {
        using Packet = SimdPacket<State::prec>;
        if (can_use_gate_simd(control_mask, state)) {
            dispatch_inlane_targets<std::countr_zero(N), Packet::complex_lanes>(
                target_mask, [&]<std::uint64_t LaneMask>() {
                    FixedMatrixKernel<Rows, Packet, LaneMask>::run(
                        target_mask, control_mask, control_value_mask, matrix, state);
                });
            return;
        }
    }
    FixedMatrixKernel<Rows, ScalarPacket<State::prec>>::run(
        target_mask, control_mask, control_value_mask, matrix, state);
}

}  // namespace scaluq::internal
