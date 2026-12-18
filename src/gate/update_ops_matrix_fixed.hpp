#pragma once

#include "update_ops.hpp"

namespace scaluq::internal {

// The low matrix-index bits select lanes within a packet. The remaining bits
// select packets in memory. A scalar packet has no in-lane targets.
template <typename Rows, typename Packet, std::size_t... Bits>
struct FixedMatrixKernel {
    static constexpr std::size_t n = Rows::dimension;
    static constexpr std::size_t step = 1ULL << sizeof...(Bits);
    static constexpr std::size_t packets = n / step;
    static constexpr std::size_t lanes = Packet::complex_lanes;
    static_assert(n == 2 || n == 4 || n == 8);
    static_assert(step <= n && (((1ULL << Bits) < lanes) && ...));

    // Expand a column's low bits into the corresponding lane permutation.
    template <std::size_t Col>
    KOKKOS_FORCEINLINE_FUNCTION static Packet column(const Kokkos::Array<Packet, packets>& input) {
        const auto& value = input[Col / step];
        if constexpr (Col % step == 0) {
            return value;
        } else {
            constexpr auto mask = [] {
                std::size_t result = 0;
                std::size_t position = 0;
                ((result |= ((Col >> position++) & 1ULL) << Bits), ...);
                return result;
            }();
            return value.template permute_complex_lanes_xor<mask>();
        }
    }

    // Capture only one mask per outer target.
    static constexpr std::size_t outer_bits = std::countr_zero(packets);
    using Masks = Kokkos::Array<std::uint64_t, outer_bits>;

    // Fold from the row pointer so packets can reuse partially computed addresses.
    template <std::size_t I, Precision P, std::size_t... J>
    KOKKOS_FORCEINLINE_FUNCTION static Complex<P>* packet_ptr(Complex<P>* base,
                                                              [[maybe_unused]] const Masks& masks,
                                                              std::index_sequence<J...>) {
        return (base + ... + ((I & (1ULL << J)) ? masks[J] : 0ULL));
    }

    // With no lane targets the loaded packets already are the full row input.
    template <std::size_t... Cols>
    KOKKOS_FORCEINLINE_FUNCTION static decltype(auto) columns(
        const Kokkos::Array<Packet, packets>& input, std::index_sequence<Cols...>) {
        if constexpr (step == 1)
            return input;
        else
            return Kokkos::Array<Packet, n>{column<Cols>(input)...};
    }

    template <Precision P, typename Prepared, typename Access, std::size_t... I>
    KOKKOS_FORCEINLINE_FUNCTION static void apply(Complex<P>* base_ptr,
                                                  const Masks& masks,
                                                  const Prepared& prepared,
                                                  const Access& access,
                                                  std::index_sequence<I...>) {
        using OuterBits = std::make_index_sequence<outer_bits>;
        // Outer target bits are clear throughout the tile and below the batch bits.
        // Adding each offset is therefore a bitwise OR within the same contiguous row.
        const Kokkos::Array<Complex<P>*, packets> ptrs{
            packet_ptr<I>(base_ptr, masks, OuterBits{})...};
        // Load all inputs before the first in-place store. Each packet supplies
        // step columns, paired with the lane-selected coefficients of one row.
        const Kokkos::Array<Packet, packets> input{access.load(ptrs[I])...};
        const auto& values = columns(input, std::make_index_sequence<n>{});
        (access.store(ptrs[I], prepared.template dot<I * step>(values)), ...);
    }

    // Keep the matrix product inline in both packet loops so the compiler can
    // hoist invariant coefficients and offsets out of the loop.
    template <typename Prepared, typename Access>
    struct Operation {
        Masks masks;
        Prepared prepared;
        Access access;

        template <Precision P>
        KOKKOS_FORCEINLINE_FUNCTION void operator()(Complex<P>* p) const {
            apply(p, masks, prepared, access, std::make_index_sequence<packets>{});
        }
    };

    template <UpdatableStateVector State, typename Access = AlignedGateAccess<Packet>>
    static void run(std::uint64_t target_mask,
                    std::uint64_t control_mask,
                    std::uint64_t control_value_mask,
                    const FixedMatrix<State::prec, n>& matrix,
                    State& state,
                    Access access = {}) {
        constexpr std::uint64_t lane_targets = (0ULL | ... | (1ULL << Bits));
        std::uint64_t outer_targets = packets == 1 ? 0 : target_mask ^ lane_targets;
        const auto skip_mask = outer_targets | control_mask;
        Masks masks{};
        if constexpr (outer_bits > 0) {
            for (std::size_t i = 0; i < outer_bits; ++i) {
                masks[i] = i + 1 == outer_bits ? outer_targets : outer_targets & -outer_targets;
                outer_targets &= outer_targets - 1;
            }
        }
        const auto prepared = Rows::template prepare<Packet, Bits...>(matrix);
        constexpr auto label = n == 2   ? "dense_matrix_gate_2x2"
                               : n == 4 ? "dense_matrix_gate_4x4"
                                        : "dense_matrix_gate_8x8";
        parallel_for_gate_packets<Packet>(
            label,
            state,
            skip_mask,
            control_value_mask,
            Operation<decltype(prepared), Access>{masks, prepared, access});
    }
};

template <CoefKind... Kinds, UpdatableStateVector State, std::size_t N>
void fixed_dense_matrix_gate(std::uint64_t target_mask,
                             std::uint64_t control_mask,
                             std::uint64_t control_value_mask,
                             const FixedMatrix<State::prec, N>& matrix,
                             State& state) {
    using Rows = MatrixRows<N, Kinds...>;
#ifdef SCALUQ_HAS_HOST_SIMD
    if constexpr (supports_gate_simd<State>) {
        using Packet = SimdComplex<State::prec>;
        if (can_use_gate_simd(control_mask, state)) {
            dispatch_inlane_targets<std::countr_zero(N), Packet::complex_lanes>(
                target_mask, [&]<std::size_t... Bits>(std::index_sequence<Bits...>) {
                    FixedMatrixKernel<Rows, Packet, Bits...>::run(
                        target_mask, control_mask, control_value_mask, matrix, state);
                });
            return;
        }
        // Exclude every target from the lane bits so the ordinary outer-target
        // product operates on independent columns of the state.
        if (can_pack_gate(target_mask | control_mask, state)) {
            FixedMatrixKernel<Rows, Packet>::run(
                target_mask,
                control_mask,
                control_value_mask,
                matrix,
                state,
                typename Packet::Packed(target_mask | control_mask));
            return;
        }
    }
#endif
    FixedMatrixKernel<Rows, Complex<State::prec>>::run(
        target_mask, control_mask, control_value_mask, matrix, state);
}

}  // namespace scaluq::internal
