#pragma once

namespace scaluq::internal {

template <typename Rows, typename Packet, UpdatableStateVector State>
void one_target_dense_matrix_gate_high(std::uint64_t target_mask,
                                       std::uint64_t control_mask,
                                       std::uint64_t control_value_mask,
                                       const Matrix2x2<State::prec>& matrix,
                                       State& state) {
    constexpr std::size_t complex_lanes = Packet::complex_lanes;
    const std::uint64_t skip_mask = target_mask | control_mask;
    const auto prepared = Rows::template prepare<Packet>(matrix);
    const std::uint64_t flat_span = state.flat_dim() >> std::popcount(skip_mask);
    Kokkos::parallel_for(
        "one_target_dense_matrix_gate_high",
        Kokkos::RangePolicy<SpaceType<State::space>>(0, flat_span / complex_lanes),
        KOKKOS_LAMBDA(std::uint64_t g) {
            const std::uint64_t basis0 =
                insert_zero_at_mask_positions(g * complex_lanes, skip_mask) | control_value_mask;
            const std::uint64_t basis1 = basis0 | target_mask;
            const Kokkos::Array<Packet, 2> values{Packet::load_aligned(&state.at_unsafe(basis0)),
                                                  Packet::load_aligned(&state.at_unsafe(basis1))};
            prepared.template dot<0>(values).store_aligned(&state.at_unsafe(basis0));
            prepared.template dot<1>(values).store_aligned(&state.at_unsafe(basis1));
        });
}

template <typename Rows, std::size_t TargetBit, UpdatableStateVector State>
void one_target_dense_matrix_gate_simd_low(std::uint64_t control_mask,
                                           std::uint64_t control_value_mask,
                                           const Matrix2x2<State::prec>& matrix,
                                           State& state) {
    using Packet = SimdComplex<State::prec>;
    constexpr std::size_t complex_lanes = Packet::complex_lanes;
    const auto prepared = Rows::template prepare<Packet, TargetBit>(matrix);
    const std::uint64_t flat_span = state.flat_dim() >> std::popcount(control_mask);
    Kokkos::parallel_for(
        "one_target_dense_matrix_gate_simd_low",
        Kokkos::RangePolicy<SpaceType<State::space>>(0, flat_span / complex_lanes),
        KOKKOS_LAMBDA(std::uint64_t g) {
            const std::uint64_t basis =
                insert_zero_at_mask_positions(g * complex_lanes, control_mask) | control_value_mask;
            const auto v = Packet::load_aligned(&state.at_unsafe(basis));
            const Kokkos::Array<Packet, 2> values{
                v, v.template permute_complex_lanes_xor<(1ULL << TargetBit)>()};
            prepared.template dot<0>(values).store_aligned(&state.at_unsafe(basis));
        });
}

template <CoefKind M00, CoefKind M01, CoefKind M10, CoefKind M11, UpdatableStateVector State>
void one_target_dense_matrix_gate(std::uint64_t target_mask,
                                  std::uint64_t control_mask,
                                  std::uint64_t control_value_mask,
                                  const Matrix2x2<State::prec>& matrix,
                                  State& state) {
    using Rows = MatrixRows<2, M00, M01, M10, M11>;
#ifdef SCALUQ_HAS_HOST_SIMD
    if constexpr (supports_gate_simd<State>) {
        using Packet = SimdComplex<State::prec>;
        constexpr auto lanes = Packet::complex_lanes;
        if (can_use_gate_simd(control_mask, state)) {
            dispatch_inlane_targets<1, lanes>(
                target_mask & (lanes - 1), [&]<std::size_t... Bits>(std::index_sequence<Bits...>) {
                    if constexpr (sizeof...(Bits) == 0) {
                        one_target_dense_matrix_gate_high<Rows, Packet>(
                            target_mask, control_mask, control_value_mask, matrix, state);
                    } else {
                        one_target_dense_matrix_gate_simd_low<Rows, Bits...>(
                            control_mask, control_value_mask, matrix, state);
                    }
                });
            return;
        }
    }
#endif
    one_target_dense_matrix_gate_high<Rows, Complex<State::prec>>(
        target_mask, control_mask, control_value_mask, matrix, state);
}

}  // namespace scaluq::internal
