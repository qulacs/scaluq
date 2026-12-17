#pragma once

namespace scaluq::internal {

template <typename Rows, typename Packet, UpdatableStateVector State>
void two_target_dense_matrix_gate_high(std::uint64_t target_mask,
                                       std::uint64_t control_mask,
                                       std::uint64_t control_value_mask,
                                       const Matrix4x4<State::prec>& matrix,
                                       State& state) {
    constexpr std::size_t complex_lanes = Packet::complex_lanes;
    const std::uint64_t lower_target_mask = -target_mask & target_mask;
    const std::uint64_t upper_target_mask = target_mask ^ lower_target_mask;
    const std::uint64_t skip_mask = target_mask | control_mask;
    const auto prepared = Rows::template prepare<Packet>(matrix);

    const std::uint64_t flat_span = state.flat_dim() >> std::popcount(skip_mask);
    Kokkos::parallel_for(
        "two_target_dense_matrix_gate_high",
        Kokkos::RangePolicy<SpaceType<State::space>>(0, flat_span / complex_lanes),
        KOKKOS_LAMBDA(std::uint64_t g) {
            const std::uint64_t compressed_base = g * complex_lanes;
            const std::uint64_t basis0 =
                insert_zero_at_mask_positions(compressed_base, skip_mask) | control_value_mask;
            const std::uint64_t basis1 = basis0 | lower_target_mask;
            const std::uint64_t basis2 = basis0 | upper_target_mask;
            const std::uint64_t basis3 = basis1 | upper_target_mask;
            const auto v0 = Packet::load_aligned(&state.at_unsafe(basis0));
            const auto v1 = Packet::load_aligned(&state.at_unsafe(basis1));
            const auto v2 = Packet::load_aligned(&state.at_unsafe(basis2));
            const auto v3 = Packet::load_aligned(&state.at_unsafe(basis3));
            const Kokkos::Array<Packet, 4> values{v0, v1, v2, v3};
            prepared.template dot<0>(values).store_aligned(&state.at_unsafe(basis0));
            prepared.template dot<1>(values).store_aligned(&state.at_unsafe(basis1));
            prepared.template dot<2>(values).store_aligned(&state.at_unsafe(basis2));
            prepared.template dot<3>(values).store_aligned(&state.at_unsafe(basis3));
        });
}

template <typename Rows, std::size_t TargetBit, UpdatableStateVector State>
void two_target_dense_matrix_gate_simd_middle(std::uint64_t target_mask,
                                              std::uint64_t control_mask,
                                              std::uint64_t control_value_mask,
                                              const Matrix4x4<State::prec>& matrix,
                                              State& state) {
    using SimdType = SimdComplex<State::prec>;

    constexpr std::size_t complex_lanes = SimdType::complex_lanes;
    static_assert((1ULL << TargetBit) < complex_lanes);

    const std::uint64_t outer_target_mask = target_mask ^ (1ULL << TargetBit);
    const std::uint64_t skip_mask = outer_target_mask | control_mask;
    const auto prepared = Rows::template prepare<SimdType, TargetBit>(matrix);

    const std::uint64_t flat_span = state.flat_dim() >> std::popcount(skip_mask);
    Kokkos::parallel_for(
        "two_target_dense_matrix_gate_simd_middle",
        Kokkos::RangePolicy<SpaceType<State::space>>(0, flat_span / complex_lanes),
        KOKKOS_LAMBDA(std::uint64_t g) {
            const std::uint64_t compressed_base = g * complex_lanes;
            const std::uint64_t basis0 =
                insert_zero_at_mask_positions(compressed_base, skip_mask) | control_value_mask;
            const std::uint64_t basis2 = basis0 | outer_target_mask;
            const auto v0 = SimdType::load_aligned(&state.at_unsafe(basis0));
            const auto v2 = SimdType::load_aligned(&state.at_unsafe(basis2));
            const auto v1 = v0.template permute_complex_lanes_xor<(1ULL << TargetBit)>();
            const auto v3 = v2.template permute_complex_lanes_xor<(1ULL << TargetBit)>();
            const Kokkos::Array<SimdType, 4> values{v0, v1, v2, v3};
            prepared.template dot<0>(values).store_aligned(&state.at_unsafe(basis0));
            prepared.template dot<2>(values).store_aligned(&state.at_unsafe(basis2));
        });
}

template <typename Rows, std::size_t TargetBit0, std::size_t TargetBit1, UpdatableStateVector State>
void two_target_dense_matrix_gate_simd_low(std::uint64_t control_mask,
                                           std::uint64_t control_value_mask,
                                           const Matrix4x4<State::prec>& matrix,
                                           State& state) {
    using SimdType = SimdComplex<State::prec>;

    constexpr std::size_t complex_lanes = SimdType::complex_lanes;
    static_assert(TargetBit0 < TargetBit1);
    static_assert((1ULL << TargetBit1) < complex_lanes);

    const auto prepared = Rows::template prepare<SimdType, TargetBit0, TargetBit1>(matrix);

    const std::uint64_t flat_span = state.flat_dim() >> std::popcount(control_mask);
    Kokkos::parallel_for(
        "two_target_dense_matrix_gate_simd_low",
        Kokkos::RangePolicy<SpaceType<State::space>>(0, flat_span / complex_lanes),
        KOKKOS_LAMBDA(std::uint64_t g) {
            const std::uint64_t compressed_base = g * complex_lanes;
            const std::uint64_t basis =
                insert_zero_at_mask_positions(compressed_base, control_mask) | control_value_mask;
            const auto v0 = SimdType::load_aligned(&state.at_unsafe(basis));
            const auto v1 = v0.template permute_complex_lanes_xor<(1ULL << TargetBit0)>();
            const auto v2 = v0.template permute_complex_lanes_xor<(1ULL << TargetBit1)>();
            const auto v3 = v0.template permute_complex_lanes_xor<(1ULL << TargetBit1) |
                                                                  (1ULL << TargetBit0)>();
            const Kokkos::Array<SimdType, 4> values{v0, v1, v2, v3};
            prepared.template dot<0>(values).store_aligned(&state.at_unsafe(basis));
        });
}

// clang-format off
template <CoefKind M00, CoefKind M01, CoefKind M02, CoefKind M03,
          CoefKind M10, CoefKind M11, CoefKind M12, CoefKind M13,
          CoefKind M20, CoefKind M21, CoefKind M22, CoefKind M23,
          CoefKind M30, CoefKind M31, CoefKind M32, CoefKind M33,
          UpdatableStateVector State>
// clang-format on
void two_target_dense_matrix_gate(std::uint64_t target_mask,
                                  std::uint64_t control_mask,
                                  std::uint64_t control_value_mask,
                                  const Matrix4x4<State::prec>& matrix,
                                  State& state) {
    // clang-format off
    using Rows = MatrixRows<4,
        M00, M01, M02, M03,
        M10, M11, M12, M13,
        M20, M21, M22, M23,
        M30, M31, M32, M33>;
    // clang-format on
#ifdef SCALUQ_HAS_HOST_SIMD
    if constexpr (supports_gate_simd<State>) {
        using Packet = SimdComplex<State::prec>;
        constexpr auto lanes = Packet::complex_lanes;
        if (can_use_gate_simd(control_mask, state)) {
            dispatch_inlane_targets<2, lanes>(
                target_mask & (lanes - 1), [&]<std::size_t... Bits>(std::index_sequence<Bits...>) {
                    if constexpr (sizeof...(Bits) == 0) {
                        two_target_dense_matrix_gate_high<Rows, Packet>(
                            target_mask, control_mask, control_value_mask, matrix, state);
                    } else if constexpr (sizeof...(Bits) == 1) {
                        two_target_dense_matrix_gate_simd_middle<Rows, Bits...>(
                            target_mask, control_mask, control_value_mask, matrix, state);
                    } else {
                        two_target_dense_matrix_gate_simd_low<Rows, Bits...>(
                            control_mask, control_value_mask, matrix, state);
                    }
                });
            return;
        }
    }
#endif
    two_target_dense_matrix_gate_high<Rows, Complex<State::prec>>(
        target_mask, control_mask, control_value_mask, matrix, state);
}

}  // namespace scaluq::internal
