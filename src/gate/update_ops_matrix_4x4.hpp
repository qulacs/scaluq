#pragma once

namespace scaluq::internal {

// clang-format off
template <CoefKind M00, CoefKind M01, CoefKind M02, CoefKind M03,
          CoefKind M10, CoefKind M11, CoefKind M12, CoefKind M13,
          CoefKind M20, CoefKind M21, CoefKind M22, CoefKind M23,
          CoefKind M30, CoefKind M31, CoefKind M32, CoefKind M33,
          typename Packet,
          UpdatableStateVector State>
// clang-format on
void two_target_dense_matrix_gate_high(std::uint64_t target_mask,
                                       std::uint64_t control_mask,
                                       std::uint64_t control_value_mask,
                                       const Matrix4x4<State::prec>& matrix,
                                       State& state) {
    constexpr std::size_t complex_lanes = Packet::complex_lanes;
    const std::uint64_t lower_target_mask = -target_mask & target_mask;
    const std::uint64_t upper_target_mask = target_mask ^ lower_target_mask;
    const std::uint64_t skip_mask = target_mask | control_mask;
    const auto m00 = CoefFor<Packet, M00>::splat(matrix[0][0]);
    const auto m01 = CoefFor<Packet, M01>::splat(matrix[0][1]);
    const auto m02 = CoefFor<Packet, M02>::splat(matrix[0][2]);
    const auto m03 = CoefFor<Packet, M03>::splat(matrix[0][3]);
    const auto m10 = CoefFor<Packet, M10>::splat(matrix[1][0]);
    const auto m11 = CoefFor<Packet, M11>::splat(matrix[1][1]);
    const auto m12 = CoefFor<Packet, M12>::splat(matrix[1][2]);
    const auto m13 = CoefFor<Packet, M13>::splat(matrix[1][3]);
    const auto m20 = CoefFor<Packet, M20>::splat(matrix[2][0]);
    const auto m21 = CoefFor<Packet, M21>::splat(matrix[2][1]);
    const auto m22 = CoefFor<Packet, M22>::splat(matrix[2][2]);
    const auto m23 = CoefFor<Packet, M23>::splat(matrix[2][3]);
    const auto m30 = CoefFor<Packet, M30>::splat(matrix[3][0]);
    const auto m31 = CoefFor<Packet, M31>::splat(matrix[3][1]);
    const auto m32 = CoefFor<Packet, M32>::splat(matrix[3][2]);
    const auto m33 = CoefFor<Packet, M33>::splat(matrix[3][3]);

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
            (m01.fma(v1, m00 * v0) + m03.fma(v3, m02 * v2)).store_aligned(&state.at_unsafe(basis0));
            (m11.fma(v1, m10 * v0) + m13.fma(v3, m12 * v2)).store_aligned(&state.at_unsafe(basis1));
            (m21.fma(v1, m20 * v0) + m23.fma(v3, m22 * v2)).store_aligned(&state.at_unsafe(basis2));
            (m31.fma(v1, m30 * v0) + m33.fma(v3, m32 * v2)).store_aligned(&state.at_unsafe(basis3));
        });
}

// clang-format off
template <CoefKind M00, CoefKind M01, CoefKind M02, CoefKind M03,
          CoefKind M10, CoefKind M11, CoefKind M12, CoefKind M13,
          CoefKind M20, CoefKind M21, CoefKind M22, CoefKind M23,
          CoefKind M30, CoefKind M31, CoefKind M32, CoefKind M33,
          std::size_t TargetBit,
          UpdatableStateVector State>
// clang-format on
void two_target_dense_matrix_gate_simd_middle(std::uint64_t target_mask,
                                              std::uint64_t control_mask,
                                              std::uint64_t control_value_mask,
                                              const Matrix4x4<State::prec>& matrix,
                                              State& state) {
    using SimdType = SimdComplex<State::prec>;
    using C00 = CoefFor<SimdType, common_coef_kind(M00, M11)>;
    using C01 = CoefFor<SimdType, common_coef_kind(M01, M10)>;
    using C02 = CoefFor<SimdType, common_coef_kind(M02, M13)>;
    using C03 = CoefFor<SimdType, common_coef_kind(M03, M12)>;
    using C20 = CoefFor<SimdType, common_coef_kind(M20, M31)>;
    using C21 = CoefFor<SimdType, common_coef_kind(M21, M30)>;
    using C22 = CoefFor<SimdType, common_coef_kind(M22, M33)>;
    using C23 = CoefFor<SimdType, common_coef_kind(M23, M32)>;

    constexpr std::size_t complex_lanes = SimdType::complex_lanes;
    static_assert((1ULL << TargetBit) < complex_lanes);

    const std::uint64_t outer_target_mask = target_mask ^ (1ULL << TargetBit);
    const std::uint64_t skip_mask = outer_target_mask | control_mask;
    const auto m00 = C00::template select_complex_lane_bit<TargetBit>(matrix[0][0], matrix[1][1]);
    const auto m01 = C01::template select_complex_lane_bit<TargetBit>(matrix[0][1], matrix[1][0]);
    const auto m02 = C02::template select_complex_lane_bit<TargetBit>(matrix[0][2], matrix[1][3]);
    const auto m03 = C03::template select_complex_lane_bit<TargetBit>(matrix[0][3], matrix[1][2]);
    const auto m20 = C20::template select_complex_lane_bit<TargetBit>(matrix[2][0], matrix[3][1]);
    const auto m21 = C21::template select_complex_lane_bit<TargetBit>(matrix[2][1], matrix[3][0]);
    const auto m22 = C22::template select_complex_lane_bit<TargetBit>(matrix[2][2], matrix[3][3]);
    const auto m23 = C23::template select_complex_lane_bit<TargetBit>(matrix[2][3], matrix[3][2]);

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
            (m01.fma(v1, m00 * v0) + m03.fma(v3, m02 * v2)).store_aligned(&state.at_unsafe(basis0));
            (m21.fma(v1, m20 * v0) + m23.fma(v3, m22 * v2)).store_aligned(&state.at_unsafe(basis2));
        });
}

// clang-format off
template <CoefKind M00, CoefKind M01, CoefKind M02, CoefKind M03,
          CoefKind M10, CoefKind M11, CoefKind M12, CoefKind M13,
          CoefKind M20, CoefKind M21, CoefKind M22, CoefKind M23,
          CoefKind M30, CoefKind M31, CoefKind M32, CoefKind M33,
          std::size_t TargetBit0, std::size_t TargetBit1, UpdatableStateVector State>
// clang-format on
void two_target_dense_matrix_gate_simd_low(std::uint64_t control_mask,
                                           std::uint64_t control_value_mask,
                                           const Matrix4x4<State::prec>& matrix,
                                           State& state) {
    using SimdType = SimdComplex<State::prec>;
    using C0 = CoefFor<SimdType, common_coef_kind(M00, M11, M22, M33)>;
    using C1 = CoefFor<SimdType, common_coef_kind(M01, M10, M23, M32)>;
    using C2 = CoefFor<SimdType, common_coef_kind(M02, M13, M20, M31)>;
    using C3 = CoefFor<SimdType, common_coef_kind(M03, M12, M21, M30)>;

    constexpr std::size_t complex_lanes = SimdType::complex_lanes;
    static_assert(TargetBit0 < TargetBit1);
    static_assert((1ULL << TargetBit1) < complex_lanes);

    const auto m00 = C0::template select_complex_lane_bits<TargetBit0, TargetBit1>(
        matrix[0][0], matrix[1][1], matrix[2][2], matrix[3][3]);
    const auto m01 = C1::template select_complex_lane_bits<TargetBit0, TargetBit1>(
        matrix[0][1], matrix[1][0], matrix[2][3], matrix[3][2]);
    const auto m02 = C2::template select_complex_lane_bits<TargetBit0, TargetBit1>(
        matrix[0][2], matrix[1][3], matrix[2][0], matrix[3][1]);
    const auto m03 = C3::template select_complex_lane_bits<TargetBit0, TargetBit1>(
        matrix[0][3], matrix[1][2], matrix[2][1], matrix[3][0]);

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
            (m01.fma(v1, m00 * v0) + m03.fma(v3, m02 * v2)).store_aligned(&state.at_unsafe(basis));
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
    if constexpr (supports_gate_simd<State>) {
        constexpr std::size_t complex_lanes = SimdComplex<State::prec>::complex_lanes;
        constexpr std::uint64_t inlane_mask = complex_lanes - 1;
        const std::uint64_t inlane_targets = target_mask & inlane_mask;
        if (can_use_gate_simd(control_mask, state)) {
            if (inlane_targets == 0) {
                // clang-format off
                two_target_dense_matrix_gate_high<
                    M00, M01, M02, M03,
                    M10, M11, M12, M13,
                    M20, M21, M22, M23,
                    M30, M31, M32, M33,
                    SimdComplex<State::prec>>(
                    target_mask, control_mask, control_value_mask, matrix, state);
                // clang-format on
                return;
            }
            // Call directly: NVCC can duplicate template defaults with templated lambdas.
            if constexpr (complex_lanes > 1) {
                if (inlane_targets == 0b1) {
                    // clang-format off
                    two_target_dense_matrix_gate_simd_middle<
                        M00, M01, M02, M03,
                        M10, M11, M12, M13,
                        M20, M21, M22, M23,
                        M30, M31, M32, M33, 0>(
                        target_mask, control_mask, control_value_mask, matrix, state);
                    // clang-format on
                    return;
                }
            }
            if constexpr (complex_lanes > 2) {
                if (inlane_targets == 0b10) {
                    // clang-format off
                    two_target_dense_matrix_gate_simd_middle<
                        M00, M01, M02, M03,
                        M10, M11, M12, M13,
                        M20, M21, M22, M23,
                        M30, M31, M32, M33, 1>(
                        target_mask, control_mask, control_value_mask, matrix, state);
                    // clang-format on
                    return;
                }
                if (inlane_targets == 0b11) {
                    // clang-format off
                    two_target_dense_matrix_gate_simd_low<
                        M00, M01, M02, M03,
                        M10, M11, M12, M13,
                        M20, M21, M22, M23,
                        M30, M31, M32, M33, 0, 1>(
                        control_mask, control_value_mask, matrix, state);
                    // clang-format on
                    return;
                }
            }
            if constexpr (complex_lanes > 4) {
                if (inlane_targets == 0b100) {
                    // clang-format off
                    two_target_dense_matrix_gate_simd_middle<
                        M00, M01, M02, M03,
                        M10, M11, M12, M13,
                        M20, M21, M22, M23,
                        M30, M31, M32, M33, 2>(
                        target_mask, control_mask, control_value_mask, matrix, state);
                    // clang-format on
                    return;
                }
                if (inlane_targets == 0b101) {
                    // clang-format off
                    two_target_dense_matrix_gate_simd_low<
                        M00, M01, M02, M03,
                        M10, M11, M12, M13,
                        M20, M21, M22, M23,
                        M30, M31, M32, M33, 0, 2>(
                        control_mask, control_value_mask, matrix, state);
                    // clang-format on
                    return;
                }
                if (inlane_targets == 0b110) {
                    // clang-format off
                    two_target_dense_matrix_gate_simd_low<
                        M00, M01, M02, M03,
                        M10, M11, M12, M13,
                        M20, M21, M22, M23,
                        M30, M31, M32, M33, 1, 2>(
                        control_mask, control_value_mask, matrix, state);
                    // clang-format on
                    return;
                }
            }
        }
    }
    // clang-format off
    two_target_dense_matrix_gate_high<
        M00, M01, M02, M03,
        M10, M11, M12, M13,
        M20, M21, M22, M23,
        M30, M31, M32, M33, Complex<State::prec>>(
        target_mask, control_mask, control_value_mask, matrix, state);
    // clang-format on
}

}  // namespace scaluq::internal
