#pragma once

namespace scaluq::internal {

// SIMD paths handle zero, one, two, or three target bits within a register.
// Lane-local columns are XOR permutations; their coefficients select the output
// row from the corresponding target bits of each complex lane.
// Prepare coefficients before parallel_for to reuse them across state blocks.

template <typename Rows, typename Packet, UpdatableStateVector State>
void three_target_dense_matrix_gate_high(std::uint64_t target_mask,
                                         std::uint64_t control_mask,
                                         std::uint64_t control_value_mask,
                                         const Matrix8x8<State::prec>& matrix,
                                         State& state) {
    constexpr std::size_t complex_lanes = Packet::complex_lanes;
    const std::uint64_t outer_target_mask = target_mask;
    const std::uint64_t target0 = -target_mask & target_mask;
    const std::uint64_t target1 = -(outer_target_mask ^ target0) & (outer_target_mask ^ target0);
    const std::uint64_t target2 = outer_target_mask ^ target0 ^ target1;
    const std::uint64_t skip_mask = outer_target_mask | control_mask;

    const auto prepared = Rows::template prepare<Packet>(matrix);

    const std::uint64_t flat_span = state.flat_dim() >> std::popcount(skip_mask);
    Kokkos::parallel_for(
        "three_target_dense_matrix_gate_high",
        Kokkos::RangePolicy<SpaceType<State::space>>(0, flat_span / complex_lanes),
        KOKKOS_LAMBDA(std::uint64_t g) {
            const std::uint64_t basis0 =
                insert_zero_at_mask_positions(g * complex_lanes, skip_mask) | control_value_mask;
            const std::uint64_t basis1 = basis0 | target0;
            const std::uint64_t basis2 = basis0 | target1;
            const std::uint64_t basis3 = basis0 | target0 | target1;
            const std::uint64_t basis4 = basis0 | target2;
            const std::uint64_t basis5 = basis0 | target0 | target2;
            const std::uint64_t basis6 = basis0 | target1 | target2;
            const std::uint64_t basis7 = basis0 | target0 | target1 | target2;
            const auto v0 = Packet::load_aligned(&state.at_unsafe(basis0));
            const auto v1 = Packet::load_aligned(&state.at_unsafe(basis1));
            const auto v2 = Packet::load_aligned(&state.at_unsafe(basis2));
            const auto v3 = Packet::load_aligned(&state.at_unsafe(basis3));
            const auto v4 = Packet::load_aligned(&state.at_unsafe(basis4));
            const auto v5 = Packet::load_aligned(&state.at_unsafe(basis5));
            const auto v6 = Packet::load_aligned(&state.at_unsafe(basis6));
            const auto v7 = Packet::load_aligned(&state.at_unsafe(basis7));
            const Kokkos::Array<Packet, 8> values{v0, v1, v2, v3, v4, v5, v6, v7};
            prepared.template dot<0>(values).store_aligned(&state.at_unsafe(basis0));
            prepared.template dot<1>(values).store_aligned(&state.at_unsafe(basis1));
            prepared.template dot<2>(values).store_aligned(&state.at_unsafe(basis2));
            prepared.template dot<3>(values).store_aligned(&state.at_unsafe(basis3));
            prepared.template dot<4>(values).store_aligned(&state.at_unsafe(basis4));
            prepared.template dot<5>(values).store_aligned(&state.at_unsafe(basis5));
            prepared.template dot<6>(values).store_aligned(&state.at_unsafe(basis6));
            prepared.template dot<7>(values).store_aligned(&state.at_unsafe(basis7));
        });
}

template <typename Rows, std::size_t TargetBit0, UpdatableStateVector State>
void three_target_dense_matrix_gate_simd_middle1(std::uint64_t target_mask,
                                                 std::uint64_t control_mask,
                                                 std::uint64_t control_value_mask,
                                                 const Matrix8x8<State::prec>& matrix,
                                                 State& state) {
    using SimdType = SimdComplex<State::prec>;
    constexpr std::size_t complex_lanes = SimdType::complex_lanes;
    static_assert((1ULL << TargetBit0) < complex_lanes);
    const std::uint64_t outer_target_mask = target_mask ^ ((1ULL << TargetBit0));
    const std::uint64_t target0 = -outer_target_mask & outer_target_mask;
    const std::uint64_t target1 = outer_target_mask ^ target0;
    const std::uint64_t skip_mask = outer_target_mask | control_mask;

    const auto prepared = Rows::template prepare<SimdType, TargetBit0>(matrix);

    const std::uint64_t flat_span = state.flat_dim() >> std::popcount(skip_mask);
    Kokkos::parallel_for(
        "three_target_dense_matrix_gate_simd_middle1",
        Kokkos::RangePolicy<SpaceType<State::space>>(0, flat_span / complex_lanes),
        KOKKOS_LAMBDA(std::uint64_t g) {
            const std::uint64_t basis0 =
                insert_zero_at_mask_positions(g * complex_lanes, skip_mask) | control_value_mask;
            const std::uint64_t basis2 = basis0 | target0;
            const std::uint64_t basis4 = basis0 | target1;
            const std::uint64_t basis6 = basis0 | target0 | target1;
            const auto v0 = SimdType::load_aligned(&state.at_unsafe(basis0));
            const auto v1 = v0.template permute_complex_lanes_xor<(1ULL << TargetBit0)>();
            const auto v2 = SimdType::load_aligned(&state.at_unsafe(basis2));
            const auto v3 = v2.template permute_complex_lanes_xor<(1ULL << TargetBit0)>();
            const auto v4 = SimdType::load_aligned(&state.at_unsafe(basis4));
            const auto v5 = v4.template permute_complex_lanes_xor<(1ULL << TargetBit0)>();
            const auto v6 = SimdType::load_aligned(&state.at_unsafe(basis6));
            const auto v7 = v6.template permute_complex_lanes_xor<(1ULL << TargetBit0)>();
            const Kokkos::Array<SimdType, 8> values{v0, v1, v2, v3, v4, v5, v6, v7};
            prepared.template dot<0>(values).store_aligned(&state.at_unsafe(basis0));
            prepared.template dot<2>(values).store_aligned(&state.at_unsafe(basis2));
            prepared.template dot<4>(values).store_aligned(&state.at_unsafe(basis4));
            prepared.template dot<6>(values).store_aligned(&state.at_unsafe(basis6));
        });
}

template <typename Rows, std::size_t TargetBit0, std::size_t TargetBit1, UpdatableStateVector State>
void three_target_dense_matrix_gate_simd_middle2(std::uint64_t target_mask,
                                                 std::uint64_t control_mask,
                                                 std::uint64_t control_value_mask,
                                                 const Matrix8x8<State::prec>& matrix,
                                                 State& state) {
    using SimdType = SimdComplex<State::prec>;
    constexpr std::size_t complex_lanes = SimdType::complex_lanes;
    static_assert(TargetBit0 < TargetBit1);
    static_assert((1ULL << TargetBit1) < complex_lanes);
    const std::uint64_t outer_target_mask =
        target_mask ^ ((1ULL << TargetBit0) | (1ULL << TargetBit1));
    const std::uint64_t target0 = outer_target_mask;
    const std::uint64_t skip_mask = outer_target_mask | control_mask;

    const auto prepared = Rows::template prepare<SimdType, TargetBit0, TargetBit1>(matrix);

    const std::uint64_t flat_span = state.flat_dim() >> std::popcount(skip_mask);
    Kokkos::parallel_for(
        "three_target_dense_matrix_gate_simd_middle2",
        Kokkos::RangePolicy<SpaceType<State::space>>(0, flat_span / complex_lanes),
        KOKKOS_LAMBDA(std::uint64_t g) {
            const std::uint64_t basis0 =
                insert_zero_at_mask_positions(g * complex_lanes, skip_mask) | control_value_mask;
            const std::uint64_t basis4 = basis0 | target0;
            const auto v0 = SimdType::load_aligned(&state.at_unsafe(basis0));
            const auto v1 = v0.template permute_complex_lanes_xor<(1ULL << TargetBit0)>();
            const auto v2 = v0.template permute_complex_lanes_xor<(1ULL << TargetBit1)>();
            const auto v3 = v0.template permute_complex_lanes_xor<(1ULL << TargetBit0) |
                                                                  (1ULL << TargetBit1)>();
            const auto v4 = SimdType::load_aligned(&state.at_unsafe(basis4));
            const auto v5 = v4.template permute_complex_lanes_xor<(1ULL << TargetBit0)>();
            const auto v6 = v4.template permute_complex_lanes_xor<(1ULL << TargetBit1)>();
            const auto v7 = v4.template permute_complex_lanes_xor<(1ULL << TargetBit0) |
                                                                  (1ULL << TargetBit1)>();
            const Kokkos::Array<SimdType, 8> values{v0, v1, v2, v3, v4, v5, v6, v7};
            prepared.template dot<0>(values).store_aligned(&state.at_unsafe(basis0));
            prepared.template dot<4>(values).store_aligned(&state.at_unsafe(basis4));
        });
}

template <typename Rows,
          std::size_t TargetBit0,
          std::size_t TargetBit1,
          std::size_t TargetBit2,
          UpdatableStateVector State>
void three_target_dense_matrix_gate_simd_low(std::uint64_t control_mask,
                                             std::uint64_t control_value_mask,
                                             const Matrix8x8<State::prec>& matrix,
                                             State& state) {
    using SimdType = SimdComplex<State::prec>;
    constexpr std::size_t complex_lanes = SimdType::complex_lanes;
    static_assert(TargetBit0 < TargetBit1 && TargetBit1 < TargetBit2);
    static_assert((1ULL << TargetBit2) < complex_lanes);
    const std::uint64_t skip_mask = control_mask;

    const auto prepared =
        Rows::template prepare<SimdType, TargetBit0, TargetBit1, TargetBit2>(matrix);

    const std::uint64_t flat_span = state.flat_dim() >> std::popcount(skip_mask);
    Kokkos::parallel_for(
        "three_target_dense_matrix_gate_simd_low",
        Kokkos::RangePolicy<SpaceType<State::space>>(0, flat_span / complex_lanes),
        KOKKOS_LAMBDA(std::uint64_t g) {
            const std::uint64_t basis0 =
                insert_zero_at_mask_positions(g * complex_lanes, skip_mask) | control_value_mask;
            const auto v0 = SimdType::load_aligned(&state.at_unsafe(basis0));
            const auto v1 = v0.template permute_complex_lanes_xor<(1ULL << TargetBit0)>();
            const auto v2 = v0.template permute_complex_lanes_xor<(1ULL << TargetBit1)>();
            const auto v3 = v0.template permute_complex_lanes_xor<(1ULL << TargetBit0) |
                                                                  (1ULL << TargetBit1)>();
            const auto v4 = v0.template permute_complex_lanes_xor<(1ULL << TargetBit2)>();
            const auto v5 = v0.template permute_complex_lanes_xor<(1ULL << TargetBit0) |
                                                                  (1ULL << TargetBit2)>();
            const auto v6 = v0.template permute_complex_lanes_xor<(1ULL << TargetBit1) |
                                                                  (1ULL << TargetBit2)>();
            const auto v7 =
                v0.template permute_complex_lanes_xor<(1ULL << TargetBit0) | (1ULL << TargetBit1) |
                                                      (1ULL << TargetBit2)>();
            const Kokkos::Array<SimdType, 8> values{v0, v1, v2, v3, v4, v5, v6, v7};
            prepared.template dot<0>(values).store_aligned(&state.at_unsafe(basis0));
        });
}

// clang-format off
template <CoefKind M00, CoefKind M01, CoefKind M02, CoefKind M03, CoefKind M04, CoefKind M05, CoefKind M06, CoefKind M07,
          CoefKind M10, CoefKind M11, CoefKind M12, CoefKind M13, CoefKind M14, CoefKind M15, CoefKind M16, CoefKind M17,
          CoefKind M20, CoefKind M21, CoefKind M22, CoefKind M23, CoefKind M24, CoefKind M25, CoefKind M26, CoefKind M27,
          CoefKind M30, CoefKind M31, CoefKind M32, CoefKind M33, CoefKind M34, CoefKind M35, CoefKind M36, CoefKind M37,
          CoefKind M40, CoefKind M41, CoefKind M42, CoefKind M43, CoefKind M44, CoefKind M45, CoefKind M46, CoefKind M47,
          CoefKind M50, CoefKind M51, CoefKind M52, CoefKind M53, CoefKind M54, CoefKind M55, CoefKind M56, CoefKind M57,
          CoefKind M60, CoefKind M61, CoefKind M62, CoefKind M63, CoefKind M64, CoefKind M65, CoefKind M66, CoefKind M67,
          CoefKind M70, CoefKind M71, CoefKind M72, CoefKind M73, CoefKind M74, CoefKind M75, CoefKind M76, CoefKind M77,
          UpdatableStateVector State>
// clang-format on
void three_target_dense_matrix_gate(std::uint64_t target_mask,
                                    std::uint64_t control_mask,
                                    std::uint64_t control_value_mask,
                                    const Matrix8x8<State::prec>& matrix,
                                    State& state) {
    // clang-format off
    using Rows = MatrixRows<8,
        M00, M01, M02, M03, M04, M05, M06, M07,
        M10, M11, M12, M13, M14, M15, M16, M17,
        M20, M21, M22, M23, M24, M25, M26, M27,
        M30, M31, M32, M33, M34, M35, M36, M37,
        M40, M41, M42, M43, M44, M45, M46, M47,
        M50, M51, M52, M53, M54, M55, M56, M57,
        M60, M61, M62, M63, M64, M65, M66, M67,
        M70, M71, M72, M73, M74, M75, M76, M77>;
    // clang-format on
#ifdef SCALUQ_HAS_HOST_SIMD
    if constexpr (supports_gate_simd<State>) {
        using Packet = SimdComplex<State::prec>;
        constexpr auto lanes = Packet::complex_lanes;
        if (can_use_gate_simd(control_mask, state)) {
            dispatch_inlane_targets<3, lanes>(
                target_mask & (lanes - 1), [&]<std::size_t... Bits>(std::index_sequence<Bits...>) {
                    if constexpr (sizeof...(Bits) == 0) {
                        three_target_dense_matrix_gate_high<Rows, Packet>(
                            target_mask, control_mask, control_value_mask, matrix, state);
                    } else if constexpr (sizeof...(Bits) == 1) {
                        three_target_dense_matrix_gate_simd_middle1<Rows, Bits...>(
                            target_mask, control_mask, control_value_mask, matrix, state);
                    } else if constexpr (sizeof...(Bits) == 2) {
                        three_target_dense_matrix_gate_simd_middle2<Rows, Bits...>(
                            target_mask, control_mask, control_value_mask, matrix, state);
                    } else {
                        three_target_dense_matrix_gate_simd_low<Rows, Bits...>(
                            control_mask, control_value_mask, matrix, state);
                    }
                });
            return;
        }
    }
#endif
    three_target_dense_matrix_gate_high<Rows, Complex<State::prec>>(
        target_mask, control_mask, control_value_mask, matrix, state);
}

}  // namespace scaluq::internal
