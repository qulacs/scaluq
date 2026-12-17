#pragma once

namespace scaluq::internal {

template <CoefKind Kind, typename Packet, UpdatableStateVector State>
void zero_target_dense_matrix_gate_packet(std::uint64_t control_mask,
                                          std::uint64_t control_value_mask,
                                          Complex<State::prec> matrix,
                                          State& state) {
    constexpr std::size_t complex_lanes = Packet::complex_lanes;
    using Coef = CoefFor<Packet, Kind>;
    const auto coef = Coef::splat(matrix);

    const std::uint64_t flat_span = state.flat_dim() >> std::popcount(control_mask);
    Kokkos::parallel_for(
        "zero_target_dense_matrix_gate_packet",
        Kokkos::RangePolicy<SpaceType<State::space>>(0, flat_span / complex_lanes),
        KOKKOS_LAMBDA(std::uint64_t g) {
            const std::uint64_t compressed_base = g * complex_lanes;
            const std::uint64_t basis =
                insert_zero_at_mask_positions(compressed_base, control_mask) | control_value_mask;
            const auto value = Packet::load_aligned(&state.at_unsafe(basis));
            (coef * value).store_aligned(&state.at_unsafe(basis));
        });
}

template <CoefKind Kind, UpdatableStateVector State>
void zero_target_dense_matrix_gate(std::uint64_t control_mask,
                                   std::uint64_t control_value_mask,
                                   Complex<State::prec> matrix,
                                   State& state) {
    if constexpr (supports_gate_simd<State>) {
        if (can_use_gate_simd(control_mask, state)) {
            zero_target_dense_matrix_gate_packet<Kind, SimdComplex<State::prec>>(
                control_mask, control_value_mask, matrix, state);
            return;
        }
    }
    zero_target_dense_matrix_gate_packet<Kind, Complex<State::prec>>(
        control_mask, control_value_mask, matrix, state);
}

}  // namespace scaluq::internal
