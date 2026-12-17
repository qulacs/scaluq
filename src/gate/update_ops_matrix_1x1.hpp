#pragma once

namespace scaluq::internal {

template <CoefKind Kind, typename Packet, UpdatableStateVector State>
void zero_target_dense_matrix_gate_packet(std::uint64_t control_mask,
                                          std::uint64_t control_value_mask,
                                          Complex<State::prec> matrix,
                                          State& state) {
    using Coef = CoefFor<Packet, Kind>;
    const auto coef = Coef::splat(matrix);

    parallel_for_gate_packets<Packet>(
        "zero_target_dense_matrix_gate_packet",
        state,
        control_mask,
        control_value_mask,
        KOKKOS_LAMBDA(Complex<State::prec> * p) {
            (coef * Packet::load_aligned(p)).store_aligned(p);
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
