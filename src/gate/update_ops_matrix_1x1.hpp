#pragma once

namespace scaluq::internal {

template <CoefKind Kind,
          typename Packet,
          UpdatableStateVector State,
          typename Access = AlignedGateAccess<Packet>>
void zero_target_dense_matrix_gate_packet(std::uint64_t control_mask,
                                          std::uint64_t control_value_mask,
                                          Complex<State::prec> matrix,
                                          State& state,
                                          Access access = {}) {
    using Coef = CoefFor<Packet, Kind>;
    const auto coef = Coef::splat(matrix);

    parallel_for_gate_packets<Packet>(
        "zero_target_dense_matrix_gate_packet",
        state,
        control_mask,
        control_value_mask,
        KOKKOS_LAMBDA(Complex<State::prec> * p) { access.store(p, coef * access.load(p)); });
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
        // One multiply per amplitude rarely pays for packing on AVX2 unless
        // it also replaces scalar half-precision conversions.
        if constexpr (sizeof(Float<State::prec>) == 2) {
            if (can_pack_gate(control_mask, state)) {
                using Packet = SimdComplex<State::prec>;
                zero_target_dense_matrix_gate_packet<Kind, Packet>(
                    control_mask,
                    control_value_mask,
                    matrix,
                    state,
                    typename Packet::Packed(control_mask));
                return;
            }
        }
    }
    zero_target_dense_matrix_gate_packet<Kind, Complex<State::prec>>(
        control_mask, control_value_mask, matrix, state);
}

}  // namespace scaluq::internal
