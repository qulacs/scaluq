#pragma once

#include "../constant.hpp"
#include "../state/state_vector.hpp"
#include "../state/state_vector_batched.hpp"
#include "../util/batched_gate_tiles.hpp"
#include "../util/math.hpp"

namespace scaluq {
template <Precision Prec>
struct PauliOperator;
}

namespace scaluq::internal {

template <UpdatableStateVector State>
struct ApplyPauliFunctor {
    static constexpr Precision Prec = State::prec;
    State state;
    std::uint64_t control_mask;
    std::uint64_t control_value_mask;
    std::uint64_t bit_flip_mask;
    std::uint64_t phase_flip_mask;
    Complex<Prec> coef;
    Complex<Prec> global_phase;

    KOKKOS_INLINE_FUNCTION void operator()(std::uint64_t i) const {
        if (bit_flip_mask == 0) {
            const std::uint64_t state_idx =
                insert_zero_at_mask_positions(i, control_mask) | control_value_mask;
            state.at_unsafe(state_idx) *=
                (Kokkos::popcount(state_idx & phase_flip_mask) & 1) ? -coef : coef;
            return;
        }

        const std::uint64_t pivot = Kokkos::bit_width(bit_flip_mask) - 1;
        const std::uint64_t basis_0 =
            insert_zero_at_mask_positions(i, control_mask | 1ULL << pivot) | control_value_mask;
        const std::uint64_t basis_1 = basis_0 ^ bit_flip_mask;
        Complex<Prec> tmp1 = state.at_unsafe(basis_0) * global_phase;
        Complex<Prec> tmp2 = state.at_unsafe(basis_1) * global_phase;
        if (Kokkos::popcount(basis_0 & phase_flip_mask) & 1) tmp2 = -tmp2;
        if (Kokkos::popcount(basis_1 & phase_flip_mask) & 1) tmp1 = -tmp1;
        state.at_unsafe(basis_0) = tmp2 * coef;
        state.at_unsafe(basis_1) = tmp1 * coef;
    }
};

template <UpdatableStateVector State>
void apply_pauli(std::uint64_t control_mask,
                 std::uint64_t control_value_mask,
                 std::uint64_t bit_flip_mask,
                 std::uint64_t phase_flip_mask,
                 Complex<State::prec> coef,
                 State& state) {
    const std::uint64_t flat_dim = state.flat_dim();
    const std::uint64_t global_phase_90rot_count = std::popcount(bit_flip_mask & phase_flip_mask);
    const Complex<State::prec> global_phase =
        PHASE_M90ROT<State::prec>()[global_phase_90rot_count % 4];
    const std::uint64_t range_size =
        flat_dim >> (std::popcount(control_mask) + (bit_flip_mask != 0));
    Kokkos::parallel_for("apply_pauli",
                         Kokkos::RangePolicy<SpaceType<State::space>>(0, range_size),
                         ApplyPauliFunctor<State>{state,
                                                  control_mask,
                                                  control_value_mask,
                                                  bit_flip_mask,
                                                  phase_flip_mask,
                                                  coef,
                                                  global_phase});
}

template <Precision Prec, ExecutionSpace Space>
void apply_pauli(std::uint64_t control_mask,
                 std::uint64_t control_value_mask,
                 const Kokkos::View<PauliOperator<Prec>*, SpaceType<Space>>& ops,
                 StateVectorBatched<Prec, Space>& states) {
    const BatchedGateTiles tiles(ops.extent(0), states.dim() >> std::popcount(control_mask));
    Kokkos::parallel_for(
        "apply_pauli",
        Kokkos::TeamPolicy<SpaceType<Space>>(ops.extent(0) * tiles.count, Kokkos::AUTO),
        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<SpaceType<Space>>::member_type& team) {
            const auto tile = tiles.tile_for_rank(team.league_rank());
            const auto batch_id = tile.batch_id;
            auto bit_flip_mask = ops(batch_id)._bit_flip_mask;
            auto phase_flip_mask = ops(batch_id)._phase_flip_mask;
            Complex<Prec> coef = ops(batch_id)._coef;

            if (bit_flip_mask == 0) {
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, tile.begin, tile.end),
                                     [&](const std::uint64_t i) {
                                         std::uint64_t state_idx =
                                             insert_zero_at_mask_positions(i, control_mask) |
                                             control_value_mask;
                                         if (Kokkos::popcount(state_idx & phase_flip_mask) & 1) {
                                             states._raw(batch_id, state_idx) *= -coef;
                                         } else {
                                             states._raw(batch_id, state_idx) *= coef;
                                         }
                                     });
            } else {
                std::uint64_t pivot = Kokkos::bit_width(bit_flip_mask) - 1;
                std::uint64_t global_phase_90rot_count =
                    Kokkos::popcount(bit_flip_mask & phase_flip_mask);
                Complex<Prec> global_phase = PHASE_M90ROT<Prec>()[global_phase_90rot_count % 4];
                Kokkos::parallel_for(
                    Kokkos::TeamThreadRange(team, tile.begin >> 1, tile.end >> 1),
                    [&](const std::uint64_t i) {
                        std::uint64_t basis_0 =
                            insert_zero_at_mask_positions(i, control_mask | 1ULL << pivot) |
                            control_value_mask;
                        std::uint64_t basis_1 = basis_0 ^ bit_flip_mask;
                        Complex<Prec> tmp1 = states._raw(batch_id, basis_0) * global_phase;
                        Complex<Prec> tmp2 = states._raw(batch_id, basis_1) * global_phase;
                        if (Kokkos::popcount(basis_0 & phase_flip_mask) & 1) tmp2 = -tmp2;
                        if (Kokkos::popcount(basis_1 & phase_flip_mask) & 1) tmp1 = -tmp1;
                        states._raw(batch_id, basis_0) = tmp2 * coef;
                        states._raw(batch_id, basis_1) = tmp1 * coef;
                    });
            }
        });
}
template <Precision Prec, ExecutionSpace Space>
void apply_pauli(std::uint64_t control_mask,
                 std::uint64_t control_value_mask,
                 const Kokkos::View<PauliOperator<Prec>*, SpaceType<Space>>& ops,
                 const Kokkos::View<std::uint64_t*, Kokkos::SharedSpace>& row_ptr,
                 StateVectorBatched<Prec, Space>& states,
                 std::uint64_t batch_size) {
    if (!batch_size)
        throw std::invalid_argument("Operator application batch_size must be positive.");
    using Sp = SpaceType<Space>;
    if (states.batch_size() + 1 != row_ptr.extent(0)) {
        throw std::runtime_error(
            "apply_pauli: batch size of states and ops must be same, and row_ptr extent must be "
            "batch_size + 1");
    }
    auto results = StateVectorBatched<Prec, Space>::uninitialized_state(states.batch_size(),
                                                                        states.n_qubits());
    results.set_zero_norm_state();
    std::uint64_t dim = states.dim();
    std::uint64_t rsize = row_ptr.extent(0) - 1;
    for (std::uint64_t b = 0; b < rsize; b += batch_size)
        Kokkos::parallel_for(
            "apply_pauli",
            Kokkos::TeamPolicy<Sp>(Sp(), std::min(batch_size, rsize - b), Kokkos::AUTO),
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<Sp>::member_type& team) {
                std::uint64_t batch_id = team.league_rank() + b;
                Kokkos::parallel_for(
                    Kokkos::TeamThreadRange(team,
                                            (dim + 1) >> (Kokkos::popcount(control_mask) + 1)),
                    [&](const std::uint64_t i) {
                        for (std::uint64_t j = row_ptr(batch_id); j < row_ptr(batch_id + 1); ++j) {
                            auto bit_flip_mask = ops(j)._bit_flip_mask;
                            auto phase_flip_mask = ops(j)._phase_flip_mask;
                            Complex<Prec> coef = ops(j)._coef;

                            if (bit_flip_mask == 0) {
                                for (std::uint64_t ii : {2 * i, 2 * i + 1}) {
                                    if (ii >= dim) continue;
                                    std::uint64_t state_idx =
                                        insert_zero_at_mask_positions(ii, control_mask) |
                                        control_value_mask;
                                    Complex<Prec> ctr = coef * states._raw(batch_id, state_idx);
                                    if (Kokkos::popcount(state_idx & phase_flip_mask) & 1) {
                                        results._raw(batch_id, state_idx) -= ctr;
                                    } else {
                                        results._raw(batch_id, state_idx) += ctr;
                                    }
                                }
                            } else {
                                std::uint64_t pivot = Kokkos::bit_width(bit_flip_mask) - 1;
                                std::uint64_t global_phase_90rot_count =
                                    Kokkos::popcount(bit_flip_mask & phase_flip_mask);
                                Complex<Prec> global_phase =
                                    PHASE_M90ROT<Prec>()[global_phase_90rot_count % 4];
                                std::uint64_t basis_0 =
                                    insert_zero_at_mask_positions(i, control_mask | 1ULL << pivot) |
                                    control_value_mask;
                                std::uint64_t basis_1 = basis_0 ^ bit_flip_mask;
                                Complex<Prec> tmp1 = states._raw(batch_id, basis_0) * global_phase;
                                Complex<Prec> tmp2 = states._raw(batch_id, basis_1) * global_phase;
                                if (Kokkos::popcount(basis_0 & phase_flip_mask) & 1) tmp2 = -tmp2;
                                if (Kokkos::popcount(basis_1 & phase_flip_mask) & 1) tmp1 = -tmp1;
                                Kokkos::atomic_add(&results._raw(batch_id, basis_0), tmp2 * coef);
                                Kokkos::atomic_add(&results._raw(batch_id, basis_1), tmp1 * coef);
                            }
                        }
                    });
            });
    states = results;
}

// Applies a single-qubit Pauli rotation with a real coefficient through the specialized
// RX/RY/RZ kernels and returns true. Returns false without touching the state otherwise.
// Defined in src/gate/update_ops_standard.cpp.
template <UpdatableStateVector State>
bool apply_single_qubit_pauli_rotation(std::uint64_t control_mask,
                                       std::uint64_t control_value_mask,
                                       std::uint64_t bit_flip_mask,
                                       std::uint64_t phase_flip_mask,
                                       Complex<State::prec> coef,
                                       Float<State::prec> angle,
                                       State& state);
template <Precision Prec, ExecutionSpace Space>
bool apply_single_qubit_pauli_rotation(std::uint64_t control_mask,
                                       std::uint64_t control_value_mask,
                                       std::uint64_t bit_flip_mask,
                                       std::uint64_t phase_flip_mask,
                                       Complex<Prec> coef,
                                       Float<Prec> pcoef,
                                       const Kokkos::View<Float<Prec>*, SpaceType<Space>>& params,
                                       StateVectorBatched<Prec, Space>& states);

template <UpdatableStateVector State>
void apply_pauli_rotation(std::uint64_t control_mask,
                          std::uint64_t control_value_mask,
                          std::uint64_t bit_flip_mask,
                          std::uint64_t phase_flip_mask,
                          Complex<State::prec> coef,
                          Float<State::prec> angle,
                          State& state) {
    if (apply_single_qubit_pauli_rotation(
            control_mask, control_value_mask, bit_flip_mask, phase_flip_mask, coef, angle, state)) {
        return;
    }
    const std::uint64_t flat_dim = state.flat_dim();
    std::uint64_t global_phase_90_rot_count = std::popcount(bit_flip_mask & phase_flip_mask);
    Complex<State::prec> true_angle = angle * coef;
    Complex<State::prec> half_angle = true_angle / Float<State::prec>{2};
    const Complex<State::prec> cosval = internal::cos(-half_angle);
    const Complex<State::prec> sinval = internal::sin(-half_angle);
    if (bit_flip_mask == 0) {
        const Complex<State::prec> cval_min = cosval - Complex<State::prec>(0, 1) * sinval;
        const Complex<State::prec> cval_pls = cosval + Complex<State::prec>(0, 1) * sinval;
        Kokkos::parallel_for(
            "apply_pauli_rotation",
            Kokkos::RangePolicy<SpaceType<State::space>>(0,
                                                         flat_dim >> std::popcount(control_mask)),
            KOKKOS_LAMBDA(std::uint64_t i) {
                std::uint64_t state_idx =
                    insert_zero_at_mask_positions(i, control_mask) | control_value_mask;
                if (Kokkos::popcount(state_idx & phase_flip_mask) & 1) {
                    state.at_unsafe(state_idx) *= cval_min;
                } else {
                    state.at_unsafe(state_idx) *= cval_pls;
                }
            });
        return;
    }
    std::uint64_t pivot = Kokkos::bit_width(bit_flip_mask) - 1;
    Kokkos::parallel_for(
        "apply_pauli_rotation",
        Kokkos::RangePolicy<SpaceType<State::space>>(0,
                                                     flat_dim >> (std::popcount(control_mask) + 1)),
        KOKKOS_LAMBDA(std::uint64_t i) {
            std::uint64_t basis_0 =
                insert_zero_at_mask_positions(i, control_mask | 1ULL << pivot) | control_value_mask;
            std::uint64_t basis_1 = basis_0 ^ bit_flip_mask;

            int bit_parity_0 = Kokkos::popcount(basis_0 & phase_flip_mask) & 1;
            int bit_parity_1 = Kokkos::popcount(basis_1 & phase_flip_mask) & 1;

            // fetch values
            Complex<State::prec> cval_0 = state.at_unsafe(basis_0);
            Complex<State::prec> cval_1 = state.at_unsafe(basis_1);

            // set values
            state.at_unsafe(basis_0) =
                cosval * cval_0 +
                Complex<State::prec>(0, 1) * sinval * cval_1 *
                    PHASE_M90ROT<State::prec>()[(global_phase_90_rot_count + bit_parity_0 * 2) % 4];
            state.at_unsafe(basis_1) =
                cosval * cval_1 +
                Complex<State::prec>(0, 1) * sinval * cval_0 *
                    PHASE_M90ROT<State::prec>()[(global_phase_90_rot_count + bit_parity_1 * 2) % 4];
        });
}
template <Precision Prec, ExecutionSpace Space>
void apply_pauli_rotation(std::uint64_t control_mask,
                          std::uint64_t control_value_mask,
                          std::uint64_t bit_flip_mask,
                          std::uint64_t phase_flip_mask,
                          Complex<Prec> coef,
                          Float<Prec> pcoef,
                          const Kokkos::View<Float<Prec>*, SpaceType<Space>>& params,
                          StateVectorBatched<Prec, Space>& states) {
    if (apply_single_qubit_pauli_rotation(control_mask,
                                          control_value_mask,
                                          bit_flip_mask,
                                          phase_flip_mask,
                                          coef,
                                          pcoef,
                                          params,
                                          states)) {
        return;
    }
    std::uint64_t global_phase_90_rot_count = std::popcount(bit_flip_mask & phase_flip_mask);
    const BatchedGateTiles tiles(
        states.batch_size(), states.dim() >> (std::popcount(control_mask) + (bit_flip_mask != 0)));
    auto team_policy =
        Kokkos::TeamPolicy<SpaceType<Space>>(states.batch_size() * tiles.count, Kokkos::AUTO);
    Kokkos::parallel_for(
        "apply_pauli_rotation",
        team_policy,
        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<SpaceType<Space>>::member_type& team) {
            const auto tile = tiles.tile_for_rank(team.league_rank());
            const auto batch_id = tile.batch_id;
            const Float<Prec> angle = pcoef * params(batch_id);
            const Complex<Prec> true_angle = angle * coef;
            const Complex<Prec> cosval = internal::cos(-true_angle / Float<Prec>{2});
            const Complex<Prec> sinval = internal::sin(-true_angle / Float<Prec>{2});
            if (bit_flip_mask == 0) {
                const Complex<Prec> cval_min = cosval - Complex<Prec>(0, 1) * sinval;
                const Complex<Prec> cval_pls = cosval + Complex<Prec>(0, 1) * sinval;
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, tile.begin, tile.end),
                                     [&](const std::uint64_t i) {
                                         std::uint64_t state_idx =
                                             insert_zero_at_mask_positions(i, control_mask) |
                                             control_value_mask;
                                         if (Kokkos::popcount(state_idx & phase_flip_mask) & 1) {
                                             states._raw(batch_id, state_idx) *= cval_min;
                                         } else {
                                             states._raw(batch_id, state_idx) *= cval_pls;
                                         }
                                     });
            } else {
                std::uint64_t pivot = Kokkos::bit_width(bit_flip_mask) - 1;
                Kokkos::parallel_for(
                    Kokkos::TeamThreadRange(team, tile.begin, tile.end),
                    [&](const std::uint64_t i) {
                        std::uint64_t basis_0 =
                            insert_zero_at_mask_positions(i, control_mask | 1ULL << pivot) |
                            control_value_mask;
                        std::uint64_t basis_1 = basis_0 ^ bit_flip_mask;
                        int bit_parity_0 = Kokkos::popcount(basis_0 & phase_flip_mask) & 1;
                        int bit_parity_1 = Kokkos::popcount(basis_1 & phase_flip_mask) & 1;
                        Complex<Prec> cval_0 = states._raw(batch_id, basis_0);
                        Complex<Prec> cval_1 = states._raw(batch_id, basis_1);
                        states._raw(batch_id, basis_0) =
                            cosval * cval_0 +
                            Complex<Prec>(0, 1) * sinval * cval_1 *
                                PHASE_M90ROT<
                                    Prec>()[(global_phase_90_rot_count + bit_parity_0 * 2) % 4];
                        states._raw(batch_id, basis_1) =
                            cosval * cval_1 +
                            Complex<Prec>(0, 1) * sinval * cval_0 *
                                PHASE_M90ROT<
                                    Prec>()[(global_phase_90_rot_count + bit_parity_1 * 2) % 4];
                    });
            }
        });
}
}  // namespace scaluq::internal
