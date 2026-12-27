#include <algorithm>
#include <array>
#include <cmath>
#include <scaluq/constant.hpp>
#include <scaluq/gate/gate_factory.hpp>
#include <scaluq/gate/merge_gate.hpp>
#include <scaluq/prec_space.hpp>
#include <scaluq/util/utility.hpp>
#include <utility>

namespace scaluq {

namespace {
constexpr std::int64_t local_dimension_limit = 4;

bool finite_matrix(const ComplexMatrix& matrix) {
    return std::all_of(
        matrix.data(), matrix.data() + matrix.rows() * matrix.cols(), [](auto value) {
            return std::isfinite(value.real()) && std::isfinite(value.imag());
        });
}

template <bool Left>
void multiply_local_gate(ComplexMatrix& matrix,
                         const ComplexMatrix& local,
                         std::uint64_t target_mask,
                         std::uint64_t control_mask,
                         std::uint64_t control_value_mask) {
    const auto dimension = static_cast<std::uint64_t>(matrix.rows());
    const auto local_dimension = local.rows();
    const auto skip_mask = target_mask | control_mask;
    const auto blocks = dimension >> std::popcount(skip_mask);
    const auto spectator_mask = (dimension - 1) & ~target_mask;
    std::array<std::uint64_t, local_dimension_limit> offsets;
    for (std::int64_t i = 0; i < local_dimension; ++i) {
        offsets[i] = internal::insert_zero_at_mask_positions(i, spectator_mask);
    }

    for (std::uint64_t block = 0; block < blocks; ++block) {
        const auto basis =
            internal::insert_zero_at_mask_positions(block, skip_mask) | control_value_mask;
        for (std::int64_t axis = 0; axis < matrix.rows(); ++axis) {
            auto entry = [&](std::int64_t i) -> StdComplex& {
                if constexpr (Left)
                    return matrix(basis | offsets[i], axis);
                else
                    return matrix(axis, basis | offsets[i]);
            };
            // Preserve the whole row or column block before overwriting any of it.
            std::array<StdComplex, local_dimension_limit> input;
            for (std::int64_t i = 0; i < local_dimension; ++i) input[i] = entry(i);
            for (std::int64_t i = 0; i < local_dimension; ++i) {
                StdComplex sum{};
                for (std::int64_t j = 0; j < local_dimension; ++j) {
                    if constexpr (Left)
                        sum += local(i, j) * input[j];
                    else
                        sum += input[j] * local(j, i);
                }
                entry(i) = sum;
            }
        }
    }
}
}  // namespace

template <Precision Prec, ExecutionSpace Space>
std::pair<Gate<Prec>, double> merge_gate_dense_matrix(const Gate<Prec>& gate1,
                                                      const Gate<Prec>& gate2) {
    // 1. 制御ビットが一致する箇所のビットを立てる
    auto common_control_mask = gate1->control_qubit_mask() & gate2->control_qubit_mask();
    // 2. かつ，制御ビットの値も一致する箇所のみビットを立てる
    common_control_mask &= ~(gate1->control_value_mask() ^ gate2->control_value_mask());
    auto common_control_value_mask = common_control_mask & gate1->control_value_mask();
    // 3. 制御ビットが共通しない操作ビットが合成後の操作ビット
    auto merged_operand_mask =
        (gate1->operand_qubit_mask() | gate2->operand_qubit_mask()) & ~common_control_mask;
    auto merged_operand_vector = internal::mask_to_vector(merged_operand_mask);

    const auto expand = [&](const Gate<Prec>& op, ComplexMatrix local) {
        const auto targets = op->target_qubit_list();
        const auto controls = op->control_qubit_mask() & ~common_control_mask;
        if (controls == 0 && targets == merged_operand_vector) return local;
        return internal::get_expanded_matrix(local,
                                             targets,
                                             controls,
                                             op->control_value_mask() & ~common_control_mask,
                                             merged_operand_vector);
    };
    const auto matrix = [&]() -> ComplexMatrix {
        auto local1 = gate1->get_matrix();
        auto local2 = gate2->get_matrix();
        const bool first_is_smaller = local1.rows() < local2.rows();
        const auto& small = first_is_smaller ? local1 : local2;
        if (merged_operand_vector.size() < 4 || small.rows() > local_dimension_limit ||
            !finite_matrix(local1) || !finite_matrix(local2)) {
            const auto first = expand(gate1, std::move(local1));
            const auto second = expand(gate2, std::move(local2));
            return second * first;
        }

        // Embed only the larger gate. The smaller gate couples a few entries at a time,
        // and acts as identity outside its controls.
        const auto& op = first_is_smaller ? gate1 : gate2;
        const auto local_mask = [&](std::uint64_t global_mask) {
            std::uint64_t mask = 0;
            for (std::size_t i = 0; i < merged_operand_vector.size(); ++i) {
                mask |= ((global_mask >> merged_operand_vector[i]) & 1ULL) << i;
            }
            return mask;
        };
        const auto targets = local_mask(op->target_qubit_mask());
        const auto controls = local_mask(op->control_qubit_mask() & ~common_control_mask);
        const auto values = local_mask(op->control_value_mask()) & controls;
        if (first_is_smaller) {
            auto result = expand(gate2, std::move(local2));
            multiply_local_gate<false>(result, small, targets, controls, values);
            return result;
        }
        auto result = expand(gate1, std::move(local1));
        multiply_local_gate<true>(result, small, targets, controls, values);
        return result;
    }();
    return {gate::DenseMatrix<Prec, Space>(
                merged_operand_vector,
                matrix,
                internal::mask_to_vector(common_control_mask),
                internal::mask_to_vector(common_control_mask, common_control_value_mask)),
            0.};
}

template <>
std::pair<Gate<internal::Prec>, double> merge_gate<internal::Prec, internal::Space>(
    const Gate<internal::Prec>& gate1, const Gate<internal::Prec>& gate2) {
    constexpr double eps = 1e-12;

    GateType gate_type1 = gate1.gate_type();
    GateType gate_type2 = gate2.gate_type();

    if (gate_type1 == GateType::Probabilistic || gate_type2 == GateType::Probabilistic) {
        throw std::runtime_error(
            "merge_gate(const Gate<Prec>&, const Gate<Prec>&): "
            "ProbabilisticGate is not supported.");
    }
    if (gate_type1 == GateType::Permutation || gate_type2 == GateType::Permutation) {
        throw std::runtime_error(
            "merge_gate(const Gate<Prec>&, const Gate<Prec>&): "
            "PermutationGate is not supported.");
    }

    if (gate_type1 == GateType::I) return {gate2, 0.};
    if (gate_type2 == GateType::I) return {gate1, 0.};

    auto gate1_control_mask = gate1->control_qubit_mask();
    auto gate2_control_mask = gate2->control_qubit_mask();

    auto gate1_control_value_mask = gate1->control_value_mask();
    auto gate2_control_value_mask = gate2->control_value_mask();

    if (gate_type1 == GateType::GlobalPhase && gate1_control_mask == 0)
        return {gate2, GlobalPhaseGate<internal::Prec>(gate1)->phase()};
    if (gate_type2 == GateType::GlobalPhase && gate2_control_mask == 0)
        return {gate1, GlobalPhaseGate<internal::Prec>(gate2)->phase()};

    // 制御ビットとその値がすべて一致しないとき，密行列に直してから合成
    if (!(gate1_control_mask == gate2_control_mask &&
          gate1_control_value_mask == gate2_control_value_mask))
        return merge_gate_dense_matrix<internal::Prec, internal::Space>(gate1, gate2);
    auto control_qubit_list = gate1->control_qubit_list();
    auto control_value_list = gate1->control_value_list();

    // Special case: Zero qubit
    if (gate_type1 == GateType::GlobalPhase && gate_type2 == GateType::GlobalPhase) {
        return {
            gate::GlobalPhase<internal::Prec>(GlobalPhaseGate<internal::Prec>(gate1)->phase() +
                                                  GlobalPhaseGate<internal::Prec>(gate2)->phase(),
                                              control_qubit_list,
                                              control_value_list),
            0.};
    }

    // Special case: Pauli
    auto get_pauli_id = [&](GateType gate_type) -> std::optional<std::uint64_t> {
        if (gate_type == GateType::I) return 0;
        if (gate_type == GateType::X) return 1;
        if (gate_type == GateType::Y) return 2;
        if (gate_type == GateType::Z) return 3;
        return std::nullopt;
    };
    auto pauli_id1 = get_pauli_id(gate_type1);
    auto pauli_id2 = get_pauli_id(gate_type2);
    assert(!pauli_id1 || pauli_id1 != 0);
    assert(!pauli_id2 || pauli_id2 != 0);
    if (pauli_id1 && pauli_id2) {
        std::uint64_t target1 = gate1->target_qubit_list()[0];
        std::uint64_t target2 = gate2->target_qubit_list()[0];
        if (target1 == target2) {
            if (pauli_id1 == pauli_id2) return {gate::I<internal::Prec>(), 0.};
            if (pauli_id1 == 1) {
                if (pauli_id2 == 2) {
                    if (gate1_control_mask == 0) {
                        return {gate::Z<internal::Prec>(
                                    target1, control_qubit_list, control_value_list),
                                -Kokkos::numbers::pi / 2};
                    }
                }
                if (pauli_id2 == 3) {
                    if (gate1_control_mask == 0) {
                        return {gate::Y<internal::Prec>(
                                    target1, control_qubit_list, control_value_list),
                                Kokkos::numbers::pi / 2};
                    }
                }
            }
            if (pauli_id1 == 2) {
                if (pauli_id2 == 3) {
                    if (gate1_control_mask == 0) {
                        return {gate::X<internal::Prec>(
                                    target1, control_qubit_list, control_value_list),
                                -Kokkos::numbers::pi / 2};
                    }
                }
                if (pauli_id2 == 1) {
                    if (gate1_control_mask == 0) {
                        return {gate::Z<internal::Prec>(
                                    target1, control_qubit_list, control_value_list),
                                Kokkos::numbers::pi / 2};
                    }
                }
            }
            if (pauli_id1 == 3) {
                if (pauli_id2 == 1) {
                    if (gate1_control_mask == 0) {
                        return {gate::Y<internal::Prec>(
                                    target1, control_qubit_list, control_value_list),
                                -Kokkos::numbers::pi / 2};
                    }
                }
                if (pauli_id2 == 2) {
                    if (gate1_control_mask == 0) {
                        return {gate::X<internal::Prec>(
                                    target1, control_qubit_list, control_value_list),
                                Kokkos::numbers::pi / 2};
                    }
                }
            }
        }
    }
    if ((pauli_id1 || gate1.gate_type() == GateType::Pauli) &&
        (pauli_id2 || gate2.gate_type() == GateType::Pauli)) {
        auto pauli1 =
            gate_type1 == GateType::Pauli
                ? PauliGate<internal::Prec>(gate1)->pauli()
                : PauliOperator<internal::Prec>(std::vector{gate1->target_qubit_list()[0]},
                                                std::vector{pauli_id1.value()});
        auto pauli2 =
            gate_type2 == GateType::Pauli
                ? PauliGate<internal::Prec>(gate2)->pauli()
                : PauliOperator<internal::Prec>(std::vector{gate2->target_qubit_list()[0]},
                                                std::vector{pauli_id2.value()});
        return {
            gate::Pauli<internal::Prec>(pauli2 * pauli1, control_qubit_list, control_value_list),
            0.};
    }

    // Special case: Phase
    auto get_oct_phase = [&](GateType gate_type) -> std::optional<std::uint64_t> {
        if (gate_type == GateType::I) return 0;
        if (gate_type == GateType::Z) return 4;
        if (gate_type == GateType::S) return 2;
        if (gate_type == GateType::Sdag) return 6;
        if (gate_type == GateType::T) return 1;
        if (gate_type == GateType::Tdag) return 7;
        return std::nullopt;
    };
    auto oct_phase_gate = [&](std::uint64_t oct_phase,
                              std::uint64_t target) -> std::optional<Gate<internal::Prec>> {
        oct_phase &= 7;
        if (oct_phase == 0) return gate::I<internal::Prec>();
        if (oct_phase == 4)
            return gate::Z<internal::Prec>(target, control_qubit_list, control_value_list);
        if (oct_phase == 2)
            return gate::S<internal::Prec>(target, control_qubit_list, control_value_list);
        if (oct_phase == 6)
            return gate::Sdag<internal::Prec>(target, control_qubit_list, control_value_list);
        if (oct_phase == 1)
            return gate::T<internal::Prec>(target, control_qubit_list, control_value_list);
        if (oct_phase == 7)
            return gate::Tdag<internal::Prec>(target, control_qubit_list, control_value_list);
        return std::nullopt;
    };
    auto oct_phase1 = get_oct_phase(gate_type1);
    auto oct_phase2 = get_oct_phase(gate_type2);
    if (oct_phase1 && oct_phase2) {
        std::uint64_t target1 = gate1->target_qubit_list()[0];
        std::uint64_t target2 = gate2->target_qubit_list()[0];
        if (target1 == target2) {
            auto g = oct_phase_gate((oct_phase1.value() + oct_phase2.value()) % 8, target1);
            if (g) return {g.value(), 0.};
        }
    }
    if ((oct_phase1 || gate_type1 == GateType::RZ || gate_type1 == GateType::U1) &&
        (oct_phase2 || gate_type2 == GateType::RZ || gate_type2 == GateType::U1)) {
        std::uint64_t target1 = gate1->target_qubit_list()[0];
        std::uint64_t target2 = gate2->target_qubit_list()[0];
        if (target1 == target2) {
            double phase1 = oct_phase1 ? oct_phase1.value() * Kokkos::numbers::pi / 4
                            : gate_type1 == GateType::RZ ? RZGate<internal::Prec>(gate1)->angle()
                                                         : U1Gate<internal::Prec>(gate1)->lambda();
            double global_phase1 =
                gate_type1 == GateType::RZ ? -RZGate<internal::Prec>(gate1)->angle() / 2. : 0.;
            double phase2 = oct_phase2 ? oct_phase2.value() * Kokkos::numbers::pi / 4
                            : gate_type2 == GateType::RZ ? RZGate<internal::Prec>(gate2)->angle()
                                                         : U1Gate<internal::Prec>(gate2)->lambda();
            double global_phase2 =
                gate_type2 == GateType::RZ ? -RZGate<internal::Prec>(gate2)->angle() / 2. : 0.;
            double global_phase = global_phase1 + global_phase2;
            if (std::abs(global_phase) < eps) global_phase = 0.;
            if (gate1_control_mask == 0 || global_phase == 0.) {
                return {gate::U1<internal::Prec>(
                            target1, phase1 + phase2, control_qubit_list, control_value_list),
                        global_phase};
            }
        }
    }

    // Special case: RX
    auto get_quad_rx = [&](GateType gate_type) -> std::optional<std::uint64_t> {
        if (gate_type == GateType::I) return 0;
        if (gate_type == GateType::X) return 2;
        if (gate_type == GateType::SqrtX) return 1;
        if (gate_type == GateType::SqrtXdag) return 3;
        return std::nullopt;
    };
    auto quad_rx_gate = [&](std::uint64_t quad_rx,
                            std::uint64_t target) -> std::optional<Gate<internal::Prec>> {
        quad_rx &= 3;
        if (quad_rx == 0) return gate::I<internal::Prec>();
        if (quad_rx == 2)
            return gate::X<internal::Prec>(target, control_qubit_list, control_value_list);
        if (quad_rx == 1)
            return gate::SqrtX<internal::Prec>(target, control_qubit_list, control_value_list);
        if (quad_rx == 3)
            return gate::SqrtXdag<internal::Prec>(target, control_qubit_list, control_value_list);
        return std::nullopt;
    };
    auto quad_rx1 = get_quad_rx(gate_type1);
    auto quad_rx2 = get_quad_rx(gate_type2);
    if (quad_rx1 && quad_rx2) {
        std::uint64_t target1 = gate1->target_qubit_list()[0];
        std::uint64_t target2 = gate2->target_qubit_list()[0];
        if (target1 == target2) {
            auto g = quad_rx_gate((quad_rx1.value() + quad_rx2.value()) % 4, target1);
            if (g) return {g.value(), 0.};
        }
    }
    if ((quad_rx1 || gate_type1 == GateType::RX) && (quad_rx2 || gate_type2 == GateType::RX)) {
        std::uint64_t target1 = gate1->target_qubit_list()[0];
        std::uint64_t target2 = gate2->target_qubit_list()[0];
        if (target1 == target2) {
            double angle1 = quad_rx1 ? quad_rx1.value() * Kokkos::numbers::pi / 2
                                     : RXGate<internal::Prec>(gate1)->angle();
            double global_phase1 = gate_type1 == GateType::RX ? 0. : angle1 / 2.;
            double angle2 = quad_rx2 ? quad_rx2.value() * Kokkos::numbers::pi / 2
                                     : RXGate<internal::Prec>(gate2)->angle();
            double global_phase2 = gate_type2 == GateType::RX ? 0. : angle2 / 2.;
            double global_phase = global_phase1 + global_phase2;
            if (std::abs(global_phase) < eps) global_phase = 0.;
            if (gate1_control_mask == 0 || global_phase == 0.) {
                return {gate::RX<internal::Prec>(
                            target1, angle1 + angle2, control_qubit_list, control_value_list),
                        global_phase};
            }
        }
    }

    // Special case: RY
    auto get_quad_ry = [&](GateType gate_type) -> std::optional<std::uint64_t> {
        if (gate_type == GateType::I) return 0;
        if (gate_type == GateType::Y) return 2;
        if (gate_type == GateType::SqrtY) return 1;
        if (gate_type == GateType::SqrtYdag) return 3;
        return std::nullopt;
    };
    auto quad_ry_gate = [&](std::uint64_t quad_ry,
                            std::uint64_t target) -> std::optional<Gate<internal::Prec>> {
        quad_ry &= 3;
        if (quad_ry == 0) return gate::I<internal::Prec>();
        if (quad_ry == 2)
            return gate::Y<internal::Prec>(target, control_qubit_list, control_value_list);
        if (quad_ry == 1)
            return gate::SqrtY<internal::Prec>(target, control_qubit_list, control_value_list);
        if (quad_ry == 3)
            return gate::SqrtYdag<internal::Prec>(target, control_qubit_list, control_value_list);
        return std::nullopt;
    };
    auto quad_ry1 = get_quad_ry(gate_type1);
    auto quad_ry2 = get_quad_ry(gate_type2);
    if (quad_ry1 && quad_ry2) {
        std::uint64_t target1 = gate1->target_qubit_list()[0];
        std::uint64_t target2 = gate2->target_qubit_list()[0];
        if (target1 == target2) {
            auto g = quad_ry_gate((quad_ry1.value() + quad_ry2.value()) % 4, target1);
            if (g) return {g.value(), 0.};
        }
    }
    if ((quad_ry1 || gate_type1 == GateType::RY) && (quad_ry2 || gate_type2 == GateType::RY)) {
        std::uint64_t target1 = gate1->target_qubit_list()[0];
        std::uint64_t target2 = gate2->target_qubit_list()[0];
        if (target1 == target2) {
            double angle1 = quad_ry1 ? quad_ry1.value() * Kokkos::numbers::pi / 2
                                     : RYGate<internal::Prec>(gate1)->angle();
            double global_phase1 = gate_type1 == GateType::RY ? 0. : angle1 / 2.;
            double angle2 = quad_ry2 ? quad_ry2.value() * Kokkos::numbers::pi / 2
                                     : RYGate<internal::Prec>(gate2)->angle();
            double global_phase2 = gate_type2 == GateType::RY ? 0. : angle2 / 2.;
            double global_phase = global_phase1 + global_phase2;
            if (std::abs(global_phase) < eps) global_phase = 0.;
            if (gate1_control_mask == 0 || global_phase == 0.) {
                return {gate::RY<internal::Prec>(
                            target1, angle1 + angle2, control_qubit_list, control_value_list),
                        global_phase};
            }
        }
    }

    // Special case: Swap duplication
    if (gate_type1 == gate_type2 && gate_type1 == GateType::Swap) {
        if (gate1->target_qubit_mask() == gate2->target_qubit_mask())
            return {gate::I<internal::Prec>(), 0.};
    }

    // General case
    return merge_gate_dense_matrix<internal::Prec, internal::Space>(gate1, gate2);
}
}  // namespace scaluq
