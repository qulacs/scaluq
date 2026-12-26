#include <array>
#include <scaluq/constant.hpp>
#include <scaluq/gate/gate_factory.hpp>
#include <scaluq/gate/merge_gate.hpp>
#include <scaluq/prec_space.hpp>
#include <scaluq/util/utility.hpp>

namespace scaluq {
namespace {
void check_merge_types(GateType gate_type1, GateType gate_type2) {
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
}

void apply_local_matrix_left(ComplexMatrix& matrix,
                             const ComplexMatrix& local,
                             std::uint64_t target_mask,
                             std::uint64_t control_mask,
                             std::uint64_t control_value_mask) {
    const std::uint64_t dimension = matrix.rows(), local_dim = local.rows();
    const auto free_mask = (dimension - 1) & ~(target_mask | control_mask);
    // Subtracting the mask carries into the next selected bit, enumerating subsets in order.
    std::vector<std::uint64_t> offsets(local_dim);
    std::uint64_t off = 0;
    for (auto& offset : offsets) {
        offset = off;
        off = (off - target_mask) & target_mask;
    }
    // Rows updated in ascending order only overwrite entries referenced by the strict lower
    // triangle, so save only the minimal prefix needed.
    std::uint64_t saved = 0;
    for (std::uint64_t i = 0; i < local_dim; ++i)
        for (auto j = saved; j < i; ++j)
            if (local(i, j) != StdComplex{}) saved = j + 1;
    ComplexMatrix input(saved, dimension);
    std::uint64_t sub = 0;
    do {
        const auto basis = sub | control_value_mask;
        for (std::uint64_t i = 0; i < local_dim; ++i) {
            auto row = matrix.row(basis | offsets[i]);
            if (i < saved) input.row(i) = row;
            const auto diag = local(i, i);
            bool assigned = diag != StdComplex{};
            if (assigned && diag != StdComplex{1.}) row *= diag;
            auto accumulate = [&](const auto& src, StdComplex c) {
                if (assigned) {
                    if (c == StdComplex{1.})
                        row += src;
                    else
                        row += c * src;
                } else {
                    if (c == StdComplex{1.})
                        row = src;
                    else
                        row = c * src;
                }
                assigned = true;
            };
            for (std::uint64_t j = 0; j < i; ++j)
                if (const auto c = local(i, j); c != StdComplex{}) accumulate(input.row(j), c);
            for (std::uint64_t j = i + 1; j < local_dim; ++j)
                if (const auto c = local(i, j); c != StdComplex{})
                    accumulate(matrix.row(basis | offsets[j]), c);
            if (!assigned) row.setZero();
        }
        sub = (sub - free_mask) & free_mask;
    } while (sub);
}
}  // namespace

template <>
Gate<internal::Prec> internal::merge_gates_dense<internal::Prec, internal::Space>(
    std::span<const Gate<internal::Prec>> gates) {
    if (gates.size() == 1) return gates.front();
    std::uint64_t operands_mask = 0;
    std::uint64_t common_control_mask = 0;
    std::uint64_t common_control_value_mask = 0;
    for (std::size_t i = 0; i < gates.size(); ++i) {
        check_merge_types(gates[i].gate_type(), GateType::I);
        const auto ctrl = gates[i]->control_qubit_mask();
        const auto val = gates[i]->control_value_mask() & ctrl;
        operands_mask |= gates[i]->operand_qubit_mask();
        if (i == 0) {
            common_control_mask = ctrl;
            common_control_value_mask = val;
        } else {
            common_control_mask &= ctrl & ~(common_control_value_mask ^ val);
            common_control_value_mask &= common_control_mask;
        }
    }
    const auto operand_mask = operands_mask & ~common_control_mask;
    auto operands = mask_to_vector(operand_mask);
    const auto dim = 1ULL << operands.size();
    ComplexMatrix matrix;
    for (std::size_t i = 0; i < gates.size();) {
        const auto targets = extract_bits_at_mask(gates[i]->target_qubit_mask(), operand_mask);
        const auto controls = extract_bits_at_mask(
            gates[i]->control_qubit_mask() & ~common_control_mask, operand_mask);
        const auto values =
            extract_bits_at_mask(gates[i]->control_value_mask(), operand_mask) & controls;
        auto local = gates[i]->get_matrix();
        for (++i; i < gates.size(); ++i) {
            const auto next_targets =
                extract_bits_at_mask(gates[i]->target_qubit_mask(), operand_mask);
            const auto next_controls = extract_bits_at_mask(
                gates[i]->control_qubit_mask() & ~common_control_mask, operand_mask);
            const auto next_values =
                extract_bits_at_mask(gates[i]->control_value_mask(), operand_mask) & next_controls;
            if (next_targets != targets || next_controls != controls || next_values != values)
                break;
            local = (gates[i]->get_matrix() * local).eval();
        }
        if (matrix.rows() == 0) {
            if (targets == dim - 1 && controls == 0) {
                matrix = std::move(local);
                continue;
            }
            matrix = ComplexMatrix::Zero(dim, dim);
            matrix.diagonal().setOnes();
        }
        apply_local_matrix_left(matrix, local, targets, controls, values);
    }
    return gate::DenseMatrix<internal::Prec, internal::Space>(
        operands,
        matrix,
        mask_to_vector(common_control_mask),
        mask_to_vector(common_control_mask, common_control_value_mask));
}

template <>
std::pair<Gate<internal::Prec>, double>
internal::try_merge_gate_symbolic<internal::Prec, internal::Space>(
    const Gate<internal::Prec>& gate1, const Gate<internal::Prec>& gate2) {
    constexpr double eps = 1e-12;

    GateType gate_type1 = gate1.gate_type();
    GateType gate_type2 = gate2.gate_type();

    check_merge_types(gate_type1, gate_type2);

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
        return {{}, 0.};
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
    return {{}, 0.};
}

template <>
std::pair<Gate<internal::Prec>, double> merge_gate<internal::Prec, internal::Space>(
    const Gate<internal::Prec>& gate1, const Gate<internal::Prec>& gate2) {
    auto result = internal::try_merge_gate_symbolic<internal::Prec, internal::Space>(gate1, gate2);
    if (result.first.gate_type() != GateType::Unknown) return result;
    const std::array<Gate<internal::Prec>, 2> gates{gate1, gate2};
    return {internal::merge_gates_dense<internal::Prec, internal::Space>(gates), 0.};
}
}  // namespace scaluq
