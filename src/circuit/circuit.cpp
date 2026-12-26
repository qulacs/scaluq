#include <limits>
#include <scaluq/circuit/circuit.hpp>
#include <scaluq/gate/gate_factory.hpp>
#include <scaluq/gate/merge_gate.hpp>
#include <scaluq/gate/param_gate_factory.hpp>
#include <scaluq/prec_space.hpp>
#include <scaluq/util/utility.hpp>

namespace scaluq {
namespace {
template <Precision Prec>
void check_gradient_circuit(const Circuit<Prec>& circuit,
                            const std::map<std::string, double>& parameters) {
    constexpr double tolerance = Prec == Precision::F64   ? 1e-12
                                 : Prec == Precision::F32 ? 1e-5
                                 : Prec == Precision::F16 ? 0.005
                                                          : 0.02;
    for (std::uint64_t i = 0; i < circuit.n_gates(); ++i) {
        if (circuit.get_classical_condition_at(i)) {
            throw std::invalid_argument(
                "Expectation gradient does not support classical conditions.");
        }
        const auto& entry = circuit.get_gate_at(i);
        if (entry.index() == 1) {
            const auto& [gate, key] = std::get<1>(entry);
            const auto value = parameters.find(key);
            if (value == parameters.end() || !std::isfinite(value->second) ||
                !std::isfinite(gate->param_coef()) ||
                !std::isfinite(gate->param_coef() * value->second)) {
                throw std::invalid_argument(
                    "Expectation gradient requires finite parameters and coefficients.");
            }
            switch (gate.param_gate_type()) {
                case ParamGateType::ParamRX:
                case ParamGateType::ParamRY:
                case ParamGateType::ParamRZ:
                    break;
                case ParamGateType::ParamPauliRotation: {
                    const auto coef = ParamPauliRotationGate<Prec>(gate)->pauli().coef();
                    if (!std::isfinite(coef.real()) || coef.imag() != 0.) {
                        throw std::invalid_argument(
                            "Expectation gradient requires Hermitian rotation generators.");
                    }
                    break;
                }
                default:
                    throw std::invalid_argument(
                        "Expectation gradient requires deterministic unitary gates.");
            }
            continue;
        }
        const auto& gate = std::get<0>(entry);
        switch (gate.gate_type()) {
            case GateType::Pauli: {
                const double norm = std::norm(PauliGate<Prec>(gate)->pauli().coef());
                if (!std::isfinite(norm) || std::abs(norm - 1.) > tolerance) {
                    throw std::invalid_argument(
                        "Expectation gradient requires unitary Pauli gates.");
                }
                continue;
            }
            case GateType::PauliRotation: {
                const auto rotation = PauliRotationGate<Prec>(gate);
                const auto coef = rotation->pauli().coef();
                if (!std::isfinite(coef.real()) || coef.imag() != 0. ||
                    !std::isfinite(rotation->angle())) {
                    throw std::invalid_argument(
                        "Expectation gradient requires unitary Pauli rotations.");
                }
                continue;
            }
            case GateType::P0:
            case GateType::P1:
            case GateType::Measurement:
            case GateType::Probabilistic:
            case GateType::SparseMatrix:
                throw std::invalid_argument(
                    "Expectation gradient requires deterministic gates with unitary inverses.");
            case GateType::DenseMatrix:
            case GateType::Unknown:
            case GateType::GlobalPhase:
            case GateType::RX:
            case GateType::RY:
            case GateType::RZ:
            case GateType::U1:
            case GateType::U2:
            case GateType::U3:
                break;
            default:
                continue;
        }
        const auto matrix = gate->get_matrix();
        if (matrix.rows() != matrix.cols()) {
            throw std::invalid_argument("Expectation gradient requires square unitary matrices.");
        }
        const auto gram = (matrix.adjoint() * matrix).eval();
        for (decltype(gram.rows()) row = 0; row < gram.rows(); ++row) {
            for (decltype(gram.cols()) col = 0; col < gram.cols(); ++col) {
                const double error = std::abs(gram(row, col) - StdComplex(row == col ? 1. : 0.));
                if (!std::isfinite(error) || error > tolerance) {
                    throw std::invalid_argument("Expectation gradient requires unitary matrices.");
                }
            }
        }
    }
}
}  // namespace

template <Precision Prec>
std::set<std::string> Circuit<Prec>::key_set() const {
    std::set<std::string> key_set;
    for (auto&& gate : _gate_list) {
        if (gate.index() == 1) key_set.insert(std::get<1>(gate).second);
    }
    return key_set;
}

template <Precision Prec>
std::uint64_t Circuit<Prec>::calculate_depth() const {
    const std::uint64_t n_qubits = required_n_qubits();
    if (n_qubits == 0) return 0;
    std::vector<std::uint64_t> filled_step(n_qubits, 0ULL);
    for (const auto& gate : _gate_list) {
        std::vector<std::uint64_t> control_qubits =
            gate.index() == 0 ? std::get<0>(gate)->control_qubit_list()
                              : std::get<1>(gate).first->control_qubit_list();
        std::vector<std::uint64_t> target_qubits =
            gate.index() == 0 ? std::get<0>(gate)->target_qubit_list()
                              : std::get<1>(gate).first->target_qubit_list();
        std::uint64_t max_step_amount_target_qubits = 0;
        for (std::uint64_t control : control_qubits) {
            if (max_step_amount_target_qubits < filled_step[control]) {
                max_step_amount_target_qubits = filled_step[control];
            }
        }
        for (std::uint64_t target : target_qubits) {
            if (max_step_amount_target_qubits < filled_step[target]) {
                max_step_amount_target_qubits = filled_step[target];
            }
        }
        for (std::uint64_t control : control_qubits) {
            filled_step[control] = max_step_amount_target_qubits + 1;
        }
        for (std::uint64_t target : target_qubits) {
            filled_step[target] = max_step_amount_target_qubits + 1;
        }
    }
    return *std::ranges::max_element(filled_step);
}

template <Precision Prec>
void Circuit<Prec>::add_circuit(const Circuit<Prec>& circuit) {
    _gate_list.reserve(_gate_list.size() + circuit._gate_list.size());
    _classical_conditions.reserve(_classical_conditions.size() +
                                  circuit._classical_conditions.size());
    for (const auto& gate : circuit._gate_list) {
        _gate_list.push_back(gate);
    }
    for (const auto& condition : circuit._classical_conditions) {
        _classical_conditions.push_back(condition);
    }
}
template <Precision Prec>
// The circuit is consumed by moving its elements individually.
// NOLINTNEXTLINE(cppcoreguidelines-rvalue-reference-param-not-moved)
void Circuit<Prec>::add_circuit(Circuit<Prec>&& circuit) {
    _gate_list.reserve(_gate_list.size() + circuit._gate_list.size());
    _classical_conditions.reserve(_classical_conditions.size() +
                                  circuit._classical_conditions.size());
    for (auto&& gate : circuit._gate_list) {
        _gate_list.push_back(std::move(gate));
    }
    for (auto&& condition : circuit._classical_conditions) {
        _classical_conditions.push_back(std::move(condition));
    }
}

template <Precision Prec>
template <ExecutionSpace Space>
void Circuit<Prec>::update_quantum_state(StateVector<Prec, Space>& state,
                                         const std::map<std::string, double>& parameters,
                                         std::optional<std::uint64_t> seed) const {
    if (has_classical_instructions()) {
        throw std::runtime_error(
            "Circuit::update_quantum_state(StateVector&, ...): a classical register is required "
            "when the circuit contains measurement or classically controlled instructions.");
    }
    ClassicalRegister classical_register(0);
    update_quantum_state(state, classical_register, parameters, seed);
}

template <Precision Prec>
template <ExecutionSpace Space>
void Circuit<Prec>::update_quantum_state(StateVector<Prec, Space>& state,
                                         ClassicalRegister& classical_register,
                                         const std::map<std::string, double>& parameters,
                                         std::optional<std::uint64_t> seed) const {
    check_state_vector_n_qubits(state.n_qubits());
    for (auto&& gate : _gate_list) {
        if (gate.index() == 0) continue;
        const auto& key = std::get<1>(gate).second;
        if (!parameters.contains(key)) {
            using namespace std::string_literals;
            throw std::runtime_error(
                "Circuit::update_quantum_state(StateVector&, const std::map<std::string, double>&) const: parameter named "s +
                std::string(key) + "is not given.");
        }
    }
    std::mt19937_64 random_engine(internal::resolve_seed(seed));
    internal::ExecutionContext<Prec, Space> context{state, classical_register, random_engine};
    for (std::uint64_t idx = 0; idx < _gate_list.size(); ++idx) {
        const auto& classical_condition = _classical_conditions[idx];
        if (classical_condition && !(*classical_condition)(classical_register)) {
            continue;
        }
        auto&& gate = _gate_list[idx];
        if (gate.index() == 0) {
            const auto& fixed_gate = std::get<0>(gate);
            fixed_gate->update_quantum_state(context);
        } else {
            const auto& [param_gate, key] = std::get<1>(gate);
            param_gate->update_quantum_state(context, parameters.at(key));
        }
    }
}

template <Precision Prec>
template <ExecutionSpace Space>
void Circuit<Prec>::update_quantum_state(DensityMatrix<Prec, Space>& state,
                                         const std::map<std::string, double>& parameters,
                                         std::optional<std::uint64_t> seed) const {
    if (has_classical_instructions()) {
        throw std::runtime_error(
            "Circuit::update_quantum_state(DensityMatrix&, ...): a classical register is required "
            "when the circuit contains measurement or classically controlled instructions.");
    }
    ClassicalRegister classical_register(0);
    update_quantum_state(state, classical_register, parameters, seed);
}

template <Precision Prec>
template <ExecutionSpace Space>
void Circuit<Prec>::update_quantum_state(DensityMatrix<Prec, Space>& state,
                                         ClassicalRegister& classical_register,
                                         const std::map<std::string, double>& parameters,
                                         std::optional<std::uint64_t> seed) const {
    check_state_vector_n_qubits(state.n_qubits());
    for (auto&& gate : _gate_list) {
        if (gate.index() == 0) continue;
        const auto& key = std::get<1>(gate).second;
        if (!parameters.contains(key)) {
            using namespace std::string_literals;
            throw std::runtime_error(
                "Circuit::update_quantum_state(DensityMatrix&, const std::map<std::string, double>&) const: parameter named "s +
                std::string(key) + "is not given.");
        }
    }
    std::mt19937_64 random_engine(internal::resolve_seed(seed));
    internal::ExecutionContextDensityMatrix<Prec, Space> context{
        state, classical_register, random_engine};
    for (std::uint64_t idx = 0; idx < _gate_list.size(); ++idx) {
        const auto& classical_condition = _classical_conditions[idx];
        if (classical_condition && !(*classical_condition)(classical_register)) {
            continue;
        }
        auto&& gate = _gate_list[idx];
        if (gate.index() == 0) {
            std::get<0>(gate)->update_quantum_state(context);
        } else {
            const auto& [param_gate, key] = std::get<1>(gate);
            param_gate->update_quantum_state(context, parameters.at(key));
        }
    }
}

template <Precision Prec>
template <ExecutionSpace Space>
void Circuit<Prec>::update_quantum_state(
    StateVectorBatched<Prec, Space>& states,
    const std::map<std::string, std::vector<double>>& parameters,
    std::optional<std::uint64_t> seed) const {
    if (has_classical_instructions()) {
        throw std::runtime_error(
            "Circuit::update_quantum_state(StateVectorBatched&, ...): a classical register is "
            "required when the circuit contains measurement or classically controlled "
            "instructions.");
    }
    ClassicalRegisterBatched classical_register(0, states.batch_size());
    update_quantum_state(states, classical_register, parameters, seed);
}

template <Precision Prec>
template <ExecutionSpace Space>
void Circuit<Prec>::update_quantum_state(
    StateVectorBatched<Prec, Space>& states,
    ClassicalRegisterBatched& classical_register,
    const std::map<std::string, std::vector<double>>& parameters,
    std::optional<std::uint64_t> seed) const {
    check_state_vector_n_qubits(states.n_qubits());
    if (classical_register.batch_size() != states.batch_size()) {
        throw std::runtime_error(
            "Circuit::update_quantum_state(StateVectorBatched&, ClassicalRegisterBatched&, ...): "
            "batch size mismatch.");
    }
    for (auto&& gate : _gate_list) {
        if (gate.index() == 0) continue;
        const auto& key = std::get<1>(gate).second;
        if (!parameters.contains(key)) {
            using namespace std::string_literals;
            throw std::runtime_error(
                "Circuit::update_quantum_state(StateVector&, const std::map<std::string_view, double>&) const: parameter named "s +
                std::string(key) + "is not given.");
        }
        if (parameters.at(key).size() != states.batch_size()) {
            throw std::runtime_error(
                "Circuit::update_quantum_state(StateVectorBatched&, const std::map<std::string, "
                "std::vector<double>>&): parameter size mismatch.");
        }
    }
    std::mt19937_64 random_engine(internal::resolve_seed(seed));
    internal::ExecutionContextBatched<Prec, Space> context{
        states, classical_register, random_engine};
    for (std::uint64_t idx = 0; idx < _gate_list.size(); ++idx) {
        auto&& gate = _gate_list[idx];
        if (_classical_conditions[idx].has_value()) {
            for (std::uint64_t batch_index = 0; batch_index < states.batch_size(); ++batch_index) {
                auto& reg = classical_register[batch_index];
                if (!_classical_conditions[idx].value()(reg)) continue;
                auto state = states.view_state_vector_at(batch_index);
                internal::ExecutionContext<Prec, Space> state_context{state, reg, random_engine};
                if (gate.index() == 0) {
                    std::get<0>(gate)->update_quantum_state(state_context);
                } else {
                    const auto& [param_gate, key] = std::get<1>(gate);
                    param_gate->update_quantum_state(state_context,
                                                     parameters.at(key)[batch_index]);
                }
            }
            continue;
        }
        if (gate.index() == 0) {
            const auto& fixed_gate = std::get<0>(gate);
            fixed_gate->update_quantum_state(context);
        } else {
            const auto& [param_gate, key] = std::get<1>(gate);
            param_gate->update_quantum_state(context, parameters.at(key));
        }
    }
}

template void Circuit<internal::Prec>::update_quantum_state<ExecutionSpace::Host>(
    StateVector<internal::Prec, ExecutionSpace::Host>& state,
    const std::map<std::string, double>& parameters,
    std::optional<std::uint64_t> seed) const;
template void Circuit<internal::Prec>::update_quantum_state<ExecutionSpace::Host>(
    StateVector<internal::Prec, ExecutionSpace::Host>& state,
    ClassicalRegister& classical_register,
    const std::map<std::string, double>& parameters,
    std::optional<std::uint64_t> seed) const;
template void Circuit<internal::Prec>::update_quantum_state<ExecutionSpace::Host>(
    StateVectorBatched<internal::Prec, ExecutionSpace::Host>& states,
    const std::map<std::string, std::vector<double>>& parameters,
    std::optional<std::uint64_t> seed) const;
template void Circuit<internal::Prec>::update_quantum_state<ExecutionSpace::Host>(
    StateVectorBatched<internal::Prec, ExecutionSpace::Host>& states,
    ClassicalRegisterBatched& classical_register,
    const std::map<std::string, std::vector<double>>& parameters,
    std::optional<std::uint64_t> seed) const;

template void Circuit<internal::Prec>::update_quantum_state<ExecutionSpace::HostSerial>(
    StateVector<internal::Prec, ExecutionSpace::HostSerial>& state,
    const std::map<std::string, double>& parameters,
    std::optional<std::uint64_t> seed) const;
template void Circuit<internal::Prec>::update_quantum_state<ExecutionSpace::HostSerial>(
    StateVector<internal::Prec, ExecutionSpace::HostSerial>& state,
    ClassicalRegister& classical_register,
    const std::map<std::string, double>& parameters,
    std::optional<std::uint64_t> seed) const;
template void Circuit<internal::Prec>::update_quantum_state<ExecutionSpace::HostSerial>(
    StateVectorBatched<internal::Prec, ExecutionSpace::HostSerial>& states,
    const std::map<std::string, std::vector<double>>& parameters,
    std::optional<std::uint64_t> seed) const;
template void Circuit<internal::Prec>::update_quantum_state<ExecutionSpace::HostSerial>(
    StateVectorBatched<internal::Prec, ExecutionSpace::HostSerial>& states,
    ClassicalRegisterBatched& classical_register,
    const std::map<std::string, std::vector<double>>& parameters,
    std::optional<std::uint64_t> seed) const;

#ifdef SCALUQ_USE_DEVICE
template void Circuit<internal::Prec>::update_quantum_state<ExecutionSpace::Default>(
    StateVector<internal::Prec, ExecutionSpace::Default>& state,
    const std::map<std::string, double>& parameters,
    std::optional<std::uint64_t> seed) const;
template void Circuit<internal::Prec>::update_quantum_state<ExecutionSpace::Default>(
    StateVector<internal::Prec, ExecutionSpace::Default>& state,
    ClassicalRegister& classical_register,
    const std::map<std::string, double>& parameters,
    std::optional<std::uint64_t> seed) const;
template void Circuit<internal::Prec>::update_quantum_state<ExecutionSpace::Default>(
    StateVectorBatched<internal::Prec, ExecutionSpace::Default>& states,
    const std::map<std::string, std::vector<double>>& parameters,
    std::optional<std::uint64_t> seed) const;
template void Circuit<internal::Prec>::update_quantum_state<ExecutionSpace::Default>(
    StateVectorBatched<internal::Prec, ExecutionSpace::Default>& states,
    ClassicalRegisterBatched& classical_register,
    const std::map<std::string, std::vector<double>>& parameters,
    std::optional<std::uint64_t> seed) const;
#endif  // SCALUQ_USE_DEVICE

template void Circuit<internal::Prec>::update_quantum_state<ExecutionSpace::Host>(
    DensityMatrix<internal::Prec, ExecutionSpace::Host>& state,
    const std::map<std::string, double>& parameters,
    std::optional<std::uint64_t> seed) const;
template void Circuit<internal::Prec>::update_quantum_state<ExecutionSpace::Host>(
    DensityMatrix<internal::Prec, ExecutionSpace::Host>& state,
    ClassicalRegister& classical_register,
    const std::map<std::string, double>& parameters,
    std::optional<std::uint64_t> seed) const;

template void Circuit<internal::Prec>::update_quantum_state<ExecutionSpace::HostSerial>(
    DensityMatrix<internal::Prec, ExecutionSpace::HostSerial>& state,
    const std::map<std::string, double>& parameters,
    std::optional<std::uint64_t> seed) const;
template void Circuit<internal::Prec>::update_quantum_state<ExecutionSpace::HostSerial>(
    DensityMatrix<internal::Prec, ExecutionSpace::HostSerial>& state,
    ClassicalRegister& classical_register,
    const std::map<std::string, double>& parameters,
    std::optional<std::uint64_t> seed) const;

#ifdef SCALUQ_USE_DEVICE
template void Circuit<internal::Prec>::update_quantum_state<ExecutionSpace::Default>(
    DensityMatrix<internal::Prec, ExecutionSpace::Default>& state,
    const std::map<std::string, double>& parameters,
    std::optional<std::uint64_t> seed) const;
template void Circuit<internal::Prec>::update_quantum_state<ExecutionSpace::Default>(
    DensityMatrix<internal::Prec, ExecutionSpace::Default>& state,
    ClassicalRegister& classical_register,
    const std::map<std::string, double>& parameters,
    std::optional<std::uint64_t> seed) const;
#endif  // SCALUQ_USE_DEVICE

template <Precision Prec>
Circuit<Prec> Circuit<Prec>::copy() const {
    Circuit<Prec> ccircuit;
    ccircuit._gate_list.reserve(_gate_list.size());
    for (auto&& gate : _gate_list) {
        if (gate.index() == 0)
            ccircuit._gate_list.push_back(std::get<0>(gate));
        else {
            const auto& [param_gate, key] = std::get<1>(gate);
            ccircuit._gate_list.push_back(std::make_pair(param_gate, key));
        }
    }
    ccircuit._classical_conditions = _classical_conditions;
    return ccircuit;
}

template <Precision Prec>
Circuit<Prec> Circuit<Prec>::get_inverse() const {
    Circuit<Prec> icircuit;
    icircuit._gate_list.reserve(_gate_list.size());
    icircuit._classical_conditions.reserve(_classical_conditions.size());
    for (std::uint64_t idx = 0; idx < _gate_list.size(); ++idx) {
        auto&& gate = _gate_list[_gate_list.size() - 1 - idx];
        if (gate.index() == 0)
            icircuit._gate_list.push_back(std::get<0>(gate)->get_inverse());
        else {
            const auto& [param_gate, key] = std::get<1>(gate);
            icircuit._gate_list.push_back(std::make_pair(param_gate->get_inverse(), key));
        }
        icircuit._classical_conditions.push_back(
            _classical_conditions[_classical_conditions.size() - 1 - idx]);
    }
    return icircuit;
}

template <Precision Prec>
template <ExecutionSpace Space>
void Circuit<Prec>::optimize(std::uint64_t max_block_size) {
    std::vector<GateWithKey> new_gate_list;  // result
    std::vector<std::optional<ClassicalCondition>> new_classical_conditions;
    double global_phase = 0.;
    struct WaitingEntry {
        std::vector<Gate<Prec>> gates;
        std::uint64_t operand_mask;
        std::uint64_t control_mask;
        std::uint64_t control_value_mask;
    };
    std::vector<WaitingEntry> gate_pool;  // waitlist for merge or push
    constexpr std::uint64_t NO_GATES = std::numeric_limits<std::uint64_t>::max();
    const std::uint64_t n_qubits = required_n_qubits();
    std::vector<std::uint64_t> waiting_gate_idx_at_qubit(
        n_qubits,
        NO_GATES);  // which gate is waiting in the qubit (by index of gate_pool)
    auto get_operand_mask = [&](const GateWithKey& gate_with_key) {
        if (gate_with_key.index() == 0)
            return std::get<0>(gate_with_key)->operand_qubit_mask();
        else
            return std::get<1>(gate_with_key).first->operand_qubit_mask();
    };
    auto mark = [&](std::uint64_t mask, std::uint64_t idx) {
        for (auto m = mask; m; m &= m - 1) waiting_gate_idx_at_qubit[std::countr_zero(m)] = idx;
    };
    auto push = [&](const GateWithKey& gate_with_key,
                    std::optional<ClassicalCondition> condition = std::nullopt) {
        new_gate_list.push_back(gate_with_key);
        new_classical_conditions.push_back(std::move(condition));
    };
    auto flush = [&](std::uint64_t idx) {
        auto& entry = gate_pool[idx];
        mark(entry.operand_mask, NO_GATES);
        push(internal::merge_gates_dense<Prec, Space>(entry.gates));
        entry.gates.clear();
    };
    auto wait_entry = [&](WaitingEntry entry) {
        mark(entry.operand_mask, gate_pool.size());
        gate_pool.push_back(std::move(entry));
    };
    auto wait = [&](Gate<Prec> gate) {
        const auto ctrl = gate->control_qubit_mask();
        const auto mask = gate->operand_qubit_mask();
        const auto val = gate->control_value_mask() & ctrl;
        wait_entry({{std::move(gate)}, mask, ctrl, val});
    };
    auto get_waiting_gate_indices = [&](const GateWithKey& gate_with_key) {
        std::vector<std::uint64_t> waiting_gate_indices;
        for (auto m = get_operand_mask(gate_with_key); m; m &= m - 1) {
            const auto idx = waiting_gate_idx_at_qubit[std::countr_zero(m)];
            if (idx != NO_GATES) waiting_gate_indices.push_back(idx);
        }
        std::ranges::sort(waiting_gate_indices);
        waiting_gate_indices.erase(std::ranges::unique(waiting_gate_indices).begin(),
                                   waiting_gate_indices.end());
        return waiting_gate_indices;
    };
    auto push_waiting_gates = [&](const GateWithKey& gate_with_key) {
        for (std::uint64_t idx : get_waiting_gate_indices(gate_with_key)) flush(idx);
    };

    for (std::uint64_t idx = 0; idx < _gate_list.size(); ++idx) {
        const GateWithKey& gate_with_key = _gate_list[idx];
        const auto& classical_condition = _classical_conditions[idx];
        if (classical_condition.has_value() || gate_with_key.index() == 1 ||
            std::get<0>(gate_with_key).gate_type() == GateType::Probabilistic ||
            std::get<0>(gate_with_key).gate_type() == GateType::Measurement) {
            // ParamGate, Probabilistic, Gate with classical branches, and Measurement cannot be
            // merged with others
            push_waiting_gates(gate_with_key);
            push(gate_with_key, classical_condition);
            continue;
        }
        const Gate<Prec>& gate = std::get<0>(gate_with_key);
        if (gate.gate_type() == GateType::I) continue;  // IGate is ignored
        if (gate.gate_type() == GateType::GlobalPhase && gate->control_qubit_mask() == 0ULL) {
            // non-controlled GlobalPhase is ignored
            global_phase += GlobalPhaseGate<Prec>(gate)->phase();
            continue;
        }
        std::vector<std::uint64_t> waiting_gate_indices = get_waiting_gate_indices(gate_with_key);
        if (waiting_gate_indices.empty()) {
            // just wait
            wait(gate);
            continue;
        }
        auto merged_operands = gate->operand_qubit_mask();
        for (std::uint64_t w : waiting_gate_indices) merged_operands |= gate_pool[w].operand_mask;
        std::uint64_t new_gate_size = std::popcount(merged_operands);
        auto is_pauli = [&](const Gate<Prec>& gate) {
            return gate.gate_type() == GateType::X || gate.gate_type() == GateType::Y ||
                   gate.gate_type() == GateType::Z || gate.gate_type() == GateType::Pauli;
        };
        auto is_pure_pauli = [&](const Gate<Prec>& gate) {
            return gate->control_qubit_mask() == 0ULL && is_pauli(gate);
        };
        bool all_pauli = is_pure_pauli(gate) &&
                         std::ranges::all_of(waiting_gate_indices, [&](std::uint64_t idx) {
                             return gate_pool[idx].gates.size() == 1 &&
                                    is_pure_pauli(gate_pool[idx].gates.front());
                         });
        if (waiting_gate_indices.size() == 1) {
            const auto& previous = gate_pool[waiting_gate_indices[0]];
            // common control qubits are not counted as size
            std::uint64_t control_qubit_mask1 = gate->control_qubit_mask();
            std::uint64_t control_value_mask1 = gate->control_value_mask();
            std::uint64_t control_qubit_mask2 = previous.control_mask;
            std::uint64_t control_value_mask2 = previous.control_value_mask;
            new_gate_size -= std::popcount(control_qubit_mask1 & control_qubit_mask2 &
                                           ~(control_value_mask1 ^ control_value_mask2));

            // check whether both gates are pauli with same control qubits
            if (control_qubit_mask1 == control_qubit_mask2 &&
                control_value_mask1 == control_value_mask2 && is_pauli(gate) &&
                previous.gates.size() == 1 && is_pauli(previous.gates.front())) {
                all_pauli = true;
            }
        }
        if (all_pauli || new_gate_size <= max_block_size) {
            // merge with waiting gates
            Gate<Prec> incoming = gate;
            std::vector<std::uint64_t> unabsorbed;
            for (std::uint64_t w : waiting_gate_indices) {
                const auto& previous = gate_pool[w];
                mark(previous.operand_mask, NO_GATES);
                if (previous.gates.size() == 1) {
                    auto [merged, phase] = internal::try_merge_gate_symbolic<Prec, Space>(
                        previous.gates.front(), incoming);
                    if (merged.gate_type() != GateType::Unknown) {
                        incoming = std::move(merged);
                        global_phase += phase;
                        continue;
                    }
                }
                unabsorbed.push_back(w);
            }
            if (unabsorbed.empty()) {
                if (incoming.gate_type() != GateType::I) wait(std::move(incoming));
            } else {
                auto entry = std::move(gate_pool[unabsorbed.front()]);
                auto append_entry = [&](WaitingEntry&& other) {
                    entry.operand_mask |= other.operand_mask;
                    entry.control_mask &=
                        other.control_mask & ~(entry.control_value_mask ^ other.control_value_mask);
                    entry.control_value_mask &= entry.control_mask;
                    entry.gates.insert(entry.gates.end(),
                                       std::make_move_iterator(other.gates.begin()),
                                       std::make_move_iterator(other.gates.end()));
                };
                for (std::size_t i = 1; i < unabsorbed.size(); ++i)
                    append_entry(std::move(gate_pool[unabsorbed[i]]));
                if (incoming.gate_type() != GateType::I) {
                    const auto ctrl = incoming->control_qubit_mask();
                    const auto mask = incoming->operand_qubit_mask();
                    const auto val = incoming->control_value_mask() & ctrl;
                    append_entry({{std::move(incoming)}, mask, ctrl, val});
                }
                wait_entry(std::move(entry));
            }
        } else {
            // not merge
            // push waiting gates
            for (std::uint64_t idx : waiting_gate_indices) flush(idx);

            // wait
            wait(gate);
        }
    }
    std::vector<std::uint64_t> finally_waiting_gate_indices;
    for (std::uint64_t idx : waiting_gate_idx_at_qubit) {
        if (idx != NO_GATES) finally_waiting_gate_indices.push_back(idx);
    }
    std::ranges::sort(finally_waiting_gate_indices);
    finally_waiting_gate_indices.erase(std::ranges::unique(finally_waiting_gate_indices).begin(),
                                       finally_waiting_gate_indices.end());
    for (std::uint64_t idx : finally_waiting_gate_indices) {
        new_gate_list.push_back(internal::merge_gates_dense<Prec, Space>(gate_pool[idx].gates));
        new_classical_conditions.push_back(std::nullopt);
    }
    if (std::abs(global_phase) > 1e-12) push(gate::GlobalPhase<Prec>(global_phase));
    _gate_list.swap(new_gate_list);
    _classical_conditions.swap(new_classical_conditions);
}
template void Circuit<internal::Prec>::optimize<ExecutionSpace::Host>(std::uint64_t max_block_size);
template void Circuit<internal::Prec>::optimize<ExecutionSpace::HostSerial>(
    std::uint64_t max_block_size);
#ifdef SCALUQ_USE_DEVICE
template void Circuit<internal::Prec>::optimize<ExecutionSpace::Default>(
    std::uint64_t max_block_size);
#endif  // SCALUQ_USE_DEVICE

// サンプリング回数について，下図のような木をBFSする
//    1000　　　　 {X:p=0.1, I:p=0.9}
//   X/ ＼I
//  100   900     {Z:p=0.2, I:p=0.8}
// Z/＼I  Z/＼I
// 20 80  180 720
template <Precision Prec>
template <ExecutionSpace Space>
std::vector<std::pair<StateVector<Prec, Space>, std::int64_t>> Circuit<Prec>::simulate_noise(
    const StateVector<Prec, Space>& initial_state,
    std::uint64_t sampling_count,
    const std::map<std::string, double>& parameters,
    std::optional<std::uint64_t> seed) const {
    if (has_classical_instructions()) {
        throw std::runtime_error(
            "Circuit::simulate_noise: Measurement and classically controlled instructions are "
            "not supported.");
    }
    check_state_vector_n_qubits(initial_state.n_qubits());
    std::mt19937 mt(internal::resolve_seed(seed));
    StateVectorBatched<Prec, Space> states(1, initial_state.n_qubits()), new_states;
    states.set_state_vector_at(0, initial_state);
    std::vector<std::uint64_t> scounts{sampling_count}, new_scounts;

    for (auto& g : _gate_list) {
        std::vector<double> probs;
        std::vector<GateWithKey> gates;
        if (g.index() == 0) {
            const auto& gate = std::get<0>(g);
            if (gate.gate_type() == GateType::Probabilistic) {
                probs = ProbabilisticGate<Prec>(gate)->distribution();
                const auto& gate_list = ProbabilisticGate<Prec>(gate)->gate_list();
                for (const auto& tmp : gate_list) {
                    gates.push_back(tmp);
                }
            } else {
                probs = std::vector<double>{1.0};
                gates.push_back(gate);
            }
        } else {
            const auto& [gate, key] = std::get<1>(g);
            if (gate.param_gate_type() == ParamGateType::ParamProbabilistic) {
                probs = ParamProbabilisticGate<Prec>(gate)->distribution();
                auto prob_gate_list = ParamProbabilisticGate<Prec>(gate)->gate_list();
                for (const auto& tmp : prob_gate_list) {
                    if (tmp.index() == 0) {
                        gates.push_back(std::get<0>(tmp));
                    } else {
                        gates.push_back(
                            std::pair<scaluq::ParamGate<Prec>, std::string>{std::get<1>(tmp), key});
                    }
                }
            } else {
                probs = std::vector<double>{1.0};
                gates.push_back(g);
            }
        }

        std::discrete_distribution<std::uint64_t> dist(probs.begin(), probs.end());

        std::vector<std::vector<std::uint64_t>> gate_used_count(
            states.batch_size(), std::vector<std::uint64_t>(probs.size(), 0));
        std::uint64_t new_size = 0;
        for (std::uint64_t i = 0; i < states.batch_size(); ++i) {
            for (std::uint64_t _ = 0; _ < scounts[i]; ++_) {
                std::uint64_t j = dist(mt);
                if (j >= probs.size()) {
                    throw std::runtime_error(
                        "Circuit::simulate_noise: discrete_distribution returned out of "
                        "range index.");
                }
                if (gate_used_count[i][j] == 0) {
                    ++new_size;
                }
                ++gate_used_count[i][j];
            }
        }

        new_states = StateVectorBatched<Prec, Space>::uninitialized_state(new_size,
                                                                          initial_state.n_qubits());
        new_scounts.assign(new_size, 0);

        std::int64_t insert_idx = 0;
        for (std::uint64_t i = 0; i < probs.size(); ++i) {
            StateVectorBatched<Prec, Space> tmp_states(states.copy());
            if (gates[i].index() == 0) {
                std::get<0>(gates[i])->update_quantum_state(tmp_states);
            } else {
                const auto& [param_gate, key] = std::get<1>(gates[i]);
                param_gate->update_quantum_state(
                    tmp_states, std::vector<double>(tmp_states.batch_size(), parameters.at(key)));
            }
            for (std::uint64_t j = 0; j < tmp_states.batch_size(); ++j) {
                if (gate_used_count[j][i] == 0) continue;
                new_states.set_state_vector_at(insert_idx, tmp_states.view_state_vector_at(j));
                new_scounts[insert_idx] = gate_used_count[j][i];
                ++insert_idx;
            }
        }
        states = new_states;
        scounts.swap(new_scounts);
    }
    std::vector<std::pair<StateVector<Prec, Space>, std::int64_t>> result;
    result.reserve(states.batch_size());
    for (std::uint64_t i = 0; i < states.batch_size(); ++i) {
        result.emplace_back(states.get_state_vector_at(i), scounts[i]);
    }
    return result;
}
template std::vector<std::pair<StateVector<internal::Prec, ExecutionSpace::Host>, std::int64_t>>
Circuit<internal::Prec>::simulate_noise<ExecutionSpace::Host>(
    const StateVector<internal::Prec, ExecutionSpace::Host>& initial_state,
    std::uint64_t sampling_count,
    const std::map<std::string, double>& parameters,
    std::optional<std::uint64_t> seed) const;

template std::vector<
    std::pair<StateVector<internal::Prec, ExecutionSpace::HostSerial>, std::int64_t>>
Circuit<internal::Prec>::simulate_noise<ExecutionSpace::HostSerial>(
    const StateVector<internal::Prec, ExecutionSpace::HostSerial>& initial_state,
    std::uint64_t sampling_count,
    const std::map<std::string, double>& parameters,
    std::optional<std::uint64_t> seed) const;
#ifdef SCALUQ_USE_DEVICE
template std::vector<std::pair<StateVector<internal::Prec, ExecutionSpace::Default>, std::int64_t>>
Circuit<internal::Prec>::simulate_noise<ExecutionSpace::Default>(
    const StateVector<internal::Prec, ExecutionSpace::Default>& initial_state,
    std::uint64_t sampling_count,
    const std::map<std::string, double>& parameters,
    std::optional<std::uint64_t> seed) const;
#endif  // SCALUQ_USE_DEVICE

template <Precision Prec>
std::uint64_t Circuit<Prec>::required_n_qubits() const {
    std::uint64_t operand_mask = 0;
    for (const auto& gate : _gate_list) {
        operand_mask |= gate.index() == 0 ? std::get<0>(gate)->operand_qubit_mask()
                                          : std::get<1>(gate).first->operand_qubit_mask();
    }
    return std::bit_width(operand_mask);
}

template <Precision Prec>
void Circuit<Prec>::check_state_vector_n_qubits(std::uint64_t n_qubits) const {
    if (required_n_qubits() > n_qubits) {
        throw std::runtime_error(
            "Circuit::update_quantum_state: state does not have enough qubits for this circuit.");
    }
}

template <Precision Prec>
bool Circuit<Prec>::has_classical_instructions() const {
    if (std::ranges::any_of(_classical_conditions,
                            [](const auto& condition) { return condition.has_value(); })) {
        return true;
    }
    return std::ranges::any_of(_gate_list, [](const GateWithKey& gate) {
        return gate.index() == 0 && std::get<0>(gate).gate_type() == GateType::Measurement;
    });
}

template <Precision Prec>
template <ExecutionSpace Space>
// Low-level implementation for expectation gradient that assumes the forward state and
// observable-applied bistate are already prepared, and accumulates gradient by
// traversing the circuit in reverse with backpropagation.
std::unordered_map<std::string, double> Circuit<Prec>::compute_expectation_gradient_backprop(
    StateVector<Prec, Space>& state,
    StateVector<Prec, Space>& bistate,
    const std::map<std::string, double>& parameters) {
    check_gradient_circuit(*this, parameters);
    if (state.n_qubits() != bistate.n_qubits()) {
        throw std::invalid_argument("Expectation gradient: state dimensions must match.");
    }
    check_state_vector_n_qubits(state.n_qubits());
    const std::uint64_t n_gates = this->n_gates();

    std::unordered_map<std::string, double> gradient;
    const auto& key_set = this->key_set();
    gradient.reserve(key_set.size());
    for (const auto& key : key_set) {
        gradient.emplace(key, 0.0);
    }

    StateVector<Prec, Space> Astate(state.n_qubits());

    for (std::int64_t i = static_cast<std::int64_t>(n_gates) - 1; i >= 0; i--) {
        const auto& cur_gate = this->get_gate_at(static_cast<std::uint64_t>(i));

        if (cur_gate.index() == 1) {
            const auto& [pgate, key] = std::get<1>(cur_gate);

            std::uint64_t x_mask = 0, z_mask = 0;
            double pauli_coef = 1.;
            switch (pgate.param_gate_type()) {
                case ParamGateType::ParamRX:
                    x_mask = pgate->target_qubit_mask();
                    break;
                case ParamGateType::ParamRY:
                    x_mask = z_mask = pgate->target_qubit_mask();
                    break;
                case ParamGateType::ParamRZ:
                    z_mask = pgate->target_qubit_mask();
                    break;
                case ParamGateType::ParamPauliRotation: {
                    internal::ParamGatePtr<internal::ParamPauliRotationGateImpl<Prec>> ppr(pgate);
                    const auto pauli = ppr->pauli();
                    const auto coef = pauli.coef();
                    if (!std::isfinite(coef.real()) || coef.imag() != 0.) {
                        throw std::invalid_argument(
                            "Expectation gradient requires a finite real Pauli coefficient.");
                    }
                    std::tie(x_mask, z_mask) = pauli.get_XZ_mask_representation();
                    pauli_coef = coef.real();
                    break;
                }
                default:
                    throw std::invalid_argument(
                        "Expectation gradient does not support this parameterized gate.");
            }
            const double scale = pgate->param_coef() * pauli_coef;
            if (!std::isfinite(scale)) {
                throw std::invalid_argument(
                    "Expectation gradient requires finite gate coefficients.");
            }
            if (scale != 0.) {
                Astate = state.copy();
                internal::apply_pauli(
                    0ULL, 0ULL, x_mask, z_mask, internal::Complex<Prec>(1.), Astate);
                const auto control_mask = pgate->control_qubit_mask();
                const auto control_values = pgate->control_value_mask();
                if (control_mask) {
                    const auto amplitudes = Astate._raw;
                    Kokkos::parallel_for(
                        "gradient_control_projection",
                        Kokkos::RangePolicy<internal::SpaceType<Space>>(0, Astate.dim()),
                        KOKKOS_LAMBDA(std::uint64_t basis) {
                            if ((basis & control_mask) != control_values) amplitudes(basis) = 0.;
                        });
                }
                // d<E>/dt = scale * Im(<bistate| control_projector * Pauli |state>).
                const auto ip = internal::inner_product<Prec, Space>(bistate._raw, Astate._raw);
                gradient[key] += scale * static_cast<double>(ip.imag());
            }
        }

        if (cur_gate.index() == 0) {
            const auto& g = std::get<0>(cur_gate);

            auto inv = g->get_inverse();
            inv->update_quantum_state(bistate);
            inv->update_quantum_state(state);
        } else {
            const auto& [pgate, key] = std::get<1>(cur_gate);

            auto inv = pgate->get_inverse();
            const auto it = parameters.find(key);
            if (it == parameters.end()) {
                throw std::runtime_error(
                    "Circuit::compute_expectation_gradient_backprop: parameter named " + key +
                    " is not given.");
            }
            const auto param = it->second;

            inv->update_quantum_state(bistate, param);
            inv->update_quantum_state(state, param);
        }
    }
    return gradient;
}
template std::unordered_map<std::string, double>
Circuit<internal::Prec>::compute_expectation_gradient_backprop(
    StateVector<internal::Prec, ExecutionSpace::Host>& state,
    StateVector<internal::Prec, ExecutionSpace::Host>& bistate,
    const std::map<std::string, double>& parameters);
template std::unordered_map<std::string, double>
Circuit<internal::Prec>::compute_expectation_gradient_backprop(
    StateVector<internal::Prec, ExecutionSpace::HostSerial>& state,
    StateVector<internal::Prec, ExecutionSpace::HostSerial>& bistate,
    const std::map<std::string, double>& parameters);
#ifdef SCALUQ_USE_DEVICE
template std::unordered_map<std::string, double>
Circuit<internal::Prec>::compute_expectation_gradient_backprop(
    StateVector<internal::Prec, ExecutionSpace::Default>& state,
    StateVector<internal::Prec, ExecutionSpace::Default>& bistate,
    const std::map<std::string, double>& parameters);
#endif  // SCALUQ_USE_DEVICE

template <Precision Prec>
template <ExecutionSpace Space>
std::unordered_map<std::string, double> Circuit<Prec>::compute_expectation_gradient(
    const Operator<Prec, Space>& obs, const std::map<std::string, double>& parameters) {
    if (!obs.is_hermitian()) {
        throw std::runtime_error(
            "Circuit::compute_expectation_gradient: observable must be Hermitian.");
    }
    StateVector<Prec, Space> state(required_n_qubits());
    this->update_quantum_state(state, parameters);

    StateVector<Prec, Space> bistate = state.copy();
    obs.apply_to_state(bistate);
    return compute_expectation_gradient_backprop(state, bistate, parameters);
}
template std::unordered_map<std::string, double>
Circuit<internal::Prec>::compute_expectation_gradient<ExecutionSpace::Host>(
    const Operator<internal::Prec, ExecutionSpace::Host>& obs,
    const std::map<std::string, double>& parameters);
template std::unordered_map<std::string, double>
Circuit<internal::Prec>::compute_expectation_gradient<ExecutionSpace::HostSerial>(
    const Operator<internal::Prec, ExecutionSpace::HostSerial>& obs,
    const std::map<std::string, double>& parameters);
#ifdef SCALUQ_USE_DEVICE
template std::unordered_map<std::string, double>
Circuit<internal::Prec>::compute_expectation_gradient<ExecutionSpace::Default>(
    const Operator<internal::Prec, ExecutionSpace::Default>& obs,
    const std::map<std::string, double>& parameters);
#endif  // SCALUQ_USE_DEVICE

template class Circuit<internal::Prec>;
}  // namespace scaluq
