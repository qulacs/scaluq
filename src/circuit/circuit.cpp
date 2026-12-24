#include <limits>
#include <ranges>
#include <scaluq/circuit/circuit.hpp>
#include <scaluq/gate/gate_factory.hpp>
#include <scaluq/gate/merge_gate.hpp>
#include <scaluq/gate/param_gate_factory.hpp>
#include <scaluq/prec_space.hpp>
#include <scaluq/util/utility.hpp>
#include <unordered_set>

namespace scaluq {
namespace {
// Structural passes visit both alternatives. Execution selects a branch separately.
template <bool Reverse = false, Precision Prec, class Visitor>
void for_each_gate(const Circuit<Prec>& circuit, const Visitor& visit) {
    auto step = [&](const auto& instruction) {
        if (const auto* child = std::get_if<Circuit<Prec>>(&instruction.operation)) {
            for_each_gate<Reverse>(*child, visit);
            if (instruction.else_circuit) for_each_gate<Reverse>(*instruction.else_circuit, visit);
        } else {
            visit(std::get<typename Circuit<Prec>::GateWithKey>(instruction.operation));
        }
    };
    if constexpr (Reverse) {
        for (const auto& instruction : circuit.instructions() | std::views::reverse)
            step(instruction);
    } else {
        for (const auto& instruction : circuit.instructions()) step(instruction);
    }
}

// Keep one random stream and register throughout the traversal. Unconditional
// subcircuits use batched kernels. Only conditional blocks split into individual states.
template <Precision Prec, class Context, class Lookup>
void execute_instruction(const typename Circuit<Prec>::Instruction& instruction,
                         Context& context,
                         const Lookup& lookup) {
    auto execute = [&](const Circuit<Prec>& circuit) {
        for (const auto& child : circuit.instructions()) {
            execute_instruction<Prec>(child, context, lookup);
        }
    };
    if (instruction.condition) {
        if constexpr (requires { context.states; }) {
            for (std::uint64_t i = 0; i < context.states->batch_size(); ++i) {
                auto state = context.states->view_state_vector_at(i);
                internal::ExecutionContext single{
                    state, (*context.classical_register)[i], *context.random_engine};
                execute_instruction<Prec>(
                    instruction, single, [&](const std::string& key) { return lookup(key)[i]; });
            }
            return;
        } else if (!(*instruction.condition)(*context.classical_register)) {
            if (instruction.else_circuit) execute(*instruction.else_circuit);
            return;
        }
    }
    if (const auto* child = std::get_if<Circuit<Prec>>(&instruction.operation)) {
        execute(*child);
        return;
    }
    const auto& gate = std::get<typename Circuit<Prec>::GateWithKey>(instruction.operation);
    if (gate.index() == 0) {
        std::get<0>(gate)->update_quantum_state(context);
    } else {
        const auto& [param_gate, key] = std::get<1>(gate);
        param_gate->update_quantum_state(context, lookup(key));
    }
}

// Hold the entry snapshot while a user condition can edit the original circuit.
template <Precision Prec, class Context, class Parameters>
void execute_circuit(Circuit<Prec> circuit, Context& context, const Parameters& parameters) {
    for (const auto& instruction : circuit.instructions()) {
        execute_instruction<Prec>(instruction, context, [&](const std::string& key) -> const auto& {
            return parameters.at(key);
        });
    }
}

template <Precision Prec>
void check_gradient_circuit(const Circuit<Prec>& circuit,
                            const std::map<std::string, double>& parameters) {
    constexpr double tolerance = Prec == Precision::F64   ? 1e-12
                                 : Prec == Precision::F32 ? 1e-5
                                 : Prec == Precision::F16 ? 0.005
                                                          : 0.02;
    for_each_gate(circuit, [&](const auto& entry) {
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
            return;
        }
        const auto& gate = std::get<0>(entry);
        switch (gate.gate_type()) {
            case GateType::Pauli: {
                const double norm = std::norm(PauliGate<Prec>(gate)->pauli().coef());
                if (!std::isfinite(norm) || std::abs(norm - 1.) > tolerance) {
                    throw std::invalid_argument(
                        "Expectation gradient requires unitary Pauli gates.");
                }
                return;
            }
            case GateType::PauliRotation: {
                const auto rotation = PauliRotationGate<Prec>(gate);
                const auto coef = rotation->pauli().coef();
                if (!std::isfinite(coef.real()) || coef.imag() != 0. ||
                    !std::isfinite(rotation->angle())) {
                    throw std::invalid_argument(
                        "Expectation gradient requires unitary Pauli rotations.");
                }
                return;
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
                return;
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
    });
}
}  // namespace

template <Precision Prec>
const std::vector<typename Circuit<Prec>::GateWithKey>& Circuit<Prec>::gate_list() const {
    std::lock_guard lock(_storage->cache_mutex);
    if (!_storage->flat_gates) {
        std::vector<GateWithKey> gates;
        gates.reserve(n_instructions());
        for (std::uint64_t i = 0; i < n_instructions(); ++i) gates.push_back(get_gate_at(i));
        _storage->flat_gates.emplace(std::move(gates));
    }
    return *_storage->flat_gates;
}

// Validation and key collection depend on each snapshot only once. Execution,
// noise simulation and backpropagation still visit every occurrence.
template <Precision Prec>
template <class Visitor>
void Circuit<Prec>::for_each_unique_gate(const Visitor& visit) const {
    std::unordered_set<const Storage*> seen;
    auto walk = [&](auto&& self, const Circuit& circuit) -> void {
        if (_storage->depth && !seen.insert(circuit._storage.get()).second) return;
        for (const auto& instruction : circuit.instructions()) {
            if (const auto* child = std::get_if<Circuit>(&instruction.operation)) {
                self(self, *child);
                if (instruction.else_circuit) self(self, *instruction.else_circuit);
            } else {
                visit(std::get<GateWithKey>(instruction.operation));
            }
        }
    };
    walk(walk, *this);
}

template <Precision Prec>
template <class Parameters>
void Circuit<Prec>::check_parameters(const Parameters& parameters, std::uint64_t batch_size) const {
    for_each_unique_gate([&](const auto& gate) {
        if (gate.index() == 0) return;
        const auto& key = std::get<1>(gate).second;
        const auto it = parameters.find(key);
        if (it == parameters.end()) {
            throw std::runtime_error("Circuit::update_quantum_state: parameter named " + key +
                                     " is not given.");
        }
        if constexpr (requires { it->second.size(); }) {
            if (it->second.size() != batch_size) {
                throw std::runtime_error("Circuit::update_quantum_state: parameter size mismatch.");
            }
        }
    });
}

template <Precision Prec>
std::set<std::string> Circuit<Prec>::key_set() const {
    std::set<std::string> keys;
    for_each_unique_gate([&](const auto& gate) {
        if (gate.index() == 1) keys.insert(std::get<1>(gate).second);
    });
    return keys;
}

template <Precision Prec>
std::uint64_t Circuit<Prec>::calculate_depth() const {
    const auto n = required_n_qubits();
    if (!n) return 0;

    // A snapshot maps input depths to max(input[from] + length) at each output.
    // Store only reachable paths. Identity paths are implicit since depths never decrease.
    struct Path {
        std::uint64_t from, to, length;
    };
    std::unordered_map<const Storage*, std::vector<Path>> summaries;
    using Depth = std::optional<std::uint64_t>;
    using Depths = std::vector<Depth>;
    auto saturating_add = [](std::uint64_t a, std::uint64_t b) {
        // Sequential reuse can double the expanded depth at each nesting level.
        constexpr auto limit = std::numeric_limits<std::uint64_t>::max();
        return a > limit - b ? limit : a + b;
    };
    auto schedule = [&](auto&& self, const Circuit& circuit, Depths& steps) -> void {
        auto apply = [&](const Circuit& block, const Depths& input) {
            auto [it, inserted] = summaries.try_emplace(block._storage.get());
            auto& paths = it->second;
            if (inserted) {
                // Schedule once per active input, leaving all other inputs unreachable.
                const auto qubits = internal::mask_to_vector(block.required_operand_qubit_mask());
                for (auto from : qubits) {
                    Depths column(n);
                    column[from] = 0;
                    self(self, block, column);
                    for (auto to : qubits) {
                        if (column[to]) paths.push_back({from, to, *column[to]});
                    }
                }
            }
            for (const auto& [from, to, length] : paths) {
                if (!input[from]) continue;
                const Depth candidate = saturating_add(*input[from], length);
                steps[to] = std::max(steps[to], candidate);
            }
        };
        for (const auto& instruction : circuit.instructions()) {
            if (const auto* child = std::get_if<Circuit>(&instruction.operation)) {
                // Both alternatives contribute to the maximum from the same input.
                const auto input = steps;
                apply(*child, input);
                if (instruction.else_circuit) apply(*instruction.else_circuit, input);
                continue;
            }
            const auto& gate = std::get<GateWithKey>(instruction.operation);
            const auto operands = gate.index() == 0 ? std::get<0>(gate)->operand_qubit_list()
                                                    : std::get<1>(gate).first->operand_qubit_list();
            Depth depth;
            for (auto q : operands) depth = std::max(depth, steps[q]);
            if (depth) {
                const auto next = saturating_add(*depth, 1);
                for (auto q : operands) steps[q] = next;
            }
        }
    };
    Depths depths(n, 0);
    schedule(schedule, *this, depths);
    return std::ranges::max(depths).value();
}

template <Precision Prec>
void Circuit<Prec>::append(Instruction instruction) {
    const auto* child = std::get_if<Circuit>(&instruction.operation);
    if (child && (child->_storage->depth >= max_nesting_depth ||
                  (instruction.else_circuit &&
                   instruction.else_circuit->_storage->depth >= max_nesting_depth))) {
        throw std::invalid_argument("Circuit: maximum nesting depth exceeded.");
    }
    std::uint64_t mask = 0;
    bool classical = instruction.condition.has_value();
    if (!child) {
        const auto& gate = std::get<GateWithKey>(instruction.operation);
        mask = gate.index() == 0 ? std::get<0>(gate)->operand_qubit_mask()
                                 : std::get<1>(gate).first->operand_qubit_mask();
        classical |= gate.index() == 0 && std::get<0>(gate).gate_type() == GateType::Measurement;
    }
    detach();
    _storage->instructions.push_back(std::move(instruction));
    _storage->operand_mask |= mask;
    _storage->has_classical |= classical;
    const auto& added = _storage->instructions.back();
    if (const auto* block = std::get_if<Circuit>(&added.operation)) {
        _storage->include(*block->_storage, 1);
        if (added.else_circuit) _storage->include(*added.else_circuit->_storage, 1);
    }
}

template <Precision Prec>
void Circuit<Prec>::add_circuit(const Circuit& circuit) {
    const auto source = circuit._storage;
    detach();
    auto& dest = _storage->instructions;
    dest.insert(dest.end(), source->instructions.begin(), source->instructions.end());
    _storage->include(*source);
}

template <Precision Prec>
void Circuit<Prec>::add_circuit(Circuit&& circuit) {
    if (this == &circuit || circuit._storage.use_count() > 1) {
        add_circuit(circuit);
        return;
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    detach();
    auto& dest = _storage->instructions;
    auto& source = circuit._storage->instructions;
    dest.insert(
        dest.end(), std::make_move_iterator(source.begin()), std::make_move_iterator(source.end()));
    _storage->include(*circuit._storage);
    circuit = Circuit();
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
    check_parameters(parameters);
    std::mt19937_64 random_engine(internal::resolve_seed(seed));
    internal::ExecutionContext<Prec, Space> context{state, classical_register, random_engine};
    execute_circuit(*this, context, parameters);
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
    check_parameters(parameters);
    std::mt19937_64 random_engine(internal::resolve_seed(seed));
    internal::ExecutionContextDensityMatrix<Prec, Space> context{
        state, classical_register, random_engine};
    execute_circuit(*this, context, parameters);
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
    check_parameters(parameters, states.batch_size());
    std::mt19937_64 random_engine(internal::resolve_seed(seed));
    internal::ExecutionContextBatched<Prec, Space> context{
        states, classical_register, random_engine};
    execute_circuit(*this, context, parameters);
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
Circuit<Prec> Circuit<Prec>::get_inverse() const {
    TransformCache cache;
    return inverse(cache);
}

template <Precision Prec>
Circuit<Prec> Circuit<Prec>::inverse(TransformCache& cache) const {
    if (auto it = cache.find(_storage.get()); it != cache.end()) return it->second;
    Circuit result;
    result._storage->instructions.reserve(n_instructions());
    for (auto instruction : instructions() | std::views::reverse) {
        if (auto* child = std::get_if<Circuit>(&instruction.operation)) {
            *child = child->inverse(cache);
            if (instruction.else_circuit) {
                instruction.else_circuit = instruction.else_circuit->inverse(cache);
            }
        } else {
            auto& gate = std::get<GateWithKey>(instruction.operation);
            if (gate.index() == 0) {
                std::get<0>(gate) = std::get<0>(gate)->get_inverse();
            } else {
                auto& param_gate = std::get<1>(gate).first;
                param_gate = param_gate->get_inverse();
            }
        }
        result.append(std::move(instruction));
    }
    cache.emplace(_storage.get(), result);
    return result;
}

template <Precision Prec>
template <ExecutionSpace Space>
void Circuit<Prec>::optimize(std::uint64_t max_block_size) {
    TransformCache cache;
    *this = optimized<Space>(max_block_size, cache);
}

template <Precision Prec>
template <ExecutionSpace Space>
Circuit<Prec> Circuit<Prec>::optimized(std::uint64_t max_block_size, TransformCache& cache) const {
    if (auto it = cache.find(_storage.get()); it != cache.end()) return it->second;
    Circuit result;
    double global_phase = 0.;
    std::vector<Gate<Prec>> gate_pool;  // waitlist for merge or push
    constexpr std::uint64_t NO_GATES = std::numeric_limits<std::uint64_t>::max();
    const std::uint64_t n_qubits = required_n_qubits();
    std::vector<std::uint64_t> waiting_gate_idx_at_qubit(
        n_qubits,
        NO_GATES);  // which gate is waiting in the qubit (by index of gate_pool)
    auto get_operand_list = [&](const GateWithKey& gate_with_key) {
        if (gate_with_key.index() == 0)
            return std::get<0>(gate_with_key)->operand_qubit_list();
        else
            return std::get<1>(gate_with_key).first->operand_qubit_list();
    };
    auto push = [&](const GateWithKey& gate_with_key) {
        // clear waitlist and push gate to result
        for (std::uint64_t operand : get_operand_list(gate_with_key)) {
            waiting_gate_idx_at_qubit[operand] = NO_GATES;
        }
        result.append({gate_with_key});
    };
    auto wait = [&](const Gate<Prec>& gate) {
        // wait for merge or push
        std::uint64_t new_idx = gate_pool.size();
        for (std::uint64_t operand : gate->operand_qubit_list()) {
            waiting_gate_idx_at_qubit[operand] = new_idx;
        }
        gate_pool.push_back(gate);
    };
    auto get_waiting_gate_indices = [&](const GateWithKey& gate_with_key) {
        std::vector<std::uint64_t> waiting_gate_indices;
        for (std::uint64_t operand : get_operand_list(gate_with_key)) {
            if (waiting_gate_idx_at_qubit[operand] != NO_GATES)
                waiting_gate_indices.push_back(waiting_gate_idx_at_qubit[operand]);
        }
        std::ranges::sort(waiting_gate_indices);
        waiting_gate_indices.erase(std::ranges::unique(waiting_gate_indices).begin(),
                                   waiting_gate_indices.end());
        return waiting_gate_indices;
    };
    auto push_waiting_gates = [&](const GateWithKey& gate_with_key) {
        for (std::uint64_t idx : get_waiting_gate_indices(gate_with_key)) {
            push(gate_pool[idx]);
        }
    };
    auto get_newly_applied_qubits = [&](const GateWithKey& gate_with_key) {
        std::vector<std::uint64_t> newly_applied_qubits;
        for (std::uint64_t operand : get_operand_list(gate_with_key)) {
            if (waiting_gate_idx_at_qubit[operand] == NO_GATES)
                newly_applied_qubits.push_back(operand);
        }
        return newly_applied_qubits;
    };

    for (const auto& instruction : instructions()) {
        if (const auto* child = std::get_if<Circuit>(&instruction.operation)) {
            auto operands = child->required_operand_qubit_mask();
            if (instruction.else_circuit)
                operands |= instruction.else_circuit->required_operand_qubit_mask();
            for (auto q : internal::mask_to_vector(operands)) {
                auto idx = waiting_gate_idx_at_qubit[q];
                if (idx != NO_GATES) push(gate_pool[idx]);
            }
            Instruction block{child->template optimized<Space>(max_block_size, cache),
                              instruction.condition};
            if (instruction.else_circuit) {
                block.else_circuit =
                    instruction.else_circuit->template optimized<Space>(max_block_size, cache);
            }
            result.append(std::move(block));
            continue;
        }
        const auto& gate_with_key = std::get<GateWithKey>(instruction.operation);
        if (instruction.condition ||
            (gate_with_key.index() == 0 &&
             std::get<0>(gate_with_key).gate_type() == GateType::Measurement)) {
            push_waiting_gates(gate_with_key);
            result.append(instruction);
            continue;
        }
        if (gate_with_key.index() == 1 ||
            std::get<0>(gate_with_key).gate_type() == GateType::Probabilistic) {
            push_waiting_gates(gate_with_key);
            push(gate_with_key);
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
        std::vector<std::uint64_t> newly_applied_qubits = get_newly_applied_qubits(gate_with_key);
        std::uint64_t new_gate_size =
            std::accumulate(waiting_gate_indices.begin(),
                            waiting_gate_indices.end(),
                            newly_applied_qubits.size(),
                            [&](std::uint64_t acc, std::uint64_t idx) {
                                return acc + gate_pool[idx]->operand_qubit_list().size();
                            });
        auto is_pauli = [&](const Gate<Prec>& gate) {
            return gate.gate_type() == GateType::X || gate.gate_type() == GateType::Y ||
                   gate.gate_type() == GateType::Z || gate.gate_type() == GateType::Pauli;
        };
        auto is_pure_pauli = [&](const Gate<Prec>& gate) {
            return gate->control_qubit_mask() == 0ULL && is_pauli(gate);
        };
        bool all_pauli = is_pure_pauli(gate) &&
                         std::ranges::all_of(waiting_gate_indices, [&](std::uint64_t idx) {
                             return is_pure_pauli(gate_pool[idx]);
                         });
        if (waiting_gate_indices.size() == 1) {
            const Gate<Prec>& previous_gate = gate_pool[waiting_gate_indices[0]];
            // common control qubits are not counted as size
            std::uint64_t control_qubit_mask1 = gate->control_qubit_mask();
            std::uint64_t control_value_mask1 = gate->control_value_mask();
            std::uint64_t control_qubit_mask2 = previous_gate->control_qubit_mask();
            std::uint64_t control_value_mask2 = previous_gate->control_value_mask();
            new_gate_size -= std::popcount(control_qubit_mask1 & control_qubit_mask2 &
                                           ~(control_value_mask1 ^ control_value_mask2));

            // check whether both gates are pauli with same control qubits
            if (control_qubit_mask1 == control_qubit_mask2 &&
                control_value_mask1 == control_value_mask2 && is_pauli(gate) &&
                is_pauli(previous_gate)) {
                all_pauli = true;
            }
        }
        if (all_pauli || new_gate_size <= max_block_size) {
            // merge with waiting gates
            Gate<Prec> merged_gate = gate;
            for (std::uint64_t idx : waiting_gate_indices) {
                const auto& [new_merged_gate, phase] =
                    merge_gate<Prec, Space>(gate_pool[idx], merged_gate);
                merged_gate = new_merged_gate;
                global_phase += phase;
                // Cancellation can remove operands from the merged gate.
                for (std::uint64_t operand : gate_pool[idx]->operand_qubit_list()) {
                    waiting_gate_idx_at_qubit[operand] = NO_GATES;
                }
            }

            // wait
            wait(merged_gate);
        } else {
            // not merge
            // push waiting gates
            for (std::uint64_t idx : waiting_gate_indices) {
                push(gate_pool[idx]);
            }

            // wait
            wait(gate);
        }
    }
    for (auto idx : waiting_gate_idx_at_qubit) {
        if (idx != NO_GATES) push(gate_pool[idx]);
    }
    if (std::abs(global_phase) > 1e-12) result.add_gate(gate::GlobalPhase<Prec>(global_phase));
    cache.emplace(_storage.get(), result);
    return result;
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

    for_each_gate(*this, [&](const GateWithKey& g) {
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
    });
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
void Circuit<Prec>::check_state_vector_n_qubits(std::uint64_t n_qubits) const {
    if (required_n_qubits() > n_qubits) {
        throw std::runtime_error(
            "Circuit::update_quantum_state: state does not have enough qubits for this circuit.");
    }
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
    if (has_classical_instructions()) {
        throw std::invalid_argument(
            "Expectation gradient does not support classical instructions.");
    }
    check_gradient_circuit(*this, parameters);
    if (state.n_qubits() != bistate.n_qubits()) {
        throw std::invalid_argument("Expectation gradient: state dimensions must match.");
    }
    check_state_vector_n_qubits(state.n_qubits());

    std::unordered_map<std::string, double> gradient;
    const auto& key_set = this->key_set();
    gradient.reserve(key_set.size());
    for (const auto& key : key_set) {
        gradient.emplace(key, 0.0);
    }

    StateVector<Prec, Space> Astate(state.n_qubits());

    for_each_gate<true>(*this, [&](const GateWithKey& cur_gate) {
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
    });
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
