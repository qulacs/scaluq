#pragma once

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <variant>
#include <vector>

#include "../classical_register/classical_register.hpp"
#include "../classical_register/classical_register_batched.hpp"
#include "../gate/gate.hpp"
#include "../gate/gate_factory.hpp"
#include "../gate/param_gate.hpp"
#include "../operator/operator.hpp"
#include "../types.hpp"
#include "../util/random.hpp"

namespace scaluq {

// Predicates should be pure and stateless, depending only on the supplied register.
using ClassicalCondition = std::function<bool(const ClassicalRegister&)>;

// Shared snapshots support concurrent reads. Synchronize access to the same
// Circuit instance externally whenever a thread modifies it.
template <Precision Prec>
class Circuit {
public:
    using GateWithKey = std::variant<Gate<Prec>, std::pair<ParamGate<Prec>, std::string>>;
    struct Instruction {
        std::variant<GateWithKey, Circuit> operation;
        std::optional<ClassicalCondition> condition = std::nullopt;
        std::optional<Circuit> else_circuit = std::nullopt;
    };

    Circuit() = default;
    // Copy the handle even on move so every Circuit remains usable.
    Circuit(const Circuit&) noexcept = default;
    Circuit& operator=(const Circuit&) noexcept = default;

    [[nodiscard]] const std::vector<Instruction>& instructions() const {
        return _storage->instructions;
    }
    [[nodiscard]] std::uint64_t n_instructions() const { return instructions().size(); }
    [[nodiscard]] const Instruction& get_instruction_at(std::uint64_t idx) const {
        if (idx >= n_instructions()) {
            throw std::runtime_error("Circuit::get_instruction_at: index out of bounds.");
        }
        return instructions()[idx];
    }

    // Legacy flat access. Each nested block occupies one index. References are valid
    // until the next mutation of this circuit.
    [[nodiscard]] const std::vector<GateWithKey>& gate_list() const;
    [[nodiscard]] std::uint64_t n_gates() const { return n_instructions(); }
    [[nodiscard]] std::set<std::string> key_set() const;
    [[nodiscard]] const GateWithKey& get_gate_at(std::uint64_t idx) const {
        const auto& op = get_instruction_at(idx).operation;
        if (const auto* gate = std::get_if<GateWithKey>(&op)) return *gate;
        throw std::runtime_error("Circuit: nested circuit encountered. Use get_instruction_at().");
    }
    [[nodiscard]] std::optional<std::string> get_param_key_at(std::uint64_t idx) const {
        const auto* gate = std::get_if<GateWithKey>(&get_instruction_at(idx).operation);
        if (!gate || gate->index() == 0) return std::nullopt;
        return std::get<1>(*gate).second;
    }
    [[nodiscard]] std::optional<ClassicalCondition> get_classical_condition_at(
        std::uint64_t idx) const {
        return get_instruction_at(idx).condition;
    }

    [[nodiscard]] std::uint64_t calculate_depth() const;

    void add_gate(const Gate<Prec>& gate) { append({GateWithKey{gate}}); }
    void add_param_gate(const ParamGate<Prec>& param_gate, std::string_view parameter_key) {
        append({GateWithKey{std::pair{param_gate, std::string(parameter_key)}}});
    }
    void add_conditional_gate(const Gate<Prec>& gate, ClassicalCondition condition) {
        append({GateWithKey{gate}, std::move(condition)});
    }
    void add_conditional_gate(const Gate<Prec>& gate,
                              std::uint64_t classical_bit_index,
                              bool expected_value) {
        add_conditional_gate(gate, bit_condition(classical_bit_index, expected_value));
    }
    void add_conditional_param_gate(const ParamGate<Prec>& param_gate,
                                    std::string_view parameter_key,
                                    ClassicalCondition condition) {
        append(
            {GateWithKey{std::pair{param_gate, std::string(parameter_key)}}, std::move(condition)});
    }
    void add_conditional_param_gate(const ParamGate<Prec>& param_gate,
                                    std::string_view parameter_key,
                                    std::uint64_t classical_bit_index,
                                    bool expected_value) {
        add_conditional_param_gate(
            param_gate, parameter_key, bit_condition(classical_bit_index, expected_value));
    }

    // Append one snapshot. A condition is evaluated once per state on entry to the block.
    void add_subcircuit(const Circuit& circuit) { append({circuit}); }
    void add_conditional_circuit(const Circuit& then_circuit, ClassicalCondition condition) {
        append({then_circuit, std::move(condition)});
    }
    void add_conditional_circuit(const Circuit& then_circuit,
                                 std::uint64_t classical_bit_index,
                                 bool expected_value) {
        add_conditional_circuit(then_circuit, bit_condition(classical_bit_index, expected_value));
    }
    void add_conditional_circuit(const Circuit& then_circuit,
                                 const Circuit& else_circuit,
                                 ClassicalCondition condition) {
        append({then_circuit, std::move(condition), else_circuit});
    }
    void add_conditional_circuit(const Circuit& then_circuit,
                                 const Circuit& else_circuit,
                                 std::uint64_t classical_bit_index,
                                 bool expected_value) {
        add_conditional_circuit(
            then_circuit, else_circuit, bit_condition(classical_bit_index, expected_value));
    }

    template <ExecutionSpace Space>
    void add_observable_rotation_gate(const Operator<Prec, Space>& observable,
                                      double angle,
                                      std::int64_t num_repeats) {
        if (!observable.is_hermitian()) {
            throw std::runtime_error(
                "Circuit::add_observable_rotation_gate: not implemented for non hermitian.");
        }
        if (num_repeats <= 0) {
            throw std::invalid_argument("add_observable_rotation_gate: num_repeats must be > 0.");
        }
        if (std::abs(angle) < 1e-12) {
            return;
        }

        double theta = angle / static_cast<double>(num_repeats);
        const std::vector<PauliOperator<Prec>>& terms = observable.get_terms();
        for (std::int64_t i = 0; i < num_repeats; ++i) {
            for (const auto& term : terms) {
                this->add_gate(gate::PauliRotation<Prec>(term, theta));
            }
        }
    }

    void add_circuit(const Circuit<Prec>& circuit);
    void add_circuit(Circuit<Prec>&& circuit);

    template <ExecutionSpace Space>
    void update_quantum_state(StateVector<Prec, Space>& state,
                              const std::map<std::string, double>& parameters = {},
                              std::optional<std::uint64_t> seed = std::nullopt) const;
    template <ExecutionSpace Space>
    void update_quantum_state(StateVector<Prec, Space>& state,
                              ClassicalRegister& classical_register,
                              const std::map<std::string, double>& parameters = {},
                              std::optional<std::uint64_t> seed = std::nullopt) const;
    template <ExecutionSpace Space>
    void update_quantum_state(DensityMatrix<Prec, Space>& state,
                              const std::map<std::string, double>& parameters = {},
                              std::optional<std::uint64_t> seed = std::nullopt) const;
    template <ExecutionSpace Space>
    void update_quantum_state(DensityMatrix<Prec, Space>& state,
                              ClassicalRegister& classical_register,
                              const std::map<std::string, double>& parameters = {},
                              std::optional<std::uint64_t> seed = std::nullopt) const;
    template <ExecutionSpace Space>
    void update_quantum_state(StateVectorBatched<Prec, Space>& states,
                              const std::map<std::string, std::vector<double>>& parameters = {},
                              std::optional<std::uint64_t> seed = std::nullopt) const;
    template <ExecutionSpace Space>
    void update_quantum_state(StateVectorBatched<Prec, Space>& states,
                              ClassicalRegisterBatched& classical_register,
                              const std::map<std::string, std::vector<double>>& parameters = {},
                              std::optional<std::uint64_t> seed = std::nullopt) const;

    Circuit copy() const { return *this; }

    // Reverse each branch under the same condition. Measurements have no inverse.
    Circuit get_inverse() const;

    template <ExecutionSpace Space>
    void optimize(std::uint64_t max_block_size = 3);

    friend void to_json(Json& j, const Circuit& circuit) {
        j = Json{{"gate_list", Json::array()}};
        for (const auto& instruction : circuit.instructions()) {
            if (instruction.condition) {
                throw std::runtime_error(
                    "Circuit::to_json: classically controlled instructions cannot be serialized.");
            }
            if (const auto* child = std::get_if<Circuit>(&instruction.operation)) {
                j["gate_list"].emplace_back(Json{{"circuit", *child}});
                continue;
            }
            const auto& gate = std::get<GateWithKey>(instruction.operation);
            if (gate.index() == 0)
                j["gate_list"].emplace_back(Json{{"gate", std::get<0>(gate)}});
            else
                j["gate_list"].emplace_back(
                    Json{{"gate", std::get<1>(gate).first}, {"key", std::get<1>(gate).second}});
        }
    }

    friend void from_json(const Json& j, Circuit& circuit) { circuit = parse_circuit(j, 0); }

    /**
     * @brief サンプリングされうるすべてのパターンに対して，それぞれが何回選ばれたかを返す
     */
    template <ExecutionSpace Space>
    std::vector<std::pair<StateVector<Prec, Space>, std::int64_t>> simulate_noise(
        const StateVector<Prec, Space>& initial_state,
        std::uint64_t sampling_count,
        const std::map<std::string, double>& parameters = {},
        std::optional<std::uint64_t> seed = std::nullopt) const;

    // Gradients require deterministic unitary gates and Hermitian rotation generators.
    template <ExecutionSpace Space>
    std::unordered_map<std::string, double> compute_expectation_gradient_backprop(
        StateVector<Prec, Space>& state,
        StateVector<Prec, Space>& bistate,
        const std::map<std::string, double>& parameters);

    template <ExecutionSpace Space>
    std::unordered_map<std::string, double> compute_expectation_gradient(
        const Operator<Prec, Space>& observable, const std::map<std::string, double>& parameters);

private:
    static constexpr std::size_t max_nesting_depth = 1024;

    static Circuit parse_circuit(const Json& j, std::size_t depth) {
        if (depth > max_nesting_depth) {
            throw std::invalid_argument("Circuit: maximum nesting depth exceeded.");
        }
        const auto& list = j.at("gate_list");
        if (!list.is_array()) throw std::invalid_argument("Circuit: expected a gate_list array.");
        Circuit result;
        for (const auto& entry : list) {
            if (entry.contains("circuit") && entry.size() == 1) {
                result.add_subcircuit(parse_circuit(entry.at("circuit"), depth + 1));
            } else if (entry.contains("gate") && entry.size() == 1) {
                result.add_gate(entry.at("gate").get<Gate<Prec>>());
            } else if (entry.contains("gate") && entry.contains("key") && entry.size() == 2) {
                result.add_param_gate(entry.at("gate").get<ParamGate<Prec>>(),
                                      entry.at("key").get<std::string>());
            } else {
                throw std::invalid_argument(
                    "Circuit: expected a circuit or a gate with optional key.");
            }
        }
        return result;
    }

    struct Storage {
        std::vector<Instruction> instructions;
        // Cache structural properties on the snapshot so shared branches contribute in O(1).
        std::size_t depth = 0;
        std::uint64_t operand_mask = 0;
        bool has_classical = false;

        void include(const Storage& source, std::size_t nesting = 0) {
            depth = std::max(depth, source.depth + nesting);
            operand_mask |= source.operand_mask;
            has_classical |= source.has_classical;
        }

        // Materialize the legacy vector reference only on demand. Concurrent readers
        // may share a snapshot. Writers discard the projection on mutation.
        mutable std::mutex cache_mutex;
        mutable std::optional<std::vector<GateWithKey>> flat_gates;
        Storage() = default;
        Storage(const Storage& other) : instructions(other.instructions) { include(other); }
    };
    std::shared_ptr<Storage> _storage = std::make_shared<Storage>();

    void detach() {
        if (_storage.use_count() > 1) {
            _storage = std::make_shared<Storage>(*_storage);
        } else {
            // Acquire writes preceding the last release of a shared snapshot.
            std::atomic_thread_fence(std::memory_order_acquire);
            _storage->flat_gates.reset();
        }
    }
    // Pass by value to capture the old storage before detaching, even for self-nesting.
    void append(Instruction instruction);

    using TransformCache = std::unordered_map<const Storage*, Circuit>;
    Circuit inverse(TransformCache& cache) const;
    template <ExecutionSpace Space>
    Circuit optimized(std::uint64_t max_block_size, TransformCache& cache) const;
    template <class Visitor>
    void for_each_unique_gate(const Visitor& visit) const;
    template <class Parameters>
    void check_parameters(const Parameters& parameters, std::uint64_t batch_size = 0) const;

    static ClassicalCondition bit_condition(std::uint64_t index, bool expected) {
        return [index, expected](const ClassicalRegister& reg) { return reg[index] == expected; };
    }

    [[nodiscard]] std::uint64_t required_operand_qubit_mask() const {
        return _storage->operand_mask;
    }
    [[nodiscard]] std::uint64_t required_n_qubits() const {
        return std::bit_width(required_operand_qubit_mask());
    }
    [[nodiscard]] bool has_classical_instructions() const { return _storage->has_classical; }
    void check_state_vector_n_qubits(std::uint64_t n_qubits) const;
};

#ifdef SCALUQ_USE_NANOBIND
namespace internal {
using CircuitSingleParameters = std::map<std::string, double>;
using CircuitBatchedParameters = std::map<std::string, std::vector<double>>;
using CircuitParameterVariant =
    std::variant<std::monostate, CircuitBatchedParameters, CircuitSingleParameters>;

template <Precision Prec, ExecutionSpace Space>
void update_circuit_state(const Circuit<Prec>& circuit,
                          StateVector<Prec, Space>* state,
                          ClassicalRegisterVariant classical_register,
                          const CircuitParameterVariant& parameter_arg,
                          std::optional<std::uint64_t> seed,
                          const nb::kwargs& kwargs) {
    CircuitSingleParameters parameters;
    if (const auto* value = std::get_if<CircuitSingleParameters>(&parameter_arg)) {
        parameters = *value;
    } else if (const auto* value = std::get_if<CircuitBatchedParameters>(&parameter_arg)) {
        if (!value->empty()) {
            throw std::runtime_error(
                "Circuit::update_quantum_state(): StateVector requires dict[str, float] "
                "parameters.");
        }
    }
    for (auto&& [key, param] : kwargs) {
        if (!std::holds_alternative<std::monostate>(parameter_arg)) {
            throw std::runtime_error(
                "Circuit::update_quantum_state(): parameters were specified both as dict and "
                "kwargs.");
        }
        parameters[nb::cast<std::string>(key)] = nb::cast<double>(param);
    }

    std::visit(
        Overloaded{[&](std::monostate) {
                       circuit.template update_quantum_state<Space>(
                           *state, parameters, seed.value_or(std::random_device{}()));
                   },
                   [&](ClassicalRegister* reg) {
                       circuit.template update_quantum_state<Space>(
                           *state, *reg, parameters, seed.value_or(std::random_device{}()));
                   },
                   [&](ClassicalRegisterBatched*) {
                       throw std::runtime_error(
                           "Circuit::update_quantum_state(): ClassicalRegisterBatched cannot be "
                           "used with StateVector.");
                   }},
        classical_register);
}

template <Precision Prec, ExecutionSpace Space>
void update_circuit_state(const Circuit<Prec>& circuit,
                          DensityMatrix<Prec, Space>* state,
                          ClassicalRegisterVariant classical_register,
                          const CircuitParameterVariant& parameter_arg,
                          std::optional<std::uint64_t> seed,
                          const nb::kwargs& kwargs) {
    CircuitSingleParameters parameters;
    if (const auto* value = std::get_if<CircuitSingleParameters>(&parameter_arg)) {
        parameters = *value;
    } else if (const auto* value = std::get_if<CircuitBatchedParameters>(&parameter_arg)) {
        if (!value->empty()) {
            throw std::runtime_error(
                "Circuit::update_quantum_state(): DensityMatrix requires dict[str, float] "
                "parameters.");
        }
    }
    for (auto&& [key, param] : kwargs) {
        if (!std::holds_alternative<std::monostate>(parameter_arg)) {
            throw std::runtime_error(
                "Circuit::update_quantum_state(): parameters were specified both as dict and "
                "kwargs.");
        }
        parameters[nb::cast<std::string>(key)] = nb::cast<double>(param);
    }

    std::visit(
        Overloaded{[&](std::monostate) {
                       circuit.template update_quantum_state<Space>(
                           *state, parameters, seed.value_or(std::random_device{}()));
                   },
                   [&](ClassicalRegister* reg) {
                       circuit.template update_quantum_state<Space>(
                           *state, *reg, parameters, seed.value_or(std::random_device{}()));
                   },
                   [&](ClassicalRegisterBatched*) {
                       throw std::runtime_error(
                           "Circuit::update_quantum_state(): ClassicalRegisterBatched cannot be "
                           "used with DensityMatrix.");
                   }},
        classical_register);
}

template <Precision Prec, ExecutionSpace Space>
void update_circuit_state(const Circuit<Prec>& circuit,
                          StateVectorBatched<Prec, Space>* states,
                          ClassicalRegisterVariant classical_register,
                          const CircuitParameterVariant& parameter_arg,
                          std::optional<std::uint64_t> seed,
                          const nb::kwargs& kwargs) {
    CircuitBatchedParameters parameters;
    if (const auto* value = std::get_if<CircuitBatchedParameters>(&parameter_arg)) {
        parameters = *value;
    } else if (const auto* value = std::get_if<CircuitSingleParameters>(&parameter_arg)) {
        if (!value->empty()) {
            throw std::runtime_error(
                "Circuit::update_quantum_state(): StateVectorBatched requires dict[str, "
                "Sequence[float]] parameters.");
        }
    }
    for (auto&& [key, param] : kwargs) {
        if (!std::holds_alternative<std::monostate>(parameter_arg)) {
            throw std::runtime_error(
                "Circuit::update_quantum_state(): parameters were specified both as dict and "
                "kwargs.");
        }
        parameters[nb::cast<std::string>(key)] = nb::cast<std::vector<double>>(param);
    }

    std::visit(
        Overloaded{[&](std::monostate) {
                       circuit.template update_quantum_state<Space>(
                           *states, parameters, seed.value_or(std::random_device{}()));
                   },
                   [&](ClassicalRegister*) {
                       throw std::runtime_error(
                           "Circuit::update_quantum_state(): ClassicalRegister cannot be used "
                           "with StateVectorBatched.");
                   },
                   [&](ClassicalRegisterBatched* reg) {
                       circuit.template update_quantum_state<Space>(
                           *states, *reg, parameters, seed.value_or(std::random_device{}()));
                   }},
        classical_register);
}

template <Precision Prec>
void register_circuit_update_quantum_state(nb::class_<Circuit<Prec>>& c) {
    using namespace nb::literals;

    constexpr const char* update_signature =
        "def update_quantum_state(self, state: StateVector | StateVectorBatched | DensityMatrix, "
        "*, params: Mapping[str, float] | Mapping[str, Sequence[float]] | None = None, "
        "classical_register: scaluq.scaluq_core.ClassicalRegister | "
        "scaluq.scaluq_core.ClassicalRegisterBatched | None = None, seed: int | None = "
        "None, **kwargs) -> None";
    auto update_doc_str =
        DocString()
            .desc("Apply circuit to `state`. `state` in args is directly updated.")
            .desc(
                "Parameters can be passed as a dict or keyword arguments. For batched states, "
                "parameter values must be sequences with length equal to batch size.")
            .desc(
                "Supply parameters for both branches. Conditions are checked once per state on "
                "entry to each block, using the current classical register.")
            .arg("state",
                 "StateVector | StateVectorBatched | DensityMatrix",
                 "State to be updated. A DensityMatrix is updated as ρ → UρU†; probabilistic "
                 "gates act as the corresponding mixture.")
            .arg("params",
                 "Mapping[str, float] | Mapping[str, Sequence[float]] | None",
                 "Parameter dictionary. Use float values for `StateVector` and sequences for "
                 "`StateVectorBatched`.")
            .arg("classical_register",
                 "ClassicalRegister | ClassicalRegisterBatched | None",
                 "Classical register to be used by gates in the circuit.")
            .arg("seed", "int | None", "Seed for random number generator.")
            .build_as_google_style();

    c.def(
        "update_quantum_state",
        [](const Circuit<Prec>& circuit,
           GateStateVariant<Prec> state,
           CircuitParameterVariant parameters,
           nb::handle classical_register,
           std::optional<std::uint64_t> seed,
           nb::kwargs kwargs) {
            auto classical_register_variant = parse_classical_register(classical_register);
            visit_gate_state<Prec>(state, [&](auto* state_ptr) {
                update_circuit_state<Prec>(
                    circuit, state_ptr, classical_register_variant, parameters, seed, kwargs);
            });
        },
        "state"_a,
        nb::kw_only(),
        // Accept the None defaults when only classical_register or seed is supplied.
        "params"_a.none() = std::monostate{},
        "classical_register"_a.none() = nb::none(),
        "seed"_a = std::nullopt,
        "kwargs"_a,
        nb::sig(update_signature),
        update_doc_str.c_str());
}

template <Precision Prec, ExecutionSpace Space>
void register_circuit_space_bindings(nb::class_<Circuit<Prec>>& c) {
    using namespace nb::literals;

    c.def(
         "update_quantum_state",
         [&](const Circuit<Prec>& circuit, StateVector<Prec, Space>& state, nb::kwargs kwargs) {
             std::map<std::string, double> parameters;
             for (auto&& [key, param] : kwargs) {
                 parameters[nb::cast<std::string>(key)] = nb::cast<double>(param);
             }
             circuit.update_quantum_state(state, parameters);
         },
         "state"_a,
         "kwargs"_a,
         "Apply gate to the StateVector. StateVector in args is directly updated. If the "
         "circuit contains parametric gate, you have to give real value of parameter as "
         "\"name=value\" format in kwargs.")
        .def(
            "update_quantum_state",
            [](const Circuit<Prec>& circuit,
               StateVector<Prec, Space>& state,
               const std::map<std::string, double>& parameters,
               std::optional<std::uint64_t> seed) {
                circuit.update_quantum_state(state, parameters, seed);
            },
            "state"_a,
            "params"_a = std::map<std::string, double>{},
            "seed"_a = std::nullopt,
            "Apply gate to the StateVector. StateVector in args is directly updated. If the "
            "circuit contains parametric gate, you have to give real value of parameter as "
            "dict[str, float] in 2nd arg.")
        .def(
            "update_quantum_state",
            [](const Circuit<Prec>& circuit,
               StateVector<Prec, Space>& state,
               ClassicalRegister& classical_register,
               const std::map<std::string, double>& parameters,
               std::optional<std::uint64_t> seed) {
                circuit.update_quantum_state(state, classical_register, parameters, seed);
            },
            "state"_a,
            "classical_register"_a,
            "params"_a = std::map<std::string, double>{},
            "seed"_a = std::nullopt,
            "Apply gate to the StateVector with classical register and optional seed.")
        .def(
            "update_quantum_state",
            [&](const Circuit<Prec>& circuit,
                StateVector<Prec, Space>& state,
                ClassicalRegister& classical_register,
                nb::kwargs kwargs) {
                std::map<std::string, double> parameters;
                for (auto&& [key, param] : kwargs) {
                    parameters[nb::cast<std::string>(key)] = nb::cast<double>(param);
                }
                circuit.update_quantum_state(state, classical_register, parameters);
            },
            "state"_a,
            "classical_register"_a,
            "kwargs"_a,
            "Apply gate to the StateVector with classical register. If the circuit contains "
            "parametric gate, give parameter values as \"name=value\" in kwargs.")
        .def(
            "update_quantum_state",
            [](const Circuit<Prec>& circuit,
               DensityMatrix<Prec, Space>& state,
               const std::map<std::string, double>& parameters,
               std::optional<std::uint64_t> seed) {
                circuit.update_quantum_state(state, parameters, seed);
            },
            "state"_a,
            "params"_a,
            "seed"_a = std::nullopt,
            "Apply the circuit to a DensityMatrix with a parameter dictionary.")
        .def(
            "update_quantum_state",
            [](const Circuit<Prec>& circuit,
               DensityMatrix<Prec, Space>& state,
               ClassicalRegister& classical_register,
               const std::map<std::string, double>& parameters,
               std::optional<std::uint64_t> seed) {
                circuit.update_quantum_state(state, classical_register, parameters, seed);
            },
            "state"_a,
            "classical_register"_a,
            "params"_a = std::map<std::string, double>{},
            "seed"_a = std::nullopt,
            "Apply the circuit to a DensityMatrix with a classical register.")
        .def(
            "update_quantum_state",
            [&](const Circuit<Prec>& circuit,
                StateVectorBatched<Prec, Space>& states,
                nb::kwargs kwargs) {
                std::map<std::string, std::vector<double>> parameters;
                for (auto&& [key, param] : kwargs) {
                    parameters[nb::cast<std::string>(key)] = nb::cast<std::vector<double>>(param);
                }
                circuit.update_quantum_state(states, parameters);
            },
            "state"_a,
            "kwargs"_a,
            "Apply gate to the StateVectorBatched. StateVectorBatched in args is directly updated. "
            "If the circuit contains parametric gate, you have to give real value of parameter as "
            "\"name=[value1, value2, ...]\" format in kwargs.")
        .def(
            "update_quantum_state",
            [](const Circuit<Prec>& circuit,
               StateVectorBatched<Prec, Space>& states,
               const std::map<std::string, std::vector<double>>& parameters,
               std::optional<std::uint64_t> seed) {
                circuit.update_quantum_state(states, parameters, seed);
            },
            "state"_a,
            "params"_a = std::map<std::string, std::vector<double>>{},
            "seed"_a = std::nullopt,
            "Apply gate to the StateVectorBatched. StateVectorBatched in args is directly updated. "
            "If the circuit contains parametric gate, you have to give real value of parameter as "
            "dict[str, list[float]] in 2nd arg.")
        .def(
            "update_quantum_state",
            [](const Circuit<Prec>& circuit,
               StateVectorBatched<Prec, Space>& states,
               ClassicalRegisterBatched& classical_register,
               const std::map<std::string, std::vector<double>>& parameters,
               std::optional<std::uint64_t> seed) {
                circuit.update_quantum_state(states, classical_register, parameters, seed);
            },
            "state"_a,
            "classical_register"_a,
            "params"_a = std::map<std::string, std::vector<double>>{},
            "seed"_a = std::nullopt,
            "Apply gate to the StateVectorBatched with classical register and optional seed.")
        .def(
            "update_quantum_state",
            [&](const Circuit<Prec>& circuit,
                StateVectorBatched<Prec, Space>& states,
                ClassicalRegisterBatched& classical_register,
                nb::kwargs kwargs) {
                std::map<std::string, std::vector<double>> parameters;
                for (auto&& [key, param] : kwargs) {
                    parameters[nb::cast<std::string>(key)] = nb::cast<std::vector<double>>(param);
                }
                circuit.update_quantum_state(states, classical_register, parameters);
            },
            "state"_a,
            "classical_register"_a,
            "kwargs"_a,
            "Apply gate to the StateVectorBatched with classical register. If the circuit "
            "contains parametric gate, give parameter values as "
            "\"name=[value1, value2, ...]\" in kwargs.")
        .def(
            "simulate_noise",
            [](const Circuit<Prec>& circuit,
               const StateVector<Prec, Space>& initial_state,
               std::uint64_t sampling_count,
               const std::map<std::string, double>& parameters,
               std::optional<std::uint64_t> seed) {
                return circuit.template simulate_noise<Space>(
                    initial_state, sampling_count, parameters, seed);
            },
            "initial_state"_a,
            "sampling_count"_a,
            "parameters"_a = std::map<std::string, double>{},
            "seed"_a = std::nullopt,
            "Simulate noise circuit. Return all the possible states and their counts.")
        .def("compute_expectation_gradient_backprop",
             &Circuit<Prec>::template compute_expectation_gradient_backprop<Space>,
             "state"_a,
             "bistate"_a,
             "parameters"_a,
             "Low-level implementation for expectation gradient that assumes the forward state and "
             "observable-applied bistate are already prepared, and computes gradient using back "
             "propagation.")
        .def("compute_expectation_gradient",
             &Circuit<Prec>::template compute_expectation_gradient<Space>,
             "observable"_a,
             "parameters"_a,
             "Compute gradient of expectation value using back propagation. Requires "
             "deterministic unitary gates and Hermitian rotation generators.")
        .def("add_observable_rotation_gate",
             nb::overload_cast<const Operator<Prec, Space>&, double, std::int64_t>(
                 &Circuit<Prec>::template add_observable_rotation_gate<Space>),
             "observable"_a,
             "angle"_a,
             "num_repeats"_a,
             DocString()
                 .desc("Add observable rotation gate.")
                 .arg("observable", "Operator", "observable")
                 .arg("angle", "float", "angle")
                 .arg("num_repeats", "int", "repeats num")
                 .ex(DocString::Code{
                     ">>> circuit = Circuit()",
                     ">>> terms = []",
                     ">>> terms.append(PauliOperator(\"Z 0 Z 1\"))",
                     ">>> observable = Operator(terms)",
                     ">>> circuit.add_observable_rotation_gate(observable, 0.1, 100)"})
                 .build_as_google_style()
                 .c_str());
}

template <Precision Prec>
void bind_circuit_circuit_hpp(nb::module_& m) {
    using namespace nb::literals;

    auto c = nb::class_<Circuit<Prec>>(
        m,
        "Circuit",
        DocString()
            .desc("Quantum circuit representation.")
            .ex(DocString::Code(
                {">>> circuit = Circuit()", ">>> print(circuit.to_json())", "{\"gate_list\":[]}"}))
            .build_as_google_style()
            .c_str());

    c.def(nb::init<>(), "Initialize empty circuit.")
        .def("n_instructions",
             &Circuit<Prec>::n_instructions,
             DocString()
                 .desc("Count top-level instructions, counting each block once.")
                 .ret("int", "Number of instructions.")
                 .ex(DocString::Code{">>> circuit = Circuit()",
                                     ">>> circuit.add_subcircuit(Circuit())",
                                     ">>> circuit.n_instructions()",
                                     "1"})
                 .build_as_google_style()
                 .c_str())
        .def(
            "get_instruction_at",
            [](const Circuit<Prec>& circuit, std::uint64_t index) {
                const auto& instruction = circuit.get_instruction_at(index);
                return std::make_tuple(
                    instruction.operation, instruction.condition, instruction.else_circuit);
            },
            "index"_a,
            DocString()
                .desc("Inspect one top-level instruction.")
                .arg("index", "int", "Zero-based instruction index.")
                .ret("tuple",
                     "A gate, (parametric gate, key) pair or circuit, followed by the optional "
                     "condition and optional else circuit.")
                .ex(DocString::Code{
                    ">>> circuit = Circuit()",
                    ">>> circuit.add_subcircuit(Circuit())",
                    ">>> block, condition, otherwise = circuit.get_instruction_at(0)",
                    ">>> block.n_instructions(), condition, otherwise",
                    "(0, None, None)"})
                .build_as_google_style()
                .c_str())
        .def(
            "gate_list",
            &Circuit<Prec>::gate_list,
            DocString()
                .desc("List gates in a flat circuit. For nested circuits use get_instruction_at().")
                .ret("list", "List of gates.")
                .ex(DocString::Code{">>> circuit = Circuit()",
                                    ">>> circuit.add_gate(gate.X(0))",
                                    ">>> len(circuit.gate_list())",
                                    "1"})
                .build_as_google_style()
                .c_str())
        .def("n_gates",
             &Circuit<Prec>::n_gates,
             DocString()
                 .desc("Count top-level instructions, including one per nested block.")
                 .ret("int", "Property of `n_gates`.")
                 .ex(DocString::Code{">>> circuit = Circuit()",
                                     ">>> circuit.add_gate(gate.X(0))",
                                     ">>> circuit.add_gate(gate.CX(0, 1))",
                                     ">>> print(circuit.n_gates())",
                                     "2"})
                 .build_as_google_style()
                 .c_str())
        .def("key_set",
             &Circuit<Prec>::key_set,
             DocString()
                 .desc("Get set of keys of parameters.")
                 .ret("set[str]", "Set of keys.")
                 .ex(DocString::Code{">>> circuit = Circuit()",
                                     ">>> circuit.add_param_gate(gate.ParamRX(0, 0.0), \"theta\")",
                                     ">>> circuit.add_param_gate(gate.ParamRY(1, 2.0), \"phi\")",
                                     ">>> print(sorted(circuit.key_set()))",
                                     "[\'phi\', \'theta\']"})
                 .build_as_google_style()
                 .c_str())
        .def("get_gate_at",
             &Circuit<Prec>::get_gate_at,
             "index"_a,
             DocString()
                 .desc("Get the gate at a top-level index. Raises for a nested block.")
                 .arg("index", "int", "Index of gate")
                 .ret("Gate", "Gate at i-th index")
                 .ex(DocString::Code{">>> circuit = Circuit()",
                                     ">>> circuit.add_gate(gate.X(0))",
                                     ">>> print(circuit.get_gate_at(0))",
                                     "Gate Type: X",
                                     "  Target Qubits: {0}",
                                     "  Control Qubits: {}",
                                     "  Control Value: {}"})
                 .build_as_google_style()
                 .c_str())
        .def("get_param_key_at",
             &Circuit<Prec>::get_param_key_at,
             "index"_a,
             DocString()
                 .desc("Get parameter key of i-th gate. If it is not parametric, return None.")
                 .arg("index", "int", "Index of gate")
                 .ret("str | None", "Parameter key")
                 .ex(DocString::Code{">>> circuit = Circuit()",
                                     ">>> circuit.add_param_gate(gate.ParamRX(0, 0.0), \"theta\")",
                                     ">>> circuit.add_gate(gate.X(1))",
                                     ">>> circuit.get_param_key_at(0)",
                                     "\'theta\'",
                                     ">>> circuit.get_param_key_at(1) is None",
                                     "True"})
                 .build_as_google_style()
                 .c_str())
        .def("get_classical_condition_at",
             &Circuit<Prec>::get_classical_condition_at,
             "index"_a,
             DocString()
                 .desc("Get classical register condition.")
                 .arg("index", "int", "index of classical register")
                 .ret("Callable[[ClassicalRegister], bool] | None",
                      "Classical condition callable, or None if absent")
                 .build_as_google_style()
                 .c_str())
        .def("calculate_depth",
             &Circuit<Prec>::calculate_depth,
             DocString()
                 .desc("Compute gate depth using the deeper branch on each qubit.")
                 .ret("int", "Depth of circuit")
                 .ex(DocString::Code{">>> circuit = Circuit()",
                                     ">>> circuit.add_gate(gate.X(0))",
                                     ">>> circuit.add_gate(gate.Y(1))",
                                     ">>> circuit.add_gate(gate.CX(0, 1))",
                                     ">>> print(circuit.calculate_depth())",
                                     "2"})
                 .build_as_google_style()
                 .c_str())
        .def("add_gate",
             nb::overload_cast<const Gate<Prec>&>(&Circuit<Prec>::add_gate),
             "gate"_a,
             DocString()
                 .desc("Add gate to circuit.")
                 .arg("gate", "Gate", "Gate to add")
                 .ex(DocString::Code{">>> circuit = Circuit()", ">>> circuit.add_gate(gate.X(0))"})
                 .build_as_google_style()
                 .c_str())
        .def("add_conditional_gate",
             nb::overload_cast<const Gate<Prec>&, ClassicalCondition>(
                 &Circuit<Prec>::add_conditional_gate),
             "gate"_a,
             "condition"_a,
             "Add gate with a user-defined classical condition.")
        .def("add_conditional_gate",
             nb::overload_cast<const Gate<Prec>&, std::uint64_t, bool>(
                 &Circuit<Prec>::add_conditional_gate),
             "gate"_a,
             "classical_bit_index"_a,
             "expected_value"_a,
             "Add gate with a condition on a classical bit.")
        .def("add_param_gate",
             nb::overload_cast<const ParamGate<Prec>&, std::string_view>(
                 &Circuit<Prec>::add_param_gate),
             "param_gate"_a,
             "param_key"_a,
             DocString()
                 .desc("Add parametric gate with specifying key. Given param_gate is copied.")
                 .arg("param_gate", "ParamGate", "Parametric gate to add")
                 .arg("param_key", "str", "Parameter key")
                 .ex(DocString::Code{">>> circuit = Circuit()",
                                     ">>> circuit.add_param_gate(gate.ParamRX(0, 0.0), \"theta\")"})
                 .build_as_google_style()
                 .c_str())
        .def("add_conditional_param_gate",
             nb::overload_cast<const ParamGate<Prec>&, std::string_view, ClassicalCondition>(
                 &Circuit<Prec>::add_conditional_param_gate),
             "param_gate"_a,
             "param_key"_a,
             "condition"_a,
             "Add parametric gate with a user-defined classical condition.")
        .def("add_conditional_param_gate",
             nb::overload_cast<const ParamGate<Prec>&, std::string_view, std::uint64_t, bool>(
                 &Circuit<Prec>::add_conditional_param_gate),
             "param_gate"_a,
             "param_key"_a,
             "classical_bit_index"_a,
             "expected_value"_a,
             "Add parametric gate with a condition on a classical bit.")
        .def(
            "add_subcircuit",
            &Circuit<Prec>::add_subcircuit,
            "circuit"_a,
            DocString()
                .desc("Append one snapshot. Later edits to the child leave the snapshot unchanged.")
                .arg("circuit", "Circuit", "Circuit to append.")
                .ex(DocString::Code{">>> child = Circuit()",
                                    ">>> child.add_gate(gate.X(0))",
                                    ">>> circuit = Circuit()",
                                    ">>> circuit.add_subcircuit(child)"})
                .build_as_google_style()
                .c_str())
        .def("add_conditional_circuit",
             nb::overload_cast<const Circuit<Prec>&, ClassicalCondition>(
                 &Circuit<Prec>::add_conditional_circuit),
             "then_circuit"_a,
             "condition"_a,
             DocString()
                 .desc("Evaluate the condition once per state on block entry.")
                 .arg("then_circuit", "Circuit", "Snapshot to run when the condition holds.")
                 .arg("condition",
                      "Callable[[ClassicalRegister], bool]",
                      "Pure predicate on the classical register.")
                 .ex(DocString::Code{
                     ">>> child = Circuit()",
                     ">>> child.add_gate(gate.X(0))",
                     ">>> circuit = Circuit()",
                     ">>> circuit.add_conditional_circuit(child, lambda reg: reg[0])"})
                 .build_as_google_style()
                 .c_str())
        .def("add_conditional_circuit",
             nb::overload_cast<const Circuit<Prec>&, std::uint64_t, bool>(
                 &Circuit<Prec>::add_conditional_circuit),
             "then_circuit"_a,
             "classical_bit_index"_a,
             "expected_value"_a,
             DocString()
                 .desc("Evaluate the condition once per state on block entry.")
                 .arg("then_circuit", "Circuit", "Snapshot to run when the condition holds.")
                 .arg("classical_bit_index", "int", "Classical bit to read.")
                 .arg("expected_value", "bool", "Bit value that selects the then branch.")
                 .ex(DocString::Code{">>> child = Circuit()",
                                     ">>> child.add_gate(gate.X(0))",
                                     ">>> circuit = Circuit()",
                                     ">>> circuit.add_conditional_circuit(child, 0, True)"})
                 .build_as_google_style()
                 .c_str())
        .def("add_conditional_circuit",
             nb::overload_cast<const Circuit<Prec>&, const Circuit<Prec>&, ClassicalCondition>(
                 &Circuit<Prec>::add_conditional_circuit),
             "then_circuit"_a,
             "else_circuit"_a,
             "condition"_a,
             DocString()
                 .desc("Evaluate the condition once per state on block entry.")
                 .arg("then_circuit", "Circuit", "Snapshot to run when the condition holds.")
                 .arg("else_circuit", "Circuit", "Snapshot to run otherwise.")
                 .arg("condition",
                      "Callable[[ClassicalRegister], bool]",
                      "Pure predicate on the classical register.")
                 .ex(DocString::Code{
                     ">>> child = Circuit()",
                     ">>> child.add_gate(gate.X(0))",
                     ">>> circuit = Circuit()",
                     ">>> circuit.add_conditional_circuit(child, Circuit(), lambda reg: reg[0])"})
                 .build_as_google_style()
                 .c_str())
        .def("add_conditional_circuit",
             nb::overload_cast<const Circuit<Prec>&, const Circuit<Prec>&, std::uint64_t, bool>(
                 &Circuit<Prec>::add_conditional_circuit),
             "then_circuit"_a,
             "else_circuit"_a,
             "classical_bit_index"_a,
             "expected_value"_a,
             DocString()
                 .desc("Evaluate the condition once per state on block entry.")
                 .arg("then_circuit", "Circuit", "Snapshot to run when the condition holds.")
                 .arg("else_circuit", "Circuit", "Snapshot to run otherwise.")
                 .arg("classical_bit_index", "int", "Classical bit to read.")
                 .arg("expected_value", "bool", "Bit value that selects the then branch.")
                 .ex(DocString::Code{
                     ">>> child = Circuit()",
                     ">>> child.add_gate(gate.X(0))",
                     ">>> circuit = Circuit()",
                     ">>> circuit.add_conditional_circuit(child, Circuit(), 0, True)"})
                 .build_as_google_style()
                 .c_str())
        .def("add_circuit",
             nb::overload_cast<const Circuit<Prec>&>(&Circuit<Prec>::add_circuit),
             "other"_a,
             DocString()
                 .desc("Append the top-level instructions of the given circuit.")
                 .arg("other", "Circuit", "Circuit to add")
                 .ex(DocString::Code{">>> circuit = Circuit()",
                                     ">>> circuit.add_gate(gate.X(0))",
                                     ">>> circuit2 = Circuit()",
                                     ">>> circuit2.add_gate(gate.Y(1))",
                                     ">>> circuit.add_circuit(circuit2)",
                                     ">>> circuit.n_gates()",
                                     "2"})
                 .build_as_google_style()
                 .c_str())
        .def("copy",
             &Circuit<Prec>::copy,
             "Return an independent circuit snapshot in constant time.")
        .def(
            "optimize",
            [](Circuit<Prec>& circuit, std::uint64_t max_block_size, const std::string& space) {
                if (space == "default") {
                    circuit.template optimize<ExecutionSpace::Default>(max_block_size);
                } else if (space == "host") {
                    circuit.template optimize<ExecutionSpace::Host>(max_block_size);
                } else if (space == "host_serial") {
                    circuit.template optimize<ExecutionSpace::HostSerial>(max_block_size);
                } else {
                    throw std::invalid_argument("Unsupported execution space: " + space);
                }
            },
            "max_block_size"_a = 3,
            nb::kw_only(),
            "space"_a = "default",
            "Merge neighboring gates, limiting matrix blocks to max_block_size qubits. "
            "Choose space to match the state that will execute the optimized circuit: "
            "'default', 'host', or 'host_serial'.")
        .def("get_inverse",
             &Circuit<Prec>::get_inverse,
             "Reverse the circuit and invert each branch under its original condition. "
             "Measurements have no inverse.")
        .def(
            "to_json",
            [](const Circuit<Prec>& circuit) { return Json(circuit).dump(); },
            "Information as json style.")
        .def(
            "load_json",
            [](Circuit<Prec>& circuit, const std::string& str) {
                circuit = nlohmann::json::parse(str);
            },
            "json_str"_a,
            "Read an object from the JSON representation of the circuit.");

    register_circuit_update_quantum_state<Prec>(c);
    register_circuit_space_bindings<Prec, ExecutionSpace::Host>(c);
    register_circuit_space_bindings<Prec, ExecutionSpace::HostSerial>(c);
#ifdef SCALUQ_USE_DEVICE
    register_circuit_space_bindings<Prec, ExecutionSpace::Default>(c);
#endif  // SCALUQ_USE_DEVICE
}
}  // namespace internal
#endif
}  // namespace scaluq
