#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <functional>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <variant>

#include "../classical_register/classical_register.hpp"
#include "../classical_register/classical_register_batched.hpp"
#include "../gate/gate.hpp"
#include "../gate/gate_factory.hpp"
#include "../gate/param_gate.hpp"
#include "../operator/operator.hpp"
#include "../types.hpp"
#include "../util/random.hpp"

namespace scaluq {

using ClassicalCondition = std::function<bool(const ClassicalRegister&)>;

template <Precision Prec>
class Circuit {
public:
    using GateWithKey = std::variant<Gate<Prec>, std::pair<ParamGate<Prec>, std::string>>;
    Circuit() = default;

    [[nodiscard]] inline const std::vector<GateWithKey>& gate_list() const { return _gate_list; }
    [[nodiscard]] inline std::uint64_t n_gates() const { return _gate_list.size(); }
    [[nodiscard]] std::set<std::string> key_set() const;
    [[nodiscard]] inline const GateWithKey& get_gate_at(std::uint64_t idx) const {
        if (idx >= _gate_list.size()) {
            throw std::runtime_error("Circuit::get_gate_at(std::uint64_t): index out of bounds");
        }
        return _gate_list[idx];
    }
    [[nodiscard]] inline std::optional<std::string> get_param_key_at(std::uint64_t idx) const {
        if (idx >= _gate_list.size()) {
            throw std::runtime_error(
                "Circuit::get_parameter_key(std::uint64_t): index out of bounds");
        }
        const auto& gate = _gate_list[idx];
        if (gate.index() == 0) return std::nullopt;
        return std::get<1>(gate).second;
    }
    [[nodiscard]] inline std::optional<ClassicalCondition> get_classical_condition_at(
        std::uint64_t idx) const {
        if (idx >= _gate_list.size()) {
            throw std::runtime_error(
                "Circuit::get_classical_condition_at(std::uint64_t): index out of bounds");
        }
        return _classical_conditions[idx];
    }

    [[nodiscard]] std::uint64_t calculate_depth() const;

    void add_gate(const Gate<Prec>& gate) {
        _gate_list.push_back(gate);
        _classical_conditions.push_back(std::nullopt);
    }
    void add_param_gate(const ParamGate<Prec>& param_gate, std::string_view parameter_key) {
        _gate_list.push_back(std::make_pair(param_gate, std::string(parameter_key)));
        _classical_conditions.push_back(std::nullopt);
    }
    void add_conditional_gate(const Gate<Prec>& gate, ClassicalCondition condition) {
        add_gate(gate);
        _classical_conditions.back() = std::move(condition);
    }
    void add_conditional_gate(const Gate<Prec>& gate,
                              std::uint64_t classical_bit_index,
                              bool expected_value) {
        add_conditional_gate(gate,
                             [classical_bit_index, expected_value](const ClassicalRegister& reg) {
                                 return reg[classical_bit_index] == expected_value;
                             });
    }
    void add_conditional_param_gate(const ParamGate<Prec>& param_gate,
                                    std::string_view parameter_key,
                                    ClassicalCondition condition) {
        add_param_gate(param_gate, parameter_key);
        _classical_conditions.back() = std::move(condition);
    }
    void add_conditional_param_gate(const ParamGate<Prec>& param_gate,
                                    std::string_view parameter_key,
                                    std::uint64_t classical_bit_index,
                                    bool expected_value) {
        add_conditional_param_gate(
            param_gate,
            parameter_key,
            [classical_bit_index, expected_value](const ClassicalRegister& reg) {
                return reg[classical_bit_index] == expected_value;
            });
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
    // The circuit is consumed by moving its elements individually.
    // NOLINTNEXTLINE(cppcoreguidelines-rvalue-reference-param-not-moved)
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

    Circuit copy() const;

    Circuit get_inverse() const;

    template <ExecutionSpace Space>
    void optimize(std::uint64_t max_block_size = 3);

    friend void to_json(Json& j, const Circuit& circuit) {
        j = Json{{"gate_list", Json::array()}};
        for (std::uint64_t idx = 0; idx < circuit.gate_list().size(); ++idx) {
            if (circuit._classical_conditions[idx].has_value()) {
                throw std::runtime_error(
                    "Circuit::to_json: classically controlled instructions cannot be serialized.");
            }
            const auto& gate = circuit.gate_list()[idx];
            if (gate.index() == 0)
                j["gate_list"].emplace_back(Json{{"gate", std::get<0>(gate)}});
            else
                j["gate_list"].emplace_back(
                    Json{{"gate", std::get<1>(gate).first}, {"key", std::get<1>(gate).second}});
        }
    }

    friend void from_json(const Json& j, Circuit& circuit) {
        circuit = Circuit();
        const Json& tmp_list = j.at("gate_list");
        for (const Json& gate_with_key : tmp_list) {
            if (gate_with_key.contains("key")) {
                circuit.add_param_gate(gate_with_key.at("gate").get<ParamGate<Prec>>(),
                                       gate_with_key.at("key").get<std::string>());
            } else {
                circuit.add_gate(gate_with_key.at("gate").get<Gate<Prec>>());
            }
        }
    }

    /**
     * @brief サンプリングされうるすべてのパターンに対して，それぞれが何回選ばれたかを返す
     */
    template <ExecutionSpace Space>
    std::vector<std::pair<StateVector<Prec, Space>, std::int64_t>> simulate_noise(
        const StateVector<Prec, Space>& initial_state,
        std::uint64_t sampling_count,
        const std::map<std::string, double>& parameters = {},
        std::optional<std::uint64_t> seed = std::nullopt) const;

    template <ExecutionSpace Space>
    struct BatchedNoiseResult {
        StateVectorBatched<Prec, Space> states;
        std::vector<std::uint64_t> input_indices;
        std::vector<std::uint64_t> counts;
    };

    /**
     * @brief Simulate noise for each input row and return the selected states in one batch.
     * Each output row has its original input index and shot count at the same position
     * in the corresponding vectors. The shot count is per input, as are the parameter
     * values. With a supplied seed, input row i uses seed + i. Zero shots return an empty batch.
     */
    template <ExecutionSpace Space>
    BatchedNoiseResult<Space> simulate_noise(
        const StateVectorBatched<Prec, Space>& initial_states,
        std::uint64_t sampling_count,
        const std::map<std::string, std::vector<double>>& parameters = {},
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
    std::vector<GateWithKey> _gate_list;
    std::vector<std::optional<ClassicalCondition>> _classical_conditions;

    [[nodiscard]] std::uint64_t required_n_qubits() const;
    [[nodiscard]] bool has_classical_instructions() const;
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
        "params"_a = std::monostate{},
        "classical_register"_a = nb::none(),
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
        .def(
            "simulate_noise",
            [](const Circuit<Prec>& circuit,
               const StateVectorBatched<Prec, Space>& initial_states,
               std::uint64_t sampling_count,
               const std::map<std::string, std::vector<double>>& parameters,
               std::optional<std::uint64_t> seed) {
                auto [states, input_indices, counts] = circuit.template simulate_noise<Space>(
                    initial_states, sampling_count, parameters, seed);
                return std::make_tuple(
                    std::move(states), std::move(input_indices), std::move(counts));
            },
            "initial_states"_a,
            "sampling_count"_a,
            "parameters"_a = std::map<std::string, std::vector<double>>{},
            "seed"_a = std::nullopt,
            "Simulate noise for each input row. Return the packed states, original input indices, "
            "and shot counts in matching row order. The shot count and parameters are per input "
            "row. With a supplied seed, row i uses seed + i. Zero shots return an empty batch.")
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
        .def("gate_list",
             &Circuit<Prec>::gate_list,
             DocString()
                 .desc("Get property of `gate_list`.")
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
                 .desc("Get property of `n_gates`.")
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
                 .desc("Get reference of i-th gate.")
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
                 .desc("Get depth of circuit.")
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
        .def("add_circuit",
             nb::overload_cast<const Circuit<Prec>&>(&Circuit<Prec>::add_circuit),
             "other"_a,
             DocString()
                 .desc("Add all gates in specified circuit. Given gates are copied.")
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
             "Copy circuit. Returns a new circuit instance with all gates copied by reference.")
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
             "Get inverse of circuit. All the gates are newly created.")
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
