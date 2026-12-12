#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <scaluq/circuit/circuit.hpp>
#include <scaluq/gate/gate_factory.hpp>
#include <scaluq/gate/param_gate_factory.hpp>

#include "../test_environment.hpp"
#include "../util/util.hpp"

using namespace scaluq;

template <typename T>
class ParamCircuitTest : public FixtureBase<T> {};
TYPED_TEST_SUITE(ParamCircuitTest, TestTypes, NameGenerator);

template <Precision Prec, ExecutionSpace Space>
void param_circuit_test() {
    std::uint64_t n_qubits = 5;
    Random random;
    for ([[maybe_unused]] std::uint64_t repeat : std::views::iota(0, 10)) {
        Circuit<Prec> circuit;
        Circuit<Prec> pcircuit;
        constexpr std::uint64_t nparams = 5;
        std::array<std::string, nparams> pkeys = {};
        for (std::uint64_t pidx : std::views::iota(std::uint64_t{0}, nparams))
            pkeys[pidx] = "p" + std::to_string(pidx);
        std::array<double, nparams> params = {};
        for (std::uint64_t pidx : std::views::iota(std::uint64_t{0}, nparams))
            params[pidx] = random.uniform() * std::numbers::pi * 2;
        std::map<std::string, double> pmap;
        for (std::uint64_t pidx : std::views::iota(std::uint64_t{0}, nparams))
            pmap[pkeys[pidx]] = params[pidx];
        auto add_random_rotation_or_cnot = [&] {
            if (random.int32() & 1) {
                std::uint64_t param_gate_kind = random.int32() % 4;
                double coef = random.uniform() * 2 - 1;
                std::uint64_t pidx = random.int32() % nparams;
                if (param_gate_kind == 0) {
                    std::uint64_t target = random.int32() % n_qubits;
                    circuit.add_gate(gate::RX<Prec>(target, coef * params[pidx]));
                    pcircuit.add_param_gate(gate::ParamRX<Prec>(target, coef), pkeys[pidx]);
                } else if (param_gate_kind == 1) {
                    std::uint64_t target = random.int32() % n_qubits;
                    circuit.add_gate(gate::RY<Prec>(target, coef * params[pidx]));
                    pcircuit.add_param_gate(gate::ParamRY<Prec>(target, coef), pkeys[pidx]);
                } else if (param_gate_kind == 2) {
                    std::uint64_t target = random.int32() % n_qubits;
                    circuit.add_gate(gate::RZ<Prec>(target, coef * params[pidx]));
                    pcircuit.add_param_gate(gate::ParamRZ<Prec>(target, coef), pkeys[pidx]);
                } else {
                    std::vector<std::uint64_t> target_vec, pauli_id_vec;
                    for (std::uint64_t target = 0; target < n_qubits; target++) {
                        target_vec.emplace_back(target);
                        pauli_id_vec.emplace_back(random.int64() % 4);
                    }
                    PauliOperator<Prec> pauli(target_vec, pauli_id_vec, 1.0);
                    circuit.add_gate(gate::PauliRotation<Prec>(pauli, coef * params[pidx]));
                    pcircuit.add_param_gate(gate::ParamPauliRotation<Prec>(pauli, coef),
                                            pkeys[pidx]);
                }
            } else {
                std::uint64_t control = random.int32() % n_qubits;
                std::uint64_t target = random.int32() % (n_qubits - 1);
                if (target == control) target = n_qubits - 1;
                circuit.add_gate(gate::CX<Prec>(control, target));
                pcircuit.add_gate(gate::CX<Prec>(control, target));
            }
        };
        for ([[maybe_unused]] std::uint64_t _ : std::views::iota(0ULL, 20ULL)) {
            add_random_rotation_or_cnot();
        }
        StateVector state = StateVector<Prec, Space>::Haar_random_state(n_qubits);
        StateVector state_cp = state.copy();
        auto amplitudes_base = state.get_amplitudes();
        circuit.update_quantum_state(state);
        pcircuit.update_quantum_state(state_cp, pmap);
        auto amplitudes = state.get_amplitudes();
        auto amplitudes_cp = state_cp.get_amplitudes();
        for (std::uint64_t idx : std::views::iota(std::uint64_t{0}, 1ULL << n_qubits)) {
            check_near<Prec>(amplitudes[idx], amplitudes_cp[idx]);
        }
        auto icircuit = circuit.get_inverse();
        auto ipcircuit = pcircuit.get_inverse();
        icircuit.update_quantum_state(state);
        ipcircuit.update_quantum_state(state_cp, pmap);
        amplitudes = state.get_amplitudes();
        amplitudes_cp = state_cp.get_amplitudes();
        for (std::uint64_t idx : std::views::iota(std::uint64_t{0}, 1ULL << n_qubits)) {
            check_near<Prec>(amplitudes[idx], amplitudes_base[idx]);
            check_near<Prec>(amplitudes_cp[idx], amplitudes_base[idx]);
        }
    }
}

TYPED_TEST(ParamCircuitTest, ApplyParamCircuit) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    param_circuit_test<Prec, Space>();
}

template <Precision Prec, ExecutionSpace Space>
void param_circuit_batched_test() {
    std::uint64_t n_qubits = 5;
    constexpr std::uint64_t batch_size = 2;
    constexpr std::uint64_t n_params = 5;
    Random random;
    for ([[maybe_unused]] std::uint64_t repeat : std::views::iota(0, 10)) {
        std::array<Circuit<Prec>, batch_size> circuits;
        Circuit<Prec> pcircuit;
        std::vector<std::string> pkeys(n_params);
        for (std::uint64_t pidx : std::views::iota(std::uint64_t{0}, n_params))
            pkeys[pidx] = "p" + std::to_string(pidx);
        std::array<std::vector<double>, batch_size> params;
        std::map<std::string, std::vector<double>> batched_pmap;
        for (std::uint64_t b = 0; b < batch_size; ++b) {
            params[b].resize(n_params);
            for (std::uint64_t pidx : std::views::iota(std::uint64_t{0}, n_params)) {
                params[b][pidx] = random.uniform() * std::numbers::pi * 2;
                batched_pmap[pkeys[pidx]].push_back(params[b][pidx]);
            }
        }
        auto add_random_rotation_or_cnot = [&] {
            if (random.int32() & 1) {
                std::uint64_t param_gate_kind = random.int32() % 4;
                double coef = random.uniform() * 2 - 1;
                std::uint64_t pidx = random.int32() % n_params;
                if (param_gate_kind == 0) {
                    std::uint64_t target = random.int32() % n_qubits;
                    for (std::uint64_t b = 0; b < batch_size; ++b)
                        circuits[b].add_gate(gate::RX<Prec>(target, coef * params[b][pidx]));
                    pcircuit.add_param_gate(gate::ParamRX<Prec>(target, coef), pkeys[pidx]);
                } else if (param_gate_kind == 1) {
                    std::uint64_t target = random.int32() % n_qubits;
                    for (std::uint64_t b = 0; b < batch_size; ++b)
                        circuits[b].add_gate(gate::RY<Prec>(target, coef * params[b][pidx]));
                    pcircuit.add_param_gate(gate::ParamRY<Prec>(target, coef), pkeys[pidx]);
                } else if (param_gate_kind == 2) {
                    std::uint64_t target = random.int32() % n_qubits;
                    for (std::uint64_t b = 0; b < batch_size; ++b)
                        circuits[b].add_gate(gate::RZ<Prec>(target, coef * params[b][pidx]));
                    pcircuit.add_param_gate(gate::ParamRZ<Prec>(target, coef), pkeys[pidx]);
                } else {
                    std::vector<std::uint64_t> target_vec, pauli_id_vec;
                    for (std::uint64_t target = 0; target < n_qubits; target++) {
                        target_vec.emplace_back(target);
                        pauli_id_vec.emplace_back(random.int64() % 4);
                    }
                    PauliOperator<Prec> pauli(target_vec, pauli_id_vec, 1.0);
                    for (std::uint64_t b = 0; b < batch_size; ++b)
                        circuits[b].add_gate(
                            gate::PauliRotation<Prec>(pauli, coef * params[b][pidx]));
                    pcircuit.add_param_gate(gate::ParamPauliRotation<Prec>(pauli, coef),
                                            pkeys[pidx]);
                }
            } else {
                std::uint64_t control = random.int32() % n_qubits;
                std::uint64_t target = random.int32() % (n_qubits - 1);
                if (target == control) target = n_qubits - 1;
                for (auto& circuit : circuits) circuit.add_gate(gate::CX<Prec>(control, target));
                pcircuit.add_gate(gate::CX<Prec>(control, target));
            }
        };
        for ([[maybe_unused]] std::uint64_t _ : std::views::iota(0ULL, 20ULL)) {
            add_random_rotation_or_cnot();
        }
        auto states =
            StateVectorBatched<Prec, Space>::Haar_random_state(batch_size, n_qubits, false);
        auto states_base = states.copy();
        pcircuit.update_quantum_state(states, batched_pmap);
        auto amplitudes_batched = states.get_amplitudes();
        auto ipcircuit = pcircuit.get_inverse();
        ipcircuit.update_quantum_state(states, batched_pmap);
        auto amplitudes_batched_inverse = states.get_amplitudes();
        for (std::uint64_t b = 0; b < batch_size; ++b) {
            StateVector state = states_base.get_state_vector_at(b);
            auto amplitudes_base = state.get_amplitudes();
            circuits[b].update_quantum_state(state);
            auto amplitudes = state.get_amplitudes();
            for (std::uint64_t idx : std::views::iota(std::uint64_t{0}, 1ULL << n_qubits)) {
                check_near<Prec>(amplitudes[idx], amplitudes_batched[b][idx]);
            }
            auto icircuit = circuits[b].get_inverse();
            icircuit.update_quantum_state(state);
            amplitudes = state.get_amplitudes();
            for (std::uint64_t idx : std::views::iota(std::uint64_t{0}, 1ULL << n_qubits)) {
                check_near<Prec>(amplitudes[idx], amplitudes_base[idx]);
                check_near<Prec>(amplitudes_batched_inverse[b][idx], amplitudes_base[idx]);
            }
        }
    }
}

TYPED_TEST(ParamCircuitTest, ApplyParamCircuitBatched) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    param_circuit_batched_test<Prec, Space>();
}

TYPED_TEST(ParamCircuitTest, ApplyBatchedRotationsAcrossTiles) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    constexpr std::uint64_t n_qubits = 12;  // Two 1024-item tiles per row.
    const std::vector<double> angles{-1.25, 0.75};
    StateVectorBatched<Prec, Space> initial_states(angles.size(), n_qubits);
    const double amplitude = 1. / std::sqrt(initial_states.dim());
    initial_states.load({
        std::vector<StdComplex>(initial_states.dim(), StdComplex{amplitude, 0.}),
        std::vector<StdComplex>(initial_states.dim(), StdComplex{0., amplitude}),
    });
    const PauliOperator<Prec> pauli("X 2 Y 7 Z 11");
    const std::pair<const char*, ParamGate<Prec>> rotations[] = {
        {"RX", gate::ParamRX<Prec>(0)},
        {"RY", gate::ParamRY<Prec>(5)},
        {"RZ", gate::ParamRZ<Prec>(11)},
        {"PauliRotation", gate::ParamPauliRotation<Prec>(pauli)},
    };
    constexpr double tolerance = std::min(eps<Prec>, 5e-4);

    for (const auto& [name, rotation] : rotations) {
        SCOPED_TRACE(name);
        auto states = initial_states.copy();
        rotation->update_quantum_state(states, angles);
        const auto actual = states.get_amplitudes();
        for (std::uint64_t row = 0; row < states.batch_size(); ++row) {
            SCOPED_TRACE(row);
            auto state = initial_states.get_state_vector_at(row);
            rotation->update_quantum_state(state, angles[row]);
            const auto expected = state.get_amplitudes();
            for (std::uint64_t index = 0; index < state.dim(); ++index) {
                EXPECT_LE(std::abs(actual[row][index] - expected[index]), tolerance)
                    << "basis " << index;
            }
        }
    }
}

TYPED_TEST(ParamCircuitTest, InsufficientParameterGiven) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    {
        Circuit<Prec> circuit;
        circuit.add_param_gate(gate::ParamRX<Prec>(0), "0");
        circuit.add_param_gate(gate::ParamRX<Prec>(0), "1");
        circuit.add_param_gate(gate::ParamRX<Prec>(0), "0");
        StateVector<Prec, Space> state(1);
        ASSERT_NO_THROW(circuit.update_quantum_state(state, {{"0", 0}, {"1", 0}}));
        ASSERT_NO_THROW(circuit.update_quantum_state(state, {{"0", 0}, {"1", 0}, {"2", 0}}));
        ASSERT_THROW(circuit.update_quantum_state(state), std::runtime_error);
        ASSERT_THROW(circuit.update_quantum_state(state, {}), std::runtime_error);
        ASSERT_THROW(circuit.update_quantum_state(state, {{"0", 0}}), std::runtime_error);
        ASSERT_THROW(circuit.update_quantum_state(state, {{"0", 0}, {"2", 0}}), std::runtime_error);
    }
}

TYPED_TEST(ParamCircuitTest, AddConditionalParamGate) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;

    Circuit<Prec> circuit;
    circuit.add_gate(gate::Measurement<Prec>(0, 0, true));                      // must be reg[0]=0
    circuit.add_conditional_param_gate(gate::ParamRX<Prec>(0), "theta", 0, 0);  // must be |01>
    circuit.add_conditional_param_gate(gate::ParamRX<Prec>(1), "theta", 0, 1);  // must not be |10>

    StateVector<Prec, Space> state(2);
    ClassicalRegister classical_register(1);
    circuit.update_quantum_state(state, classical_register, {{"theta", std::numbers::pi}}, 0);
    EXPECT_FALSE(classical_register[0]);

    const auto amplitudes = state.get_amplitudes();
    check_near<Prec>(amplitudes[0], StdComplex{0.0, 0.0});
    check_near<Prec>(amplitudes[1], StdComplex{0.0, -1.});
    check_near<Prec>(amplitudes[2], StdComplex{0.0, 0.0});
    check_near<Prec>(amplitudes[3], StdComplex{0.0, 0.0});
}

TYPED_TEST(ParamCircuitTest, UpdateQuantumStateExecutesConditionalParametricGate) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;

    Circuit<Prec> circuit;
    circuit.add_gate(gate::X<Prec>(0));
    circuit.add_gate(gate::Measurement<Prec>(0, 0));
    circuit.add_conditional_param_gate(gate::ParamRX<Prec>(1), "theta", 0, true);

    StateVector<Prec, Space> state(2);
    ClassicalRegister classical_register(1);
    circuit.update_quantum_state(state, classical_register, {{"theta", std::numbers::pi}}, 0);

    EXPECT_TRUE(classical_register[0]);
    const auto amplitudes = state.get_amplitudes();
    check_near<Prec>(amplitudes[0], StdComplex(0., 0.));
    check_near<Prec>(amplitudes[1], StdComplex(0., 0.));
    check_near<Prec>(amplitudes[2], StdComplex(0., 0.));
    check_near<Prec>(amplitudes[3], StdComplex(0., -1.));
}
