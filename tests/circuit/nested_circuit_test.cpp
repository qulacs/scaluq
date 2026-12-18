#include <gtest/gtest.h>

#include <array>
#include <limits>
#include <numbers>
#include <scaluq/circuit/circuit.hpp>
#include <scaluq/gate/param_gate_factory.hpp>

#include "../test_environment.hpp"

using namespace scaluq;

template <typename T>
class NestedCircuitTest : public FixtureBase<T> {};
TYPED_TEST_SUITE(NestedCircuitTest, TestTypes, NameGenerator);

TYPED_TEST(NestedCircuitTest, SnapshotsAndConcatenation) {
    constexpr auto Prec = TestFixture::Prec;
    constexpr auto Space = TestFixture::Space;
    Circuit<Prec> child, parent;
    child.add_gate(gate::X<Prec>(0));
    parent.add_subcircuit(child);
    auto copy = parent.copy();
    EXPECT_EQ(&copy.instructions(), &parent.instructions());
    parent.add_gate(gate::X<Prec>(1));
    child.add_gate(gate::X<Prec>(2));
    EXPECT_EQ(copy.n_instructions(), 1);
    EXPECT_EQ(child.n_instructions(), 2);
    EXPECT_THROW((void)parent.gate_list(), std::runtime_error);
    EXPECT_THROW((void)parent.get_gate_at(0), std::runtime_error);
    StateVector<Prec, Space> state(2);
    parent.update_quantum_state(state);
    EXPECT_EQ(state.get_amplitude_at(3), StdComplex(1));
    copy.update_quantum_state(state);
    EXPECT_EQ(state.get_amplitude_at(2), StdComplex(1));

    auto flat = child;
    EXPECT_EQ(flat.gate_list().size(), 2);
    flat.add_circuit(flat);
    EXPECT_EQ(flat.gate_list().size(), 4);
    flat.add_circuit(std::move(child));
    EXPECT_EQ(flat.n_gates(), 6);
    flat.add_circuit(copy);
    EXPECT_EQ(flat.n_instructions(), 7);
    EXPECT_TRUE(std::holds_alternative<Circuit<Prec>>(flat.get_instruction_at(6).operation));
}

TYPED_TEST(NestedCircuitTest, SelfNestingUsesPreviousSnapshot) {
    constexpr auto Prec = TestFixture::Prec;
    constexpr auto Space = TestFixture::Space;
    Circuit<Prec> c;
    c.add_gate(gate::X<Prec>(0));
    c.add_subcircuit(c);
    EXPECT_EQ(c.calculate_depth(), 2);
    c.add_gate(gate::X<Prec>(0));
    c.add_conditional_circuit(c, 0, true);
    EXPECT_EQ(c.calculate_depth(), 6);
    for (bool bit : {false, true}) {
        StateVector<Prec, Space> state(1);
        ClassicalRegister reg(1);
        reg[0] = bit;
        c.update_quantum_state(state, reg);
        EXPECT_EQ(state.get_amplitude_at(!bit), StdComplex(1));
    }
}

TYPED_TEST(NestedCircuitTest, CallbackEditsApplyToNextRun) {
    constexpr auto Prec = TestFixture::Prec;
    constexpr auto Space = TestFixture::Space;
    Circuit<Prec> child, c;
    child.add_gate(gate::X<Prec>(0));
    c.add_conditional_circuit(child, [&](const ClassicalRegister&) {
        c.add_subcircuit(child);
        return true;
    });
    StateVector<Prec, Space> state(1);
    ClassicalRegister reg(1);
    c.update_quantum_state(state, reg);
    EXPECT_EQ(c.n_instructions(), 2);
    EXPECT_EQ(state.get_amplitude_at(1), StdComplex(1));
    c.update_quantum_state(state, reg);
    EXPECT_EQ(c.n_instructions(), 3);
    EXPECT_EQ(state.get_amplitude_at(1), StdComplex(1));
}

TYPED_TEST(NestedCircuitTest, SelfNestingReleasesSnapshots) {
    constexpr auto Prec = TestFixture::Prec;
    std::weak_ptr<int> lifetime;
    {
        Circuit<Prec> c;
        auto token = std::make_shared<int>(1);
        lifetime = token;
        c.add_conditional_gate(gate::X<Prec>(0),
                               [token](const ClassicalRegister&) { return *token == 1; });
        c.add_subcircuit(c);
        c.add_conditional_circuit(c, c, 0, true);
    }
    EXPECT_TRUE(lifetime.expired());
}

TYPED_TEST(NestedCircuitTest, ChooseOnceEvenWhenMeasurementChangesRegister) {
    constexpr auto Prec = TestFixture::Prec;
    constexpr auto Space = TestFixture::Space;
    Circuit<Prec> yes, no, block, c;
    yes.add_gate(gate::Measurement<Prec>(0, 0));
    yes.add_gate(gate::X<Prec>(1));
    no.add_gate(gate::X<Prec>(0));
    int calls = 0;
    block.add_conditional_circuit(yes, no, [&](const ClassicalRegister& reg) {
        ++calls;
        return reg[0];
    });
    block.add_conditional_circuit(no, [](const ClassicalRegister& reg) { return !reg[0]; });
    c.add_subcircuit(block);
    c.template optimize<Space>();
    EXPECT_EQ(block.n_instructions(), 2);
    EXPECT_EQ(block.calculate_depth(), 2);
    EXPECT_EQ(c.calculate_depth(), 2);
    for (bool bit : {false, true}) {
        const auto expected = bit ? 3 : 0;
        StateVector<Prec, Space> state(2);
        DensityMatrix<Prec, Space> dm(2);
        ClassicalRegister reg(1);
        reg[0] = bit;
        c.update_quantum_state(state, reg, {}, 42);
        EXPECT_FALSE(reg[0]);
        EXPECT_EQ(state.get_amplitude_at(expected), StdComplex(1));
        reg[0] = bit;
        c.update_quantum_state(dm, reg, {}, 42);
        EXPECT_FALSE(reg[0]);
        EXPECT_EQ(dm.get_coherence_at(expected, expected), StdComplex(1));
    }
    StateVectorBatched<Prec, Space> states(2, 2);
    ClassicalRegisterBatched regs(1, 2);
    regs[1][0] = true;
    c.update_quantum_state(states, regs, {}, 42);
    EXPECT_EQ(calls, 6);
    EXPECT_FALSE(regs[1][0]);
    EXPECT_EQ(states.get_amplitudes()[0][0], StdComplex(1));
    EXPECT_EQ(states.get_amplitudes()[1][3], StdComplex(1));
}

TYPED_TEST(NestedCircuitTest, BranchParameterValidationAndRejections) {
    constexpr auto Prec = TestFixture::Prec;
    constexpr auto Space = TestFixture::Space;
    Circuit<Prec> yes, no, c;
    yes.add_param_gate(gate::ParamRY<Prec>(0), "a");
    no.add_param_gate(gate::ParamRY<Prec>(1), "b");
    c.add_conditional_circuit(yes, no, 0, true);
    EXPECT_EQ(c.key_set(), (std::set<std::string>{"a", "b"}));
    StateVectorBatched<Prec, Space> states(2, 2);
    ClassicalRegisterBatched regs(1, 2);
    regs[0][0] = true;
    EXPECT_THROW(c.update_quantum_state(states, regs, {{"a", {0, 0}}, {"b", {0}}}),
                 std::runtime_error);
    c.update_quantum_state(
        states, regs, {{"a", {std::numbers::pi, 0}}, {"b", {0, std::numbers::pi}}});
    EXPECT_NEAR(std::abs(states.get_amplitudes()[0][1]), 1., 0.005);
    EXPECT_NEAR(std::abs(states.get_amplitudes()[1][2]), 1., 0.005);

    StateVector<Prec, Space> state(1);
    ClassicalRegister reg(1);
    reg[0] = true;
    EXPECT_THROW(c.update_quantum_state(state, reg, {{"a", 0}, {"b", 0}}), std::runtime_error);
    EXPECT_THROW(c.update_quantum_state(states), std::runtime_error);
    EXPECT_THROW((void)Json(c), std::runtime_error);
    EXPECT_THROW(c.simulate_noise(state, 1), std::runtime_error);
    StateVector<Prec, Space> forward(2), bistate(2);
    EXPECT_THROW(c.compute_expectation_gradient_backprop(forward, bistate, {{"a", 0}, {"b", 0}}),
                 std::invalid_argument);
}

TYPED_TEST(NestedCircuitTest, NestedRotationsAndGradient) {
    constexpr auto Prec = TestFixture::Prec;
    constexpr auto Space = TestFixture::Space;
    if constexpr (Prec == Precision::F16 || Prec == Precision::BF16) GTEST_SKIP();
    constexpr double tol = Prec == Precision::F64 ? 1e-12 : 1e-5;
    Circuit<Prec> child, c;
    child.add_param_gate(gate::ParamRY<Prec>(0), "theta");
    c.add_subcircuit(child);
    c.add_subcircuit(child);
    c.add_gate(gate::X<Prec>(1));
    EXPECT_EQ(c.calculate_depth(), 2);
    c.add_gate(gate::X<Prec>(0));
    EXPECT_EQ(c.key_set(), std::set<std::string>{"theta"});
    const double theta = 0.37;
    const std::map<std::string, double> params{{"theta", theta}};
    const Operator<Prec, Space> z({PauliOperator<Prec>("Z 0")});
    EXPECT_NEAR(
        c.compute_expectation_gradient(z, params).at("theta"), 2 * std::sin(2 * theta), tol);
    auto restored = Json(c).template get<Circuit<Prec>>();
    EXPECT_EQ(Json(restored), Json(c));
    StateVector<Prec, Space> state(2);
    auto samples = restored.simulate_noise(state, 7, params, 42);
    ASSERT_EQ(samples.size(), 1);
    EXPECT_EQ(samples[0].second, 7);
    EXPECT_NEAR(std::abs(samples[0].first.get_amplitude_at(2)), std::sin(theta), tol);
    restored.update_quantum_state(state, params);
    EXPECT_NEAR(std::abs(state.get_amplitude_at(3)), std::cos(theta), tol);
    restored.get_inverse().update_quantum_state(state, params);
    EXPECT_NEAR(std::abs(state.get_amplitude_at(0) - StdComplex(1)), 0., tol);
}

TYPED_TEST(NestedCircuitTest, OptimizeBothBranchesAndPreserveOverlappingGates) {
    constexpr auto Prec = TestFixture::Prec;
    constexpr auto Space = TestFixture::Space;
    Circuit<Prec> yes, no, c;
    yes.add_gate(gate::X<Prec>(1));
    yes.add_gate(gate::X<Prec>(1));
    no.add_gate(gate::X<Prec>(0));
    no.add_gate(gate::H<Prec>(0));
    c.add_gate(gate::H<Prec>(0));
    // Only the else branch overlaps the surrounding gates.
    c.add_conditional_circuit(yes, no, 0, false);
    c.add_gate(gate::H<Prec>(0));
    auto original = c;
    c.template optimize<Space>();
    ASSERT_EQ(c.n_instructions(), 3);
    const auto& block = c.get_instruction_at(1);
    EXPECT_LT(std::get<Circuit<Prec>>(block.operation).n_gates(), 2);
    ASSERT_TRUE(block.else_circuit);
    EXPECT_LT(block.else_circuit->n_gates(), 2);
    EXPECT_EQ(std::get<Circuit<Prec>>(original.get_instruction_at(1).operation).n_gates(), 2);
}

TYPED_TEST(NestedCircuitTest, InvertConditionalGatesAndBranches) {
    constexpr auto Prec = TestFixture::Prec;
    constexpr auto Space = TestFixture::Space;
    constexpr double tol = Prec == Precision::F64   ? 1e-12
                           : Prec == Precision::F32 ? 1e-5
                           : Prec == Precision::F16 ? 0.005
                                                    : 0.03;
    Circuit<Prec> flat, yes, no, branch, nested;
    flat.add_conditional_gate(gate::RX<Prec>(0, 0.7), 0, true);
    flat.add_gate(gate::H<Prec>(0));
    flat.add_conditional_param_gate(gate::ParamRZ<Prec>(0), "theta", 0, false);
    yes.add_gate(gate::RY<Prec>(0, 1.2));
    no.add_param_gate(gate::ParamRX<Prec>(0), "theta");
    branch.add_conditional_circuit(yes, no, 0, true);
    nested.add_conditional_circuit(branch, 1, true);
    nested.add_gate(gate::H<Prec>(0));

    for (const auto& circuit : {flat, nested}) {
        auto inverse = circuit.get_inverse();
        auto states = StateVectorBatched<Prec, Space>::Haar_random_state(4, 1, false, 42);
        const auto original = states.get_amplitudes();
        ClassicalRegisterBatched regs(2, 4);
        for (std::size_t i = 0; i < 4; ++i) {
            regs[i][0] = i & 1;
            regs[i][1] = i & 2;
            auto state = states.get_state_vector_at(i);
            circuit.update_quantum_state(state, regs[i], {{"theta", 0.9}});
            inverse.update_quantum_state(state, regs[i], {{"theta", 0.9}});
            for (std::size_t j = 0; j < 2; ++j)
                EXPECT_NEAR(std::abs(state.get_amplitude_at(j) - original[i][j]), 0., tol);
        }
        const std::map<std::string, std::vector<double>> params{{"theta", {0.3, 0.5, 0.7, 0.9}}};
        circuit.update_quantum_state(states, regs, params);
        inverse.update_quantum_state(states, regs, params);
        const auto restored = states.get_amplitudes();
        for (std::size_t i = 0; i < 4; ++i)
            for (std::size_t j = 0; j < 2; ++j)
                EXPECT_NEAR(std::abs(restored[i][j] - original[i][j]), 0., tol);
    }
    no.add_gate(gate::Measurement<Prec>(0, 0));
    nested.add_conditional_circuit(yes, no, 0, true);
    EXPECT_THROW(nested.get_inverse(), std::runtime_error);
}

TYPED_TEST(NestedCircuitTest, MergeAcrossDisjointInstructions) {
    constexpr auto Prec = TestFixture::Prec;
    constexpr auto Space = TestFixture::Space;
    Circuit<Prec> child, measurement, conditional, block, unconditional;
    child.add_gate(gate::X<Prec>(1));
    measurement.add_gate(gate::Measurement<Prec>(1, 0));
    conditional.add_conditional_gate(gate::X<Prec>(1), 0, true);
    block.add_conditional_circuit(child, 0, true);
    unconditional.add_subcircuit(child);
    for (const auto& middle : {measurement, conditional, block, unconditional}) {
        Circuit<Prec> circuit;
        circuit.add_gate(gate::H<Prec>(0));
        circuit.add_circuit(middle);
        circuit.add_gate(gate::H<Prec>(0));
        circuit.template optimize<Space>();
        ASSERT_EQ(circuit.n_instructions(), 2);
        const auto& merged = std::get<0>(circuit.get_gate_at(1));
        EXPECT_EQ(merged.gate_type(), GateType::DenseMatrix);
        EXPECT_EQ(merged->operand_qubit_mask(), 1);
    }
}

TYPED_TEST(NestedCircuitTest, SharedBranchDag) {
    constexpr auto Prec = TestFixture::Prec;
    constexpr auto Space = TestFixture::Space;
    Circuit<Prec> circuit;
    circuit.add_param_gate(gate::ParamRY<Prec>(0), "theta");
    for (int i = 0; i < 30; ++i) {
        Circuit<Prec> next;
        next.add_conditional_circuit(circuit, circuit, 0, true);
        circuit = next;
    }
    EXPECT_EQ(circuit.key_set(), std::set<std::string>{"theta"});
    EXPECT_EQ(circuit.calculate_depth(), 1);
    StateVector<Prec, Space> state(1);
    ClassicalRegister reg(1);
    const std::map<std::string, double> params{{"theta", std::numbers::pi}};
    circuit.update_quantum_state(state, reg, params);
    EXPECT_NEAR(std::abs(state.get_amplitude_at(1)), 1., 0.005);
    auto inverse = circuit.get_inverse();
    circuit.template optimize<Space>();
    inverse.update_quantum_state(state, reg, params);
    EXPECT_NEAR(std::abs(state.get_amplitude_at(0)), 1., 0.005);
    for (const auto& transformed : {circuit, inverse}) {
        const auto& block = transformed.get_instruction_at(0);
        ASSERT_TRUE(block.else_circuit);
        EXPECT_EQ(&std::get<Circuit<Prec>>(block.operation).instructions(),
                  &block.else_circuit->instructions());
    }
}

TYPED_TEST(NestedCircuitTest, DepthWithDistinctBranchWrappers) {
    constexpr auto Prec = TestFixture::Prec;
    Circuit<Prec> circuit;
    circuit.add_gate(gate::X<Prec>(0));
    for (int i = 0; i < 30; ++i) {
        Circuit<Prec> left, right, next;
        left.add_subcircuit(circuit);
        right.add_subcircuit(circuit);
        next.add_conditional_circuit(left, right, 0, true);
        circuit = next;
    }
    EXPECT_EQ(circuit.calculate_depth(), 1);
}

TYPED_TEST(NestedCircuitTest, DepthWithDistinctIncomingFrontiers) {
    constexpr auto Prec = TestFixture::Prec;
    Circuit<Prec> shared, prefix;
    shared.add_gate(gate::CX<Prec>(0, 1));
    prefix.add_gate(gate::X<Prec>(0));
    for (int i = 0; i < 30; ++i) {
        // Left choices encode a distinct subset sum at qubit 0 before the innermost CX.
        Circuit<Prec> left, right, next, twice;
        left.add_subcircuit(prefix);
        left.add_subcircuit(shared);
        right.add_gate(gate::CX<Prec>(1, 2));
        right.add_subcircuit(shared);
        next.add_conditional_circuit(left, right, i, true);
        next.add_gate(gate::CX<Prec>(0, 2));
        shared = next;
        twice.add_subcircuit(prefix);
        twice.add_subcircuit(prefix);
        prefix = twice;
    }
    // The all-left path serializes 2^30 - 1 X gates and 31 CX gates on qubit 0.
    EXPECT_EQ(shared.calculate_depth(), (1ULL << 30) + 30);
}

TYPED_TEST(NestedCircuitTest, DepthMatchesExpandedPaths) {
    constexpr auto Prec = TestFixture::Prec;
    // Keep a separate schedule for every possible sequence of structural branch choices.
    using Paths = std::vector<std::array<std::uint64_t, 6>>;
    auto expand = [](auto&& self, const Circuit<Prec>& block, Paths paths) -> Paths {
        for (const auto& instruction : block.instructions()) {
            auto other = instruction.condition ? paths : Paths{};
            if (const auto* child = std::get_if<Circuit<Prec>>(&instruction.operation)) {
                paths = self(self, *child, std::move(paths));
                if (instruction.else_circuit)
                    other = self(self, *instruction.else_circuit, std::move(other));
            } else {
                const auto& gate =
                    std::get<typename Circuit<Prec>::GateWithKey>(instruction.operation);
                const auto operands = gate.index() == 0
                                          ? std::get<0>(gate)->operand_qubit_list()
                                          : std::get<1>(gate).first->operand_qubit_list();
                for (auto& path : paths) {
                    std::uint64_t layer = 0;
                    for (auto q : operands) layer = std::max(layer, path[q] + 1);
                    for (auto q : operands) path[q] = layer;
                }
            }
            paths.insert(paths.end(), other.begin(), other.end());
        }
        return paths;
    };
    auto check = [&](const Circuit<Prec>& circuit) {
        std::uint64_t expected = 0;
        for (const auto& path : expand(expand, circuit, Paths(1)))
            expected = std::max(expected, *std::ranges::max_element(path));
        EXPECT_EQ(circuit.calculate_depth(), expected);
    };

    Circuit<Prec> empty, a, b, shared;
    check(empty);
    a.add_gate(gate::CX<Prec>(0, 1));
    b.add_gate(gate::CX<Prec>(3, 5));
    b.add_param_gate(gate::ParamRY<Prec>(5), "theta");
    shared.add_conditional_circuit(a, b, 0, true);
    check(shared);
    shared.add_conditional_circuit(empty, a, 1, true);
    shared.add_conditional_circuit(b, 2, true);
    shared.add_gate(gate::CX<Prec>(1, 3));
    check(shared);
    for (int i = 0; i < 4; ++i) {
        Circuit<Prec> left, right, next;
        left.add_gate(gate::CX<Prec>(0, 2));
        left.add_subcircuit(shared);
        right.add_gate(gate::X<Prec>(5));
        right.add_subcircuit(shared);
        right.add_gate(gate::CX<Prec>(2, 3));
        next.add_conditional_circuit(left, right, i + 3, true);
        shared = next;
        check(shared);
    }
    for (auto q : {0, 1, 2, 3, 5}) {
        Circuit<Prec> circuit;
        circuit.add_gate(gate::CX<Prec>(4, q));
        circuit.add_subcircuit(shared);
        circuit.add_gate(gate::CCX<Prec>(0, 3, 5));
        circuit.add_subcircuit(shared);
        circuit.add_gate(gate::CX<Prec>(q, 4));
        check(circuit);
    }
}

TYPED_TEST(NestedCircuitTest, DepthSaturatesOnSequentialReuse) {
    constexpr auto Prec = TestFixture::Prec;
    Circuit<Prec> circuit;
    circuit.add_gate(gate::X<Prec>(63));
    for (int i = 0; i < 63; ++i) {
        Circuit<Prec> twice;
        twice.add_subcircuit(circuit);
        twice.add_subcircuit(circuit);
        circuit = twice;
    }
    EXPECT_EQ(circuit.calculate_depth(), std::uint64_t{1} << 63);
    circuit.add_subcircuit(circuit);
    EXPECT_EQ(circuit.calculate_depth(), std::numeric_limits<std::uint64_t>::max());
    circuit.add_gate(gate::CX<Prec>(63, 0));
    EXPECT_EQ(circuit.calculate_depth(), std::numeric_limits<std::uint64_t>::max());
}

TYPED_TEST(NestedCircuitTest, NestingLimit) {
    constexpr auto Prec = TestFixture::Prec;
    Circuit<Prec> chain, outer;
    for (int i = 0; i < 1024; ++i) {
        Circuit<Prec> next;
        next.add_subcircuit(chain);
        chain = next;
    }
    EXPECT_THROW(outer.add_subcircuit(chain), std::invalid_argument);
    EXPECT_THROW(outer.add_conditional_circuit(outer, chain, 0, true), std::invalid_argument);
    EXPECT_EQ(outer.n_instructions(), 0);
    outer.add_circuit(std::move(chain));
    EXPECT_THROW(chain.add_subcircuit(outer), std::invalid_argument);

    std::string json;
    for (int i = 0; i < 1025; ++i) json += R"({"gate_list":[{"circuit":)";
    json += R"({"gate_list":[]})";
    for (int i = 0; i < 1025; ++i) json += "}]}";
    EXPECT_THROW((void)Json::parse(json).template get<Circuit<Prec>>(), std::invalid_argument);
}

TYPED_TEST(NestedCircuitTest, RejectMalformedInstructions) {
    constexpr auto Prec = TestFixture::Prec;
    Json child = Circuit<Prec>();
    for (const auto& entry : {Json{{"circuit", child}, {"gate", gate::X<Prec>(0)}},
                              Json{{"circuit", child}, {"key", "theta"}},
                              Json{{"key", "theta"}},
                              Json::object()}) {
        Json malformed{{"gate_list", Json::array({entry})}};
        EXPECT_THROW((void)malformed.template get<Circuit<Prec>>(), std::invalid_argument);
    }
}
