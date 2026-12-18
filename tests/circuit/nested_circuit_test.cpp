#include <gtest/gtest.h>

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
    EXPECT_THROW(c.get_inverse(), std::runtime_error);
    EXPECT_THROW(c.simulate_noise(state, 1), std::runtime_error);
    const Operator<Prec, Space> z({PauliOperator<Prec>("Z 0")});
    EXPECT_THROW(c.compute_expectation_gradient(z, {{"a", 0}, {"b", 0}}), std::runtime_error);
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

TYPED_TEST(NestedCircuitTest, OptimizeInsideBothBranchesOnly) {
    constexpr auto Prec = TestFixture::Prec;
    constexpr auto Space = TestFixture::Space;
    Circuit<Prec> child, c;
    child.add_gate(gate::X<Prec>(0));
    child.add_gate(gate::X<Prec>(0));
    c.add_gate(gate::X<Prec>(1));
    c.add_conditional_circuit(child, child, 0, false);
    c.add_gate(gate::X<Prec>(1));
    auto original = c;
    c.template optimize<Space>();
    ASSERT_EQ(c.n_instructions(), 3);
    const auto& block = c.get_instruction_at(1);
    EXPECT_LT(std::get<Circuit<Prec>>(block.operation).n_gates(), 2);
    ASSERT_TRUE(block.else_circuit);
    EXPECT_LT(block.else_circuit->n_gates(), 2);
    EXPECT_EQ(std::get<Circuit<Prec>>(original.get_instruction_at(1).operation).n_gates(), 2);
}
