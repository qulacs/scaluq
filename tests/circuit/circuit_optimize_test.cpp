#include <gtest/gtest.h>

#include <scaluq/circuit/circuit.hpp>
#include <scaluq/gate/gate_factory.hpp>
#include <scaluq/gate/param_gate_factory.hpp>

#include "../test_environment.hpp"
#include "../util/util.hpp"

using namespace scaluq;

template <typename T>
class CircuitOptimizeTest : public FixtureBase<T> {};
TYPED_TEST_SUITE(CircuitOptimizeTest, TestTypes, NameGenerator);

TYPED_TEST(CircuitOptimizeTest, RemovesCancelledOperandsFromWaitingGates) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    std::vector<Circuit<Prec>> circuits(2);
    circuits[0].add_gate(gate::CX<Prec>(0, 1));
    circuits[0].add_gate(gate::CX<Prec>(0, 1));
    circuits[1].add_gate(gate::Pauli<Prec>(PauliOperator<Prec>("X 0 X 1")));
    circuits[1].add_gate(gate::X<Prec>(0));
    for (auto& circuit : circuits) {
        auto expected = StateVector<Prec, Space>::Haar_random_state(2, 17);
        auto actual = expected.copy();
        circuit.update_quantum_state(expected);
        circuit.template optimize<Space>();
        circuit.update_quantum_state(actual);
        EXPECT_TRUE(same_state(expected, actual));
    }
}

TYPED_TEST(CircuitOptimizeTest, Basic) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    constexpr std::uint64_t N = 10;
    constexpr std::uint64_t M = 100;
    Random random;
    Circuit<Prec> circuit;
    std::vector<std::function<void()>> adders;
    std::vector<std::string> keys;
    adders.push_back([&] { circuit.add_gate(gate::I<Prec>()); });
    adders.push_back([&] {
        circuit.add_gate(
            gate::GlobalPhase<Prec>(random.uniform() * std::numbers::pi_v<double> * 2));
    });
    adders.push_back([&] {
        circuit.add_gate(gate::GlobalPhase<Prec>(random.uniform() * std::numbers::pi_v<double> * 2,
                                                 {random.int64() % N},
                                                 {random.int32() & 1}));
    });
    auto gen_dense = [&](std::uint64_t num_targets, std::uint64_t num_controls) {
        auto perm = random.permutation(N);
        ComplexMatrix mat = ComplexMatrix::Identity(1, 1);
        for ([[maybe_unused]] std::uint64_t _ : std::views::iota(std::uint64_t{0}, num_targets)) {
            mat = scaluq::internal::kronecker_product(mat,
                                                      get_eigen_matrix_random_one_target_unitary());
        }
        std::vector<std::uint64_t> control_values(num_controls);
        for (std::uint64_t& val : control_values) val = random.int32() & 1;
        return gate::DenseMatrix<Prec, Space>(
            std::vector<std::uint64_t>(perm.begin(), perm.begin() + num_targets),
            mat,
            std::vector<std::uint64_t>(perm.begin() + num_targets,
                                       perm.begin() + num_targets + num_controls),
            control_values);
    };
    adders.push_back([&] { circuit.add_gate(gen_dense(1, 0)); });
    adders.push_back([&] { circuit.add_gate(gen_dense(1, 1)); });
    adders.push_back([&] { circuit.add_gate(gen_dense(1, 2)); });
    adders.push_back([&] { circuit.add_gate(gen_dense(2, 0)); });
    adders.push_back([&] { circuit.add_gate(gen_dense(2, 1)); });
    adders.push_back([&] { circuit.add_gate(gen_dense(2, 2)); });
    adders.push_back([&] { circuit.add_gate(gate::Probabilistic<Prec>({1.}, {gate::I<Prec>()})); });
    adders.push_back([&] {
        std::string new_key = std::to_string(keys.size());
        circuit.add_param_gate(gate::ParamRX<Prec>(0), new_key);
        keys.push_back(new_key);
    });
    for ([[maybe_unused]] std::uint64_t _ : std::views::iota(std::uint64_t{0}, M)) {
        adders[random.int32() % adders.size()]();
    }
    std::map<std::string, double> params;
    for (const std::string& key : keys) {
        params[key] = random.uniform() * std::numbers::pi_v<double> * 2;
    }

    auto state0 = StateVector<Prec, Space>::Haar_random_state(N);
    auto state1 = state0.copy();
    circuit.update_quantum_state(state0, params);
    circuit.template optimize<Space>();
    circuit.update_quantum_state(state1, params);
    EXPECT_TRUE(same_state(state0, state1));
}

TYPED_TEST(CircuitOptimizeTest, AbsorbsPauliAcrossWaitingGates) {
    constexpr auto P = TestFixture::Prec;
    constexpr auto S = TestFixture::Space;
    Circuit<P> c;
    c.add_gate(gate::X<P>(0));
    c.add_gate(gate::H<P>(1));
    c.add_gate(gate::Pauli<P>(PauliOperator<P>("X 0 X 1")));
    auto expected = StateVector<P, S>::Haar_random_state(2, 42);
    auto actual = expected.copy();
    c.update_quantum_state(expected);
    c.template optimize<S>(2);
    ASSERT_EQ(c.gate_list().size(), 1);
    EXPECT_EQ(std::get<0>(c.gate_list().front())->operand_qubit_mask(), 2);
    c.update_quantum_state(actual);
    EXPECT_TRUE(same_state(expected, actual));
}

TYPED_TEST(CircuitOptimizeTest, KeepsSpecialCaseAndSingleGates) {
    constexpr auto P = TestFixture::Prec;
    Circuit<P> c;
    c.add_gate(gate::Pauli<P>(PauliOperator<P>("X 0 Y 1")));
    c.add_gate(gate::Pauli<P>(PauliOperator<P>("Z 1 X 2")));
    c.add_gate(gate::Z<P>(2));
    c.add_gate(gate::H<P>(3));
    c.add_gate(gate::CX<P>(4, 5));
    c.template optimize<TestFixture::Space>(1);
    ASSERT_EQ(c.gate_list().size(), 3);
    EXPECT_EQ(std::get<0>(c.gate_list()[0]).gate_type(), GateType::Pauli);
    EXPECT_EQ(std::get<0>(c.gate_list()[1]).gate_type(), GateType::H);
    EXPECT_EQ(std::get<0>(c.gate_list()[2]).gate_type(), GateType::X);
}

TYPED_TEST(CircuitOptimizeTest, ChangesCommonControlValue) {
    constexpr auto P = TestFixture::Prec;
    constexpr auto S = TestFixture::Space;
    Circuit<P> c;
    c.add_gate(gate::H<P>(0, {2, 3}, {0, 1}));
    c.add_gate(gate::RY<P>(1, .7, {2, 3}, {0, 1}));
    c.add_gate(gate::X<P>(0, {2, 3}, {1, 1}));
    auto expected = StateVector<P, S>::Haar_random_state(4, 31);
    auto actual = expected.copy();
    c.update_quantum_state(expected);
    c.template optimize<S>(3);
    ASSERT_EQ(c.gate_list().size(), 1);
    EXPECT_EQ(std::get<0>(c.gate_list().front())->control_qubit_mask(), 8);
    c.update_quantum_state(actual);
    EXPECT_TRUE(same_state(expected, actual));
}

TYPED_TEST(CircuitOptimizeTest, PreservesZeroOperandPauliPhase) {
    constexpr auto P = TestFixture::Prec;
    constexpr auto S = TestFixture::Space;
    Circuit<P> c;
    c.add_gate(gate::Pauli<P>(PauliOperator<P>("X 0")));
    c.add_gate(gate::Y<P>(0));
    c.add_gate(gate::Z<P>(0));
    auto expected = StateVector<P, S>::Haar_random_state(1, 19);
    auto actual = expected.copy();
    c.update_quantum_state(expected);
    c.template optimize<S>(2);
    c.update_quantum_state(actual);
    EXPECT_TRUE(same_state(expected, actual));
}

TYPED_TEST(CircuitOptimizeTest, ControlledDenseBothOrders) {
    constexpr auto P = TestFixture::Prec;
    constexpr auto S = TestFixture::Space;
    for (std::uint64_t width : {4, 6}) {
        std::vector<std::uint64_t> targets;
        ComplexMatrix wide = ComplexMatrix::Identity(1, 1);
        for (std::uint64_t q = 1; q < width; ++q) {
            targets.push_back(width - q);
            wide = scaluq::internal::kronecker_product(wide, gate::RY<P>(q, .37 * q)->get_matrix());
        }
        std::vector<Gate<P>> gates{gate::DenseMatrix<P, S>(targets, wide, {0}, {0}),
                                   gate::RZ<P>(1, .23),
                                   gate::H<P>(0),
                                   gate::RY<P>(1, .41),
                                   gate::CX<P>(1, 0),
                                   gate::RX<P>(1, -.17)};
        for (int order = 0; order < 2; ++order) {
            Circuit<P> c;
            for (const auto& g : gates) c.add_gate(g);
            auto expected = StateVector<P, S>::Haar_random_state(width, 27);
            auto actual = expected.copy();
            c.update_quantum_state(expected);
            c.template optimize<S>(width);
            ASSERT_EQ(c.gate_list().size(), 1);
            c.update_quantum_state(actual);
            EXPECT_TRUE(same_state(expected, actual));
            std::ranges::reverse(gates);
        }
    }
}
