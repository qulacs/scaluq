#include <gtest/gtest.h>

#include <scaluq/circuit/circuit.hpp>
#include <scaluq/gate/gate_factory.hpp>
#include <scaluq/gate/param_gate_factory.hpp>
#include <unsupported/Eigen/MatrixFunctions>

#include "../test_environment.hpp"
#include "../util/util.hpp"

using namespace scaluq;

template <typename T>
class CircuitTest : public FixtureBase<T> {};
TYPED_TEST_SUITE(CircuitTest, TestTypes, NameGenerator);

template <Precision Prec, ExecutionSpace Space>
void circuit_test() {
    const std::uint64_t n = 4;
    const std::uint64_t dim = 1ULL << n;

    Random random;

    StateVector state = StateVector<Prec, Space>::Haar_random_state(n);
    ComplexVector state_eigen(dim);

    auto state_cp = state.get_amplitudes();
    for (std::uint64_t i = 0; i < dim; ++i) state_eigen[i] = state_cp[i];

    Circuit<Prec> circuit;
    std::uint64_t target, target_sub;
    double angle;

    target = random.int32() % n;
    circuit.add_gate(gate::X<Prec>(target));
    state_eigen = get_expanded_eigen_matrix_with_identity(target, make_X(), n) * state_eigen;

    target = random.int32() % n;
    circuit.add_gate(gate::Y<Prec>(target));
    state_eigen = get_expanded_eigen_matrix_with_identity(target, make_Y(), n) * state_eigen;

    target = random.int32() % n;
    circuit.add_gate(gate::Z<Prec>(target));
    state_eigen = get_expanded_eigen_matrix_with_identity(target, make_Z(), n) * state_eigen;

    target = random.int32() % n;
    circuit.add_gate(gate::H<Prec>(target));
    state_eigen = get_expanded_eigen_matrix_with_identity(target, make_H(), n) * state_eigen;

    target = random.int32() % n;
    circuit.add_gate(gate::S<Prec>(target));
    state_eigen = get_expanded_eigen_matrix_with_identity(target, make_S(), n) * state_eigen;

    target = random.int32() % n;
    circuit.add_gate(gate::Sdag<Prec>(target));
    state_eigen =
        get_expanded_eigen_matrix_with_identity(target, make_S().adjoint(), n) * state_eigen;

    target = random.int32() % n;
    circuit.add_gate(gate::T<Prec>(target));
    state_eigen = get_expanded_eigen_matrix_with_identity(target, make_T(), n) * state_eigen;

    target = random.int32() % n;
    circuit.add_gate(gate::Tdag<Prec>(target));
    state_eigen =
        get_expanded_eigen_matrix_with_identity(target, make_T().adjoint(), n) * state_eigen;

    target = random.int32() % n;
    circuit.add_gate(gate::SqrtX<Prec>(target));
    state_eigen = get_expanded_eigen_matrix_with_identity(target, make_SqrtX(), n) * state_eigen;

    target = random.int32() % n;
    circuit.add_gate(gate::SqrtXdag<Prec>(target));
    state_eigen =
        get_expanded_eigen_matrix_with_identity(target, make_SqrtX().adjoint(), n) * state_eigen;

    target = random.int32() % n;
    circuit.add_gate(gate::SqrtY<Prec>(target));
    state_eigen = get_expanded_eigen_matrix_with_identity(target, make_SqrtY(), n) * state_eigen;

    target = random.int32() % n;
    circuit.add_gate(gate::SqrtYdag<Prec>(target));
    state_eigen =
        get_expanded_eigen_matrix_with_identity(target, make_SqrtY().adjoint(), n) * state_eigen;

    target = random.int32() % n;
    circuit.add_gate(gate::P0<Prec>(target));
    state_eigen = get_expanded_eigen_matrix_with_identity(target, make_P0(), n) * state_eigen;

    target = (target + 1) % n;
    circuit.add_gate(gate::P1<Prec>(target));
    state_eigen = get_expanded_eigen_matrix_with_identity(target, make_P1(), n) * state_eigen;

    target = random.int32() % n;
    angle = random.uniform() * 3.14159;
    circuit.add_gate(gate::RX<Prec>(target, angle));
    state_eigen = get_expanded_eigen_matrix_with_identity(target, make_RX(angle), n) * state_eigen;

    target = random.int32() % n;
    angle = random.uniform() * 3.14159;
    circuit.add_gate(gate::RY<Prec>(target, angle));
    state_eigen = get_expanded_eigen_matrix_with_identity(target, make_RY(angle), n) * state_eigen;

    target = random.int32() % n;
    angle = random.uniform() * 3.14159;
    circuit.add_gate(gate::RZ<Prec>(target, angle));
    state_eigen = get_expanded_eigen_matrix_with_identity(target, make_RZ(angle), n) * state_eigen;

    target = random.int32() % n;
    target_sub = random.int32() % (n - 1);
    if (target_sub >= target) target_sub++;
    circuit.add_gate(gate::CX<Prec>(target, target_sub));
    state_eigen = get_eigen_matrix_full_qubit_CX(target, target_sub, n) * state_eigen;

    target = random.int32() % n;
    target_sub = random.int32() % (n - 1);
    if (target_sub >= target) target_sub++;
    circuit.add_gate(gate::CZ<Prec>(target, target_sub));
    state_eigen = get_eigen_matrix_full_qubit_CZ(target, target_sub, n) * state_eigen;

    target = random.int32() % n;
    target_sub = random.int32() % (n - 1);
    if (target_sub >= target) target_sub++;
    circuit.add_gate(gate::Swap<Prec>(target, target_sub));
    state_eigen = get_eigen_matrix_full_qubit_Swap(target, target_sub, n) * state_eigen;

    target = random.int32() % n;
    circuit.add_gate(gate::U1<Prec>(target, std::numbers::pi));
    state_eigen = get_expanded_eigen_matrix_with_identity(target, make_Z(), n) * state_eigen;

    target = random.int32() % n;
    circuit.add_gate(gate::U2<Prec>(target, 0, std::numbers::pi));
    state_eigen = get_expanded_eigen_matrix_with_identity(target, make_H(), n) * state_eigen;

    target = random.int32() % n;
    angle = random.uniform() * 3.14159;
    circuit.add_gate(gate::U3<Prec>(target, -angle, 0, 0));
    state_eigen =
        get_expanded_eigen_matrix_with_identity(target, make_U(-angle, 0, 0), n) * state_eigen;

    circuit.update_quantum_state(state);

    state_cp = state.get_amplitudes();
    for (std::uint64_t i = 0; i < dim; ++i) {
        check_near<Prec>(state_eigen[i], state_cp[i]);
    }
}

TYPED_TEST(CircuitTest, CircuitBasic) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    circuit_test<Prec, Space>();
}

template <Precision Prec, ExecutionSpace Space>
void circuit_rev_test() {
    const std::uint64_t n = 4;
    const std::uint64_t dim = 1ULL << n;

    Random random;

    auto state = StateVector<Prec, Space>::Haar_random_state(n);
    auto state_cp = state.get_amplitudes();
    ComplexVector state_eigen(dim);
    for (std::uint64_t i = 0; i < dim; ++i) state_eigen[i] = state_cp[i];

    Circuit<Prec> circuit;
    std::uint64_t target, target_sub;
    double angle;

    target = random.int32() % n;
    circuit.add_gate(gate::X<Prec>(target));

    target = random.int32() % n;
    circuit.add_gate(gate::Y<Prec>(target));

    target = random.int32() % n;
    circuit.add_gate(gate::Z<Prec>(target));

    target = random.int32() % n;
    circuit.add_gate(gate::H<Prec>(target));

    target = random.int32() % n;
    circuit.add_gate(gate::S<Prec>(target));

    target = random.int32() % n;
    circuit.add_gate(gate::Sdag<Prec>(target));

    target = random.int32() % n;
    circuit.add_gate(gate::T<Prec>(target));

    target = random.int32() % n;
    circuit.add_gate(gate::Tdag<Prec>(target));

    target = random.int32() % n;
    circuit.add_gate(gate::SqrtX<Prec>(target));

    target = random.int32() % n;
    circuit.add_gate(gate::SqrtXdag<Prec>(target));

    target = random.int32() % n;
    circuit.add_gate(gate::SqrtY<Prec>(target));

    target = random.int32() % n;
    circuit.add_gate(gate::SqrtYdag<Prec>(target));

    target = random.int32() % n;
    angle = random.uniform() * 3.14159;
    circuit.add_gate(gate::RX<Prec>(target, angle));

    target = random.int32() % n;
    angle = random.uniform() * 3.14159;
    circuit.add_gate(gate::RY<Prec>(target, angle));

    target = random.int32() % n;
    angle = random.uniform() * 3.14159;
    circuit.add_gate(gate::RZ<Prec>(target, angle));

    target = random.int32() % n;
    target_sub = random.int32() % (n - 1);
    if (target_sub >= target) target_sub++;
    circuit.add_gate(gate::CX<Prec>(target, target_sub));

    target = random.int32() % n;
    target_sub = random.int32() % (n - 1);
    if (target_sub >= target) target_sub++;
    circuit.add_gate(gate::CZ<Prec>(target, target_sub));

    target = random.int32() % n;
    target_sub = random.int32() % (n - 1);
    if (target_sub >= target) target_sub++;
    circuit.add_gate(gate::Swap<Prec>(target, target_sub));

    target = random.int32() % n;
    target_sub = random.int32() % (n - 1);
    if (target_sub >= target) target_sub++;
    ComplexMatrix dense_mat = get_eigen_matrix_random_one_target_unitary();
    circuit.add_gate(gate::DenseMatrix<Prec, Space>({target}, dense_mat, {target_sub}));

    target = random.int32() % n;
    target_sub = random.int32() % (n - 1);
    if (target_sub >= target) target_sub++;
    ComplexMatrix sparse_mat = get_eigen_matrix_random_one_target_unitary();
    circuit.add_gate(
        gate::SparseMatrix<Prec, Space>({target}, sparse_mat.sparseView(), {target_sub}));

    circuit.update_quantum_state(state);

    auto revcircuit = circuit.get_inverse();
    for (const auto& gate_with_key : revcircuit.gate_list()) {
        std::visit(
            [](const auto& g) {
                using GateT = std::decay_t<decltype(g)>;
                if constexpr (std::is_same_v<GateT, Gate<Prec>>) {
                    EXPECT_NE(g.gate_type(), GateType::Unknown);
                } else {
                    EXPECT_NE(g.first.param_gate_type(), ParamGateType::Unknown);
                }
            },
            gate_with_key);
    }

    revcircuit.update_quantum_state(state);
    state_cp = state.get_amplitudes();
    for (std::uint64_t i = 0; i < dim; ++i) {
        check_near<Prec>(state_eigen[i], state_cp[i]);
    }

    auto revcircuit_opt = circuit.get_inverse();
    revcircuit_opt.template optimize<Space>();
    circuit.update_quantum_state(state);
    revcircuit_opt.update_quantum_state(state);
    state_cp = state.get_amplitudes();
    for (std::uint64_t i = 0; i < dim; ++i) {
        check_near<Prec>(state_eigen[i], state_cp[i]);
    }
}

TYPED_TEST(CircuitTest, CircuitRev) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    circuit_rev_test<Prec, Space>();
}

TYPED_TEST(CircuitTest, ThrowsWhenStateHasTooFewQubits) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;

    Circuit<Prec> circuit;
    circuit.add_gate(gate::X<Prec>(1));

    StateVector<Prec, Space> state(1);
    ASSERT_THROW(circuit.update_quantum_state(state), std::runtime_error);
}

template <Precision Prec, ExecutionSpace Space>
void circuit_suzuki_trotter_test() {
    if constexpr (Prec == Precision::F16 || Prec == Precision::BF16) {
        // skip suzuki trotter for f16 and bf16
        GTEST_SKIP()
            << "F16 and BF16 are skipped due to the limitation of floating-point precision in "
               "Suzuki Trotter decomposition.";
    }
    const std::uint64_t n = 2;
    const std::uint64_t dim = 1ULL << n;
    double suzuki_trotter_eps = 1e-2;
    if constexpr (Prec == Precision::F32) {
        suzuki_trotter_eps = 1e-1;
    }
    std::vector<double> coef;
    Random random(1918);
    ComplexMatrix I = make_I();
    ComplexMatrix X = make_X();
    ComplexMatrix Y = make_Y();
    ComplexMatrix Z = make_Z();

    auto state = StateVector<Prec, Space>::Haar_random_state(n, 1918);
    auto state_cp = state.get_amplitudes();
    ComplexVector state_eigen(dim);
    for (uint64_t i = 0; i < dim; ++i) state_eigen[i] = state_cp[i];

    Circuit<Prec> circuit;

    for (uint64_t i = 0; i < 6; ++i) {
        coef.push_back(-random.uniform());
    }
    double angle = 2 * random.uniform() * 3.141592653589793;
    const auto num_repeats = static_cast<uint64_t>(std::ceil(angle * (double)n * 100.));
    std::vector<PauliOperator<Prec>> terms;
    terms.emplace_back(PauliOperator<Prec>("Z 0 I 1", coef[0]));
    terms.emplace_back(PauliOperator<Prec>("X 0 Y 1", coef[1]));
    terms.emplace_back(PauliOperator<Prec>("Z 0 Z 1", coef[2]));
    terms.emplace_back(PauliOperator<Prec>("Z 0 X 1", coef[3]));
    terms.emplace_back(PauliOperator<Prec>("Y 0 X 1", coef[4]));
    terms.emplace_back(PauliOperator<Prec>("I 0 Z 1", coef[5]));

    Operator<Prec, Space> observable(terms);
    circuit.add_observable_rotation_gate(observable, angle, num_repeats);

    ComplexMatrix test_observable = coef[0] * scaluq::internal::kronecker_product(I, Z);
    test_observable += coef[1] * scaluq::internal::kronecker_product(Y, X);
    test_observable += coef[2] * scaluq::internal::kronecker_product(Z, Z);
    test_observable += coef[3] * scaluq::internal::kronecker_product(X, Z);
    test_observable += coef[4] * scaluq::internal::kronecker_product(X, Y);
    test_observable += coef[5] * scaluq::internal::kronecker_product(Z, I);

    ComplexMatrix test_circuit = StdComplex(0, -1) * angle * 0.5 * test_observable;
    test_circuit = test_circuit.eval().exp();

    circuit.update_quantum_state(state);
    state_eigen = test_circuit * state_eigen;
    auto res = observable.get_expectation_value(state);
    auto test_res = (state_eigen.adjoint() * test_observable * state_eigen)(0, 0);

    ASSERT_NEAR(abs(test_res.real() - res.real()) / test_res.real(), 0, suzuki_trotter_eps);

    state.set_zero_state();
    state_cp = state.get_amplitudes();
    for (uint64_t i = 0; i < dim; ++i) state_eigen[i] = state_cp[i];

    circuit.update_quantum_state(state);
    state_eigen = test_circuit * state_eigen;
    res = observable.get_expectation_value(state);
    test_res = (state_eigen.adjoint() * test_observable * state_eigen)(0, 0);

    ASSERT_NEAR(abs(test_res.real() - res.real()) / test_res.real(), 0, suzuki_trotter_eps);
}

TYPED_TEST(CircuitTest, CircuitSuzukiTrotter) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    circuit_suzuki_trotter_test<Prec, Space>();
}

TYPED_TEST(CircuitTest, UpdateQuantumStateStoresMeasurementInClassicalRegister) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;

    Circuit<Prec> circuit;
    circuit.add_gate(gate::X<Prec>(0));
    circuit.add_gate(gate::Measurement<Prec>(0, 3));

    StateVector<Prec, Space> state(1);
    ClassicalRegister classical_register(4);
    circuit.update_quantum_state(state, classical_register, {}, 0);

    EXPECT_TRUE(classical_register[3]);

    const auto amplitudes = state.get_amplitudes();
    check_near<Prec>(amplitudes[0], StdComplex{0.0, 0.0});
    check_near<Prec>(amplitudes[1], StdComplex{1.0, 0.0});
}

TYPED_TEST(CircuitTest, AddConditionalGate) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;

    Circuit<Prec> circuit;
    circuit.add_gate(gate::Measurement<Prec>(0, 0, true));  // must be reg[0]=0
    circuit.add_conditional_gate(gate::X<Prec>(0), 0, 0);   // must be |01>
    circuit.add_conditional_gate(gate::X<Prec>(1), 0, 1);   // must not be |10>

    StateVector<Prec, Space> state(2);
    ClassicalRegister classical_register(1);
    circuit.update_quantum_state(state, classical_register, {}, 0);
    EXPECT_FALSE(classical_register[0]);

    const auto amplitudes = state.get_amplitudes();
    check_near<Prec>(amplitudes[0], StdComplex{0.0, 0.0});
    check_near<Prec>(amplitudes[1], StdComplex{1.0, 0.0});
    check_near<Prec>(amplitudes[2], StdComplex{0.0, 0.0});
    check_near<Prec>(amplitudes[3], StdComplex{0.0, 0.0});
}

TYPED_TEST(CircuitTest, AddConditionalGateBatched) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;

    Circuit<Prec> circuit;
    circuit.add_gate(gate::Measurement<Prec>(0, 0, true));
    circuit.add_conditional_gate(gate::X<Prec>(0), 0, 0);
    circuit.add_conditional_gate(gate::X<Prec>(1), 0, 1);

    StateVectorBatched<Prec, Space> states(2, 2);
    states.load({
        {1.0, 0.0, 0.0, 0.0},
        {0.0, 1.0, 0.0, 0.0},
    });
    ClassicalRegisterBatched classical_register(1, 2);
    circuit.update_quantum_state(states, classical_register, {}, 0);

    EXPECT_FALSE(classical_register[0][0]);
    EXPECT_TRUE(classical_register[1][0]);

    const auto amplitudes = states.get_amplitudes();
    check_near<Prec>(amplitudes[0][0], StdComplex{0.0, 0.0});
    check_near<Prec>(amplitudes[0][1], StdComplex{1.0, 0.0});
    check_near<Prec>(amplitudes[0][2], StdComplex{0.0, 0.0});
    check_near<Prec>(amplitudes[0][3], StdComplex{0.0, 0.0});
    check_near<Prec>(amplitudes[1][0], StdComplex{0.0, 0.0});
    check_near<Prec>(amplitudes[1][1], StdComplex{0.0, 0.0});
    check_near<Prec>(amplitudes[1][2], StdComplex{1.0, 0.0});
    check_near<Prec>(amplitudes[1][3], StdComplex{0.0, 0.0});
}

TYPED_TEST(CircuitTest, ThrowsWhenMeasurementRequiresClassicalRegister) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;

    Circuit<Prec> circuit;
    circuit.add_gate(gate::Measurement<Prec>(0, 0));

    StateVector<Prec, Space> state(1);
    EXPECT_THROW(circuit.update_quantum_state(state, {}, 0), std::runtime_error);

    StateVectorBatched<Prec, Space> states(2, 1);
    EXPECT_THROW(circuit.update_quantum_state(states, {}, 0), std::runtime_error);
}

TYPED_TEST(CircuitTest, ThrowsWhenConditionalGateRequiresClassicalRegister) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;

    Circuit<Prec> circuit;
    circuit.add_conditional_gate(gate::X<Prec>(0), 0, true);

    StateVector<Prec, Space> state(1);
    EXPECT_THROW(circuit.update_quantum_state(state, {}, 0), std::runtime_error);

    StateVectorBatched<Prec, Space> states(2, 1);
    EXPECT_THROW(circuit.update_quantum_state(states, {}, 0), std::runtime_error);
}

TYPED_TEST(CircuitTest, UpdateQuantumStateBatchedStoresMeasurementInClassicalRegister) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;

    Circuit<Prec> circuit;
    circuit.add_gate(gate::X<Prec>(0));
    circuit.add_gate(gate::Measurement<Prec>(0, 1));

    StateVectorBatched<Prec, Space> states(2, 1);
    ClassicalRegisterBatched classical_register(2, 2);

    ASSERT_NO_THROW(circuit.update_quantum_state(states, classical_register, {}, 0));
    EXPECT_TRUE(classical_register[0][1]);
    EXPECT_TRUE(classical_register[1][1]);
}

TYPED_TEST(CircuitTest, ReusesMeasuredQubitForGatesAndRepeatedMeasurements) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;

    Circuit<Prec> circuit;
    circuit.add_gate(gate::Measurement<Prec>(0, 0));
    circuit.add_gate(gate::X<Prec>(0));
    circuit.add_gate(gate::Measurement<Prec>(0, 1));
    circuit.add_conditional_param_gate(gate::ParamRX<Prec>(0), "theta", 1, true);
    circuit.add_gate(gate::Measurement<Prec>(0, 2));

    StateVector<Prec, Space> state(1);
    ClassicalRegister classical_register(3);

    circuit.update_quantum_state(state, classical_register, {{"theta", std::numbers::pi}}, 0);
    EXPECT_FALSE(classical_register[0]);
    EXPECT_TRUE(classical_register[1]);
    EXPECT_FALSE(classical_register[2]);
    EXPECT_NEAR(std::abs(state.get_amplitudes()[0]), 1., eps<Prec>);

    StateVectorBatched<Prec, Space> states(2, 1);
    ClassicalRegisterBatched registers(3, 2);
    circuit.update_quantum_state(
        states, registers, {{"theta", {std::numbers::pi, std::numbers::pi}}}, 0);
    for (std::uint64_t i = 0; i < 2; ++i) {
        EXPECT_FALSE(registers[i][0]);
        EXPECT_TRUE(registers[i][1]);
        EXPECT_FALSE(registers[i][2]);
        EXPECT_NEAR(std::abs(states.get_amplitudes()[i][0]), 1., eps<Prec>);
    }
}

TYPED_TEST(CircuitTest, AllowsReusingQubitAfterResettingMeasurement) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;

    Circuit<Prec> circuit;
    circuit.add_gate(gate::Measurement<Prec>(0, 0, true));
    circuit.add_gate(gate::X<Prec>(0));

    StateVector<Prec, Space> state(1);
    ClassicalRegister classical_register(1);

    ASSERT_NO_THROW(circuit.update_quantum_state(state, classical_register, {}, 0));
}

TYPED_TEST(CircuitTest, OptimizeDoesNotMergeMeasurementGate) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;

    Circuit<Prec> circuit;
    circuit.add_gate(gate::X<Prec>(0));
    circuit.add_gate(gate::Measurement<Prec>(0, 0));

    circuit.template optimize<Space>();

    ASSERT_EQ(circuit.n_gates(), 2);
    EXPECT_EQ(std::get<0>(circuit.get_gate_at(0)).gate_type(), GateType::X);
    EXPECT_EQ(std::get<0>(circuit.get_gate_at(1)).gate_type(), GateType::Measurement);
}

TYPED_TEST(CircuitTest, CircuitJsonRoundTrip) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;

    Circuit<Prec> circuit;
    circuit.add_gate(gate::H<Prec>(0));
    circuit.add_gate(gate::P0<Prec>(1, {0}, {1}));
    circuit.add_gate(gate::P1<Prec>(2, {0}, {0}));
    circuit.add_gate(gate::RZ<Prec>(2, 0.5));
    circuit.add_gate(gate::Swap<Prec>(0, 3));
    circuit.add_param_gate(gate::ParamRX<Prec>(1, 0.5, {0}, {1}), "theta");
    circuit.add_param_gate(gate::ParamPauliRotation<Prec>(PauliOperator<Prec>("X 0 Y 2"), 0.25),
                           "phi");

    Circuit<Prec> loaded;
    ASSERT_NO_THROW({ loaded = Json(circuit).template get<Circuit<Prec>>(); });
    ASSERT_EQ(loaded.n_gates(), circuit.n_gates());
    EXPECT_EQ(loaded.key_set(), circuit.key_set());
    EXPECT_EQ(Json(loaded), Json(circuit));

    for (std::uint64_t idx = 0; idx < circuit.n_gates(); ++idx) {
        EXPECT_EQ(loaded.get_param_key_at(idx), circuit.get_param_key_at(idx));
        const auto& orig_entry = circuit.get_gate_at(idx);
        const auto& load_entry = loaded.get_gate_at(idx);
        ASSERT_EQ(load_entry.index(), orig_entry.index());
        if (orig_entry.index() == 0) {
            EXPECT_EQ(std::get<0>(load_entry)->to_string(), std::get<0>(orig_entry)->to_string());
        } else {
            EXPECT_EQ(std::get<1>(load_entry).second, std::get<1>(orig_entry).second);
            EXPECT_EQ(std::get<1>(load_entry).first->to_string(),
                      std::get<1>(orig_entry).first->to_string());
        }
    }

    auto state_original = StateVector<Prec, Space>::Haar_random_state(4, 123);
    auto state_loaded = state_original.copy();
    const std::map<std::string, double> params = {{"theta", 0.5}, {"phi", 0.75}};
    circuit.update_quantum_state(state_original, params);
    loaded.update_quantum_state(state_loaded, params);

    const auto amps_original = state_original.get_amplitudes();
    const auto amps_loaded = state_loaded.get_amplitudes();
    ASSERT_EQ(amps_original.size(), amps_loaded.size());
    for (std::size_t k = 0; k < amps_original.size(); ++k) {
        check_near<Prec>(amps_original[k], amps_loaded[k]);
    }

    Circuit<Prec> conditional_circuit;
    conditional_circuit.add_conditional_gate(gate::X<Prec>(0), 0, 1);
    EXPECT_THROW({ (void)Json(conditional_circuit); }, std::runtime_error);
}
