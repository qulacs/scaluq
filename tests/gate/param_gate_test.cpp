#include <gtest/gtest.h>

#include <bitset>
#include <csignal>
#include <cstdlib>
#include <limits>
#include <scaluq/gate/gate_factory.hpp>
#include <scaluq/gate/param_gate_factory.hpp>

#include "../test_environment.hpp"
#include "../util/util.hpp"

using namespace scaluq;

template <typename T>
class ParamGateTest : public FixtureBase<T> {};
TYPED_TEST_SUITE(ParamGateTest, TestTypes, NameGenerator);

template <Precision Prec, ExecutionSpace Space, typename FactoryFixed, typename FactoryParametric>
void test_apply_parametric_single_pauli_rotation(std::uint64_t n_qubits,
                                                 FactoryFixed factory_fixed,
                                                 FactoryParametric factory_parametric) {
    const std::uint64_t dim = 1ULL << n_qubits;
    Random random;

    for (int repeat = 0; repeat < 10; repeat++) {
        auto state = StateVector<Prec, Space>::Haar_random_state(n_qubits);
        auto state_cp = state.copy();
        auto state_bef = state.copy();

        const std::uint64_t target = random.int32() % n_qubits;
        const double param = std::numbers::pi * random.uniform();
        const double param_coef = random.uniform() * 2 - 1;
        const Gate<Prec> gate = factory_fixed(target, param_coef * param, {}, {});
        const ParamGate<Prec> pgate = factory_parametric(target, param_coef, {}, {});
        gate->update_quantum_state(state);
        pgate->update_quantum_state(state_cp, param);
        auto state_amp = state.get_amplitudes();
        auto state_cp_amp = state_cp.get_amplitudes();

        for (std::uint64_t i = 0; i < dim; i++) {
            check_near<Prec>(state_amp[i], state_cp_amp[i]);
        }

        ParamGate<Prec> pgate_inv = pgate->get_inverse();
        pgate_inv->update_quantum_state(state, param);
        state_amp = state.get_amplitudes();
        auto state_bef_amp = state_bef.get_amplitudes();
        for (std::uint64_t i = 0; i < dim; i++) {
            check_near<Prec>(state_amp[i], state_bef_amp[i]);
        }
    }
}

template <Precision Prec, ExecutionSpace Space>
void test_apply_parametric_multi_pauli_rotation(std::uint64_t n_qubits) {
    const std::uint64_t dim = 1ULL << n_qubits;
    Random random;

    for (int repeat = 0; repeat < 10; repeat++) {
        StateVector state = StateVector<Prec, Space>::Haar_random_state(n_qubits);
        auto state_cp = state.copy();
        auto state_bef = state.copy();
        const double param = std::numbers::pi * random.uniform();
        const double param_coef = random.uniform() * 2 - 1;
        std::vector<std::uint64_t> target_vec, pauli_id_vec;
        for (std::uint64_t target = 0; target < n_qubits; target++) {
            target_vec.emplace_back(target);
            pauli_id_vec.emplace_back(random.int64() % 4);
        }

        PauliOperator<Prec> pauli(target_vec, pauli_id_vec, 1.0);
        Gate<Prec> gate = gate::PauliRotation<Prec>(pauli, param_coef * param);
        ParamGate<Prec> pgate = gate::ParamPauliRotation<Prec>(pauli, param_coef);
        gate->update_quantum_state(state);
        pgate->update_quantum_state(state_cp, param);
        auto state_amp = state.get_amplitudes();
        auto state_cp_amp = state_cp.get_amplitudes();
        // check if the state is updated correctly
        for (std::uint64_t i = 0; i < dim; i++) {
            check_near<Prec>(state_amp[i], state_cp_amp[i]);
        }
        ParamGate<Prec> pgate_inv = pgate->get_inverse();
        pgate_inv->update_quantum_state(state, param);
        state_amp = state.get_amplitudes();
        auto state_bef_amp = state_bef.get_amplitudes();
        // check if the state is restored correctly
        for (std::uint64_t i = 0; i < dim; i++) {
            check_near<Prec>(state_amp[i], state_bef_amp[i]);
        }
    }
}

TYPED_TEST(ParamGateTest, ApplyParamRotationGates) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    test_apply_parametric_single_pauli_rotation<Prec, Space>(
        5, &gate::RX<Prec>, &gate::ParamRX<Prec>);
    test_apply_parametric_single_pauli_rotation<Prec, Space>(
        5, &gate::RY<Prec>, &gate::ParamRY<Prec>);
    test_apply_parametric_single_pauli_rotation<Prec, Space>(
        5, &gate::RZ<Prec>, &gate::ParamRZ<Prec>);
}

template <Precision Prec, ExecutionSpace Space>
void check_param_gate_json_roundtrip(const ParamGate<Prec>& original,
                                     std::uint64_t n_qubits,
                                     double param,
                                     ParamGate<Prec>& restored) {
    ASSERT_NO_THROW({ restored = Json(original).template get<ParamGate<Prec>>(); });
    ASSERT_EQ(restored.param_gate_type(), original.param_gate_type());
    EXPECT_EQ(restored->to_string(), original->to_string());

    if (original.param_gate_type() != ParamGateType::ParamProbabilistic) {
        EXPECT_EQ(restored->target_qubit_list(), original->target_qubit_list());
        EXPECT_EQ(restored->control_qubit_list(), original->control_qubit_list());
        EXPECT_EQ(restored->control_value_list(), original->control_value_list());
        const auto original_matrix = original->get_matrix(param);
        const auto restored_matrix = restored->get_matrix(param);
        ASSERT_EQ(original_matrix.rows(), restored_matrix.rows());
        ASSERT_EQ(original_matrix.cols(), restored_matrix.cols());
        for (Eigen::Index r = 0; r < original_matrix.rows(); ++r) {
            for (Eigen::Index c = 0; c < original_matrix.cols(); ++c) {
                check_near<Prec>(original_matrix(r, c), restored_matrix(r, c));
            }
        }
    }

    auto state_original = StateVector<Prec, Space>::Haar_random_state(n_qubits, 42);
    auto state_restored = state_original.copy();
    ClassicalRegister cr_original(0);
    ClassicalRegister cr_restored(0);
    original->update_quantum_state(state_original, cr_original, param, 123ULL);
    restored->update_quantum_state(state_restored, cr_restored, param, 123ULL);

    const auto amps_original = state_original.get_amplitudes();
    const auto amps_restored = state_restored.get_amplitudes();
    ASSERT_EQ(amps_original.size(), amps_restored.size());
    for (std::size_t k = 0; k < amps_original.size(); ++k) {
        check_near<Prec>(amps_original[k], amps_restored[k]);
    }
}

TYPED_TEST(ParamGateTest, ParamGateJsonRoundTrip) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;

    ParamGate<Prec> restored;
    check_param_gate_json_roundtrip<Prec, Space>(
        gate::ParamRX<Prec>(0, 1.0, {5}, {1}), 6, std::numbers::pi, restored);
    check_param_gate_json_roundtrip<Prec, Space>(
        gate::ParamRY<Prec>(0, 1.0, {5}, {1}), 6, std::numbers::pi, restored);
    check_param_gate_json_roundtrip<Prec, Space>(
        gate::ParamRZ<Prec>(0, 1.0, {5}, {1}), 6, std::numbers::pi, restored);
    check_param_gate_json_roundtrip<Prec, Space>(
        gate::ParamPauliRotation<Prec>(PauliOperator<Prec>("X 0 Z 2"), 0.5, {1, 3}, {1, 0}),
        4,
        0.75,
        restored);

    const ParamGate<Prec> prob_gate = gate::ParamProbabilistic<Prec>(
        {0.25, 0.75}, {gate::ParamRX<Prec>(0, 0.5), gate::P0<Prec>(0)});
    ASSERT_NO_FATAL_FAILURE(
        (check_param_gate_json_roundtrip<Prec, Space>(prob_gate, 2, 0.5, restored)));
    const auto restored_prob = ParamProbabilisticGate<Prec>(restored);
    ASSERT_EQ(restored_prob->distribution(), (std::vector<double>{0.25, 0.75}));
    ASSERT_EQ(restored_prob->gate_list().size(), 2);
}

TYPED_TEST(ParamGateTest, ParamGateJsonRejectsUnsupportedType) {
    constexpr Precision Prec = TestFixture::Prec;

    const Json j = {{"type", "UnsupportedParamGate"}};

    EXPECT_THROW({ (void)j.template get<ParamGate<Prec>>(); }, std::runtime_error);
}

TYPED_TEST(ParamGateTest, GetInversePreservesParamGateTypeAndDowncast) {
    constexpr Precision Prec = TestFixture::Prec;

    ParamGate<Prec> rx_inv = gate::ParamRX<Prec>(0, 0.5)->get_inverse();
    EXPECT_EQ(rx_inv.param_gate_type(), ParamGateType::ParamRX);
    EXPECT_NEAR(ParamRXGate<Prec>(rx_inv)->param_coef(), -0.5, eps<Prec>);

    EXPECT_EQ(ParamGate<Prec>(gate::ParamRY<Prec>(0, 0.5)->get_inverse()).param_gate_type(),
              ParamGateType::ParamRY);
    EXPECT_EQ(ParamGate<Prec>(gate::ParamRZ<Prec>(0, 0.5)->get_inverse()).param_gate_type(),
              ParamGateType::ParamRZ);
    EXPECT_EQ(
        ParamGate<Prec>(
            gate::ParamPauliRotation<Prec>(PauliOperator<Prec>("X 0 Y 1"), 0.5)->get_inverse())
            .param_gate_type(),
        ParamGateType::ParamPauliRotation);
    EXPECT_EQ(ParamGate<Prec>(gate::ParamProbabilistic<Prec>(
                                  {0.5, 0.5}, {gate::ParamRX<Prec>(0), gate::S<Prec>(0)})
                                  ->get_inverse())
                  .param_gate_type(),
              ParamGateType::ParamProbabilistic);
}

TYPED_TEST(ParamGateTest, ApplyParamPauliRotationGate) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    test_apply_parametric_multi_pauli_rotation<Prec, Space>(5);
}

TYPED_TEST(ParamGateTest, SingleQubitParamPauliRotationMatchesMatrix) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    constexpr std::uint64_t n_qubits = 3;
    const double param = -0.55;
    const double param_coef = 1.4;
    for (const char* pauli_name : {"X", "Y", "Z"}) {
        StateVector<Prec, Space> state(n_qubits);
        std::vector<StdComplex> initial(state.dim());
        for (std::uint64_t i = 0; i < state.dim(); ++i)
            initial[i] = StdComplex(0.11 * (i + 1), -0.08 * (i + 3));
        state.load(initial);
        PauliOperator<Prec> pauli(std::string(pauli_name) + " 2", StdComplex(0.65, 0.));
        auto rotation = gate::ParamPauliRotation(pauli, param_coef, {0}, {1});
        const auto matrix = rotation->get_matrix(param);
        auto expected = initial;
        for (std::uint64_t base = 0; base < state.dim(); ++base) {
            if ((base & (1ULL << 2)) != 0 || (base & 1ULL) == 0) continue;
            const std::uint64_t one = base | (1ULL << 2);
            expected[base] = matrix(0, 0) * initial[base] + matrix(0, 1) * initial[one];
            expected[one] = matrix(1, 0) * initial[base] + matrix(1, 1) * initial[one];
        }
        rotation->update_quantum_state(state, param);
        const auto actual = state.get_amplitudes();
        for (std::uint64_t i = 0; i < state.dim(); ++i)
            check_near<Prec>(actual[i], expected[i]);
    }
}

TYPED_TEST(ParamGateTest, ApplyParamProbabilisticGate) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    auto probgate =
        gate::ParamProbabilistic<Prec>({.1, .9}, {gate::ParamRX<Prec>(0), gate::I<Prec>()});
    std::uint64_t x_cnt = 0, i_cnt = 0;
    StateVector<Prec, Space> state(1);
    for ([[maybe_unused]] auto _ : std::views::iota(0, 100)) {
        std::uint64_t before = state.sampling(1)[0];
        probgate->update_quantum_state(state, std::numbers::pi);
        std::uint64_t after = state.sampling(1)[0];
        if (before != after) {
            x_cnt++;
        } else {
            i_cnt++;
        }
    }
    // These test is probabilistic, but pass at least 99.99% cases.
    ASSERT_GE(x_cnt, 0);
    ASSERT_GT(i_cnt, 0);
    ASSERT_LT(x_cnt, i_cnt);
}

TYPED_TEST(ParamGateTest, FlattenNestedParamProbabilisticGate) {
    constexpr Precision Prec = TestFixture::Prec;
    ParamGate<Prec> nested_gate = gate::ParamProbabilistic<Prec>(
        {0.5, 0.5},
        {gate::Probabilistic<Prec>({0.2, 0.8}, {gate::X<Prec>(0), gate::Y<Prec>(0)}),
         gate::ParamProbabilistic<Prec>({0.3, 0.7}, {gate::ParamRX<Prec>(0), gate::I<Prec>()})});
    auto probabilistic_gate = ParamProbabilisticGate<Prec>(nested_gate);

    const auto& distribution = probabilistic_gate->distribution();
    const auto& gate_list = probabilistic_gate->gate_list();
    ASSERT_EQ(distribution.size(), 4);
    ASSERT_EQ(gate_list.size(), 4);
    ASSERT_NEAR(distribution[0], 0.1, 1e-12);
    ASSERT_NEAR(distribution[1], 0.4, 1e-12);
    ASSERT_NEAR(distribution[2], 0.15, 1e-12);
    ASSERT_NEAR(distribution[3], 0.35, 1e-12);

    ASSERT_EQ(gate_list[0].index(), 0);
    ASSERT_EQ(gate_list[1].index(), 0);
    ASSERT_EQ(gate_list[2].index(), 1);
    ASSERT_EQ(gate_list[3].index(), 0);

    ASSERT_EQ(std::get<0>(gate_list[0]).gate_type(), GateType::X);
    ASSERT_EQ(std::get<0>(gate_list[1]).gate_type(), GateType::Y);
    ASSERT_EQ(std::get<1>(gate_list[2]).param_gate_type(), ParamGateType::ParamRX);
    ASSERT_EQ(std::get<0>(gate_list[3]).gate_type(), GateType::I);
}

TYPED_TEST(ParamGateTest, ParamProbabilisticGateRejectsInvalidDistributionValues) {
    constexpr Precision Prec = TestFixture::Prec;

    EXPECT_THROW(
        gate::ParamProbabilistic<Prec>({-0.2, 1.2}, {gate::ParamRX<Prec>(0), gate::I<Prec>()}),
        std::runtime_error);
    EXPECT_THROW(gate::ParamProbabilistic<Prec>({std::numeric_limits<double>::quiet_NaN(), 1.0},
                                                {gate::ParamRX<Prec>(0), gate::I<Prec>()}),
                 std::runtime_error);
    EXPECT_THROW(gate::ParamProbabilistic<Prec>({std::numeric_limits<double>::infinity(), 0.0},
                                                {gate::ParamRX<Prec>(0), gate::I<Prec>()}),
                 std::runtime_error);
}

template <Precision Prec, ExecutionSpace Space>
void test_gate(ParamGate<Prec> gate_control,
               ParamGate<Prec> gate_simple,
               std::uint64_t n_qubits,
               std::uint64_t control_mask,
               std::uint64_t control_value_mask,
               double param) {
    StateVector state = StateVector<Prec, Space>::Haar_random_state(n_qubits);
    auto amplitudes = state.get_amplitudes();
    StateVector<Prec, Space> state_controlled(n_qubits - std::popcount(control_mask));
    std::vector<StdComplex> amplitudes_controlled(state_controlled.dim());
    for (std::uint64_t i : std::views::iota(0ULL, state_controlled.dim())) {
        amplitudes_controlled[i] =
            amplitudes[scaluq::internal::insert_zero_at_mask_positions(i, control_mask) |
                       control_value_mask];
    }
    state_controlled.load(amplitudes_controlled);
    gate_control->update_quantum_state(state, param);
    gate_simple->update_quantum_state(state_controlled, param);
    amplitudes = state.get_amplitudes();
    amplitudes_controlled = state_controlled.get_amplitudes();
    for (std::uint64_t i : std::views::iota(0ULL, state_controlled.dim())) {
        check_near<Prec>(
            amplitudes.at(scaluq::internal::insert_zero_at_mask_positions(i, control_mask) |
                          control_value_mask),
            amplitudes_controlled.at(i));
    }
}

template <Precision Prec, ExecutionSpace Space, typename Factory>
void test_param_rotation_control(Factory factory, std::uint64_t n) {
    Random random;
    std::vector<std::uint64_t> shuffled = random.permutation(n);
    std::uint64_t target = shuffled[0];
    std::uint64_t num_control = random.int32() % (n);
    std::vector<std::uint64_t> controls(num_control), control_values(num_control);
    for (std::uint64_t i : std::views::iota(0ULL, num_control)) {
        controls[i] = shuffled[1 + i];
        control_values[i] = random.int32() & 1;
    }
    std::uint64_t control_mask = 0ULL, control_value_mask = 0ULL;
    for (std::uint64_t i = 0; i < num_control; ++i) {
        control_mask |= 1ULL << controls[i];
        control_value_mask |= control_values[i] << controls[i];
    }
    double param = random.uniform() * std::numbers::pi * 2;
    ParamGate<Prec> g1 = factory(target, 1., controls, control_values);
    ParamGate<Prec> g2 =
        factory(target - std::popcount(control_mask & ((1ULL << target) - 1)), 1., {}, {});
    test_gate<Prec, Space>(g1, g2, n, control_mask, control_value_mask, param);
}

template <Precision Prec, ExecutionSpace Space>
void test_ppauli_control(std::uint64_t n) {
    PauliOperator<Prec> pauli1, pauli2;
    std::vector<std::uint64_t> controls, control_values;
    std::uint64_t control_mask = 0, control_value_mask = 0;
    std::uint64_t num_control = 0;
    Random random;
    for (std::uint64_t i : std::views::iota(0ULL, n)) {
        std::uint64_t dat = random.int32() % 12;
        if (dat < 4) {
            pauli1.add_single_pauli(i, dat);
            pauli2.add_single_pauli(i - num_control, dat);
        } else if (dat < 8) {
            controls.push_back(i);
            control_mask |= 1ULL << i;
            bool v = random.int64() & 1;
            control_values.push_back(v);
            control_value_mask |= v << i;
            num_control++;
        }
    }
    double param = random.uniform() * std::numbers::pi * 2;
    ParamGate<Prec> g1 = gate::ParamPauliRotation(pauli1, 1., controls, control_values);
    ParamGate<Prec> g2 = gate::ParamPauliRotation(pauli2, 1., {}, {});
    test_gate<Prec, Space>(g1, g2, n, control_mask, control_value_mask, param);
}

TYPED_TEST(ParamGateTest, Control) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    std::uint64_t n = 10;
    for ([[maybe_unused]] std::uint64_t _ : std::views::iota(0, 10)) {
        test_param_rotation_control<Prec, Space>(gate::ParamRX<Prec>, n);
        test_param_rotation_control<Prec, Space>(gate::ParamRY<Prec>, n);
        test_param_rotation_control<Prec, Space>(gate::ParamRZ<Prec>, n);
    }
}

TYPED_TEST(ParamGateTest, ControlPPauli) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    std::uint64_t n = 10;
    for ([[maybe_unused]] std::uint64_t _ : std::views::iota(0, 10)) {
        test_ppauli_control<Prec, Space>(n);
    }
}
