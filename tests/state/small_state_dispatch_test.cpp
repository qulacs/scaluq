#include <gtest/gtest.h>

#include <scaluq/gate/gate_factory.hpp>

#include "../test_environment.hpp"
#include "../util/util.hpp"

using namespace scaluq;
template <typename T>
class SmallStateDispatchTest : public FixtureBase<T> {};
TYPED_TEST_SUITE(SmallStateDispatchTest, TestTypes, NameGenerator);

TYPED_TEST(SmallStateDispatchTest, ThresholdMatchesRegularKernels) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    auto original = StateVector<Prec, Space>::Haar_random_state(5, 99);
    auto run = [&]<ExecutionSpace RunSpace>(StateVector<Prec, RunSpace> state) {
        gate::H<Prec>(0)->update_quantum_state(state);
        gate::X<Prec>(2, {4}, {0})->update_quantum_state(state);
        gate::RX<Prec>(1, 0.42, {4}, {1})->update_quantum_state(state);
        gate::Swap<Prec>(1, 3, {4}, {0})->update_quantum_state(state);
        ComplexMatrix matrix = ComplexMatrix::Identity(4, 4);
        matrix(0, 0) = -1.;
        gate::DenseMatrix<Prec, RunSpace>({0, 2}, matrix, {4}, {1})->update_quantum_state(state);
        ComplexMatrix matrix3 = ComplexMatrix::Identity(8, 8);
        matrix3(0, 0) = -1.;
        gate::DenseMatrix<Prec, RunSpace>({0, 1, 2}, matrix3, {4}, {1})->update_quantum_state(state);
        PauliOperator<Prec> p({0, 3}, {1, 2}, 1.0);
        gate::Pauli(p, {4}, {1})->update_quantum_state(state);
        gate::PauliRotation(p, 0.31, {4}, {0})->update_quantum_state(state);
        return state.get_amplitudes();
    };
    StateVector<Prec, ExecutionSpace::HostSerial> reference(5);
    reference.load(original.get_amplitudes());
    const auto expected = run(reference);
    const auto result = run(original);
    ASSERT_EQ(result.size(), expected.size());
    for (std::size_t i = 0; i < result.size(); ++i) check_near<Prec>(result[i], expected[i]);
}

TYPED_TEST(SmallStateDispatchTest, BatchedThresholdMatchesRegularKernels) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    auto original = StateVectorBatched<Prec, Space>::Haar_random_state(3, 4, false, 14);
    auto run = [](auto states) {
        gate::H<Prec>(0)->update_quantum_state(states);
        gate::X<Prec>(2, {3}, {0})->update_quantum_state(states);
        PauliOperator<Prec> p({0, 1}, {1, 2}, 1.0);
        gate::Pauli(p, {3}, {1})->update_quantum_state(states);
        gate::PauliRotation(p, 0.27, {3}, {0})->update_quantum_state(states);
        return states.get_amplitudes();
    };
    StateVectorBatched<Prec, ExecutionSpace::HostSerial> reference(3, 4);
    reference.load(original.get_amplitudes());
    const auto expected = run(reference);
    const auto result = run(original);
    ASSERT_EQ(result.size(), expected.size());
    for (std::size_t b = 0; b < result.size(); ++b) {
        ASSERT_EQ(result[b].size(), expected[b].size());
        for (std::size_t i = 0; i < result[b].size(); ++i)
            check_near<Prec>(result[b][i], expected[b][i]);
    }
}
