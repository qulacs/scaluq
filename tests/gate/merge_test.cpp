#include <gtest/gtest.h>

#include <numbers>
#include <ranges>
#include <scaluq/gate/gate_factory.hpp>
#include <scaluq/gate/merge_gate.hpp>
#include <scaluq/state/state_vector.hpp>
#include <scaluq/types.hpp>
#include <scaluq/util/random.hpp>

#include "../test_environment.hpp"
#include "../util/util.hpp"

using namespace scaluq;

template <typename T>
class MergeGateTest : public FixtureBase<T> {};
TYPED_TEST_SUITE(MergeGateTest, TestTypes, NameGenerator);

template <Precision Prec, ExecutionSpace Space>
void merge_gate_test() {
    std::vector<Gate<Prec>> gates;
    Random random;
    std::uint64_t n = 4;

    auto make_control_values = [&](std::uint64_t length) {
        std::uint64_t control_value_mask = random.int64();
        std::vector<std::uint64_t> control_values(length);
        for (std::uint64_t i = 0; i < length; ++i) control_values[i] = control_value_mask >> i & 1;
        return control_values;
    };

    auto none_target_rotation = [&](auto fac) {
        for (auto nc : {0, 1, 2}) {
            std::vector<std::uint64_t> shuffled = random.permutation(n);
            std::vector<std::uint64_t> controls(shuffled.begin(), shuffled.begin() + nc);
            std::vector<std::uint64_t> control_values = make_control_values(nc);
            gates.push_back(fac(random.uniform() * std::numbers::pi * 2, controls, control_values));
        }
    };
    auto single_target = [&](auto fac) {
        for (auto nc : {0, 1, 2}) {
            std::vector<std::uint64_t> shuffled = random.permutation(n);
            std::uint64_t target = shuffled[0];
            std::vector<std::uint64_t> controls(shuffled.begin() + 1, shuffled.begin() + 1 + nc);
            std::vector<std::uint64_t> control_values = make_control_values(nc);
            gates.push_back(fac(target, controls, control_values));
        }
    };
    auto single_target_rotation = [&](auto fac) {
        for (auto nc : {0, 1, 2}) {
            std::vector<std::uint64_t> shuffled = random.permutation(n);
            std::uint64_t target = shuffled[0];
            std::vector<std::uint64_t> controls(shuffled.begin() + 1, shuffled.begin() + 1 + nc);
            std::vector<std::uint64_t> control_values = make_control_values(nc);
            gates.push_back(
                fac(target, random.uniform() * std::numbers::pi * 2, controls, control_values));
        }
    };
    auto single_target_rotation2 = [&](auto fac) {
        for (auto nc : {0, 1, 2}) {
            std::vector<std::uint64_t> shuffled = random.permutation(n);
            std::uint64_t target = shuffled[0];
            std::vector<std::uint64_t> controls(shuffled.begin() + 1, shuffled.begin() + 1 + nc);
            std::vector<std::uint64_t> control_values = make_control_values(nc);
            gates.push_back(fac(target,
                                random.uniform() * std::numbers::pi * 2,
                                random.uniform() * std::numbers::pi * 2,
                                controls,
                                control_values));
        }
    };
    auto single_target_rotation3 = [&](auto fac) {
        for (auto nc : {0, 1, 2}) {
            std::vector<std::uint64_t> shuffled = random.permutation(n);
            std::uint64_t target = shuffled[0];
            std::vector<std::uint64_t> controls(shuffled.begin() + 1, shuffled.begin() + 1 + nc);
            std::vector<std::uint64_t> control_values = make_control_values(nc);
            gates.push_back(fac(target,
                                random.uniform() * std::numbers::pi * 2,
                                random.uniform() * std::numbers::pi * 2,
                                random.uniform() * std::numbers::pi * 2,
                                controls,
                                control_values));
        }
    };
    auto double_target = [&](auto fac) {
        for (auto nc : {0, 1, 2}) {
            std::vector<std::uint64_t> shuffled = random.permutation(n);
            std::uint64_t target0 = shuffled[0];
            std::uint64_t target1 = shuffled[1];
            std::vector<std::uint64_t> controls(shuffled.begin() + 2, shuffled.begin() + 2 + nc);
            std::vector<std::uint64_t> control_values = make_control_values(nc);
            gates.push_back(fac(target0, target1, controls, control_values));
        }
    };
    auto dense_matrix = [&](auto fac) {
        for (auto nt : {0, 1, 2, 3}) {
            for (auto nc : {0, 1, 2}) {
                if (nt + nc > static_cast<int>(n)) continue;
                std::vector<std::uint64_t> shuffled = random.permutation(n);
                std::vector<uint64_t> targets(shuffled.begin(), shuffled.begin() + nt);
                std::vector<std::uint64_t> controls(shuffled.begin() + nt,
                                                    shuffled.begin() + nt + nc);
                ComplexMatrix mat(1 << nt, 1 << nt);
                for (auto i : std::views::iota(0, 1 << nt)) {
                    for (auto j : std::views::iota(0, 1 << nt)) {
                        mat(i, j) = StdComplex(random.uniform() * 2 - 1, random.uniform() * 2 - 1);
                    }
                }
                std::vector<std::uint64_t> control_values = make_control_values(nc);
                gates.push_back(fac(targets, mat, controls, control_values, false));
            }
        }
    };
    auto sparse_matrix = [&](auto fac) {
        for (auto nt : {0, 1, 2, 3}) {
            for (auto nc : {0, 1, 2}) {
                if (nt + nc > static_cast<int>(n)) continue;
                std::vector<std::uint64_t> shuffled = random.permutation(n);
                std::vector<uint64_t> targets(shuffled.begin(), shuffled.begin() + nt);
                std::vector<std::uint64_t> controls(shuffled.begin() + nt,
                                                    shuffled.begin() + nt + nc);
                SparseComplexMatrix mat(1 << nt, 1 << nt);
                for (auto i : std::views::iota(0, 1 << nt)) {
                    for (auto j : std::views::iota(0, 1 << nt)) {
                        if (random.uniform() < .5) {
                            mat.insert(i, j) =
                                StdComplex(random.uniform() * 2 - 1, random.uniform() * 2 - 1);
                        }
                    }
                }
                std::vector<std::uint64_t> control_values = make_control_values(nc);
                gates.push_back(fac(targets, mat, controls, control_values));
            }
        }
    };
    gates.push_back(gate::I<Prec>());
    none_target_rotation(gate::GlobalPhase<Prec>);
    single_target(gate::X<Prec>);
    single_target(gate::Y<Prec>);
    single_target(gate::Z<Prec>);
    single_target(gate::H<Prec>);
    single_target(gate::S<Prec>);
    single_target(gate::Sdag<Prec>);
    single_target(gate::T<Prec>);
    single_target(gate::Tdag<Prec>);
    single_target(gate::SqrtX<Prec>);
    single_target(gate::SqrtXdag<Prec>);
    single_target(gate::SqrtY<Prec>);
    single_target(gate::SqrtYdag<Prec>);
    single_target(gate::P0<Prec>);
    single_target(gate::P1<Prec>);
    single_target_rotation(gate::RX<Prec>);
    single_target_rotation(gate::RY<Prec>);
    single_target_rotation(gate::RZ<Prec>);
    single_target_rotation(gate::U1<Prec>);
    single_target_rotation2(gate::U2<Prec>);
    single_target_rotation3(gate::U3<Prec>);
    double_target(gate::Swap<Prec>);
    double_target(gate::Ecr<Prec>);
    dense_matrix(gate::DenseMatrix<Prec, Space>);
    sparse_matrix(gate::SparseMatrix<Prec, Space>);
    gates.push_back(gate::Pauli<Prec>(PauliOperator<Prec>("X 0 Y 2", random.uniform())));
    gates.push_back(gate::Pauli<Prec>(PauliOperator<Prec>("Z 0", random.uniform())));
    gates.push_back(gate::Pauli<Prec>(PauliOperator<Prec>("Z 3", random.uniform()), {1}));
    gates.push_back(gate::Pauli<Prec>(PauliOperator<Prec>("Z 1", random.uniform()), {0, 3}));
    gates.push_back(gate::PauliRotation<Prec>(PauliOperator<Prec>("X 0 Y 2", random.uniform()),
                                              random.uniform() * std::numbers::pi * 2));
    gates.push_back(gate::PauliRotation<Prec>(PauliOperator<Prec>("Z 0", random.uniform()),
                                              random.uniform() * std::numbers::pi * 2));
    gates.push_back(gate::PauliRotation<Prec>(PauliOperator<Prec>("Z 3", random.uniform()),
                                              random.uniform() * std::numbers::pi * 2,
                                              {1}));
    gates.push_back(gate::PauliRotation<Prec>(PauliOperator<Prec>("Z 1", random.uniform()),
                                              random.uniform() * std::numbers::pi * 2,
                                              {0, 3}));
    for (auto&& g1 : gates) {
        for (auto&& g2 : gates) {
            auto state1 = StateVector<Prec, Space>::Haar_random_state(n);
            auto state2 = state1.copy();
            auto [mg, phase] = merge_gate<Prec, Space>(g1, g2);
            g1->update_quantum_state(state1);
            g2->update_quantum_state(state1);
            mg->update_quantum_state(state2);
            state2.multiply_coef(std::polar(1., phase));
            ASSERT_TRUE(same_state(state1, state2));
        }
    }
}

TYPED_TEST(MergeGateTest, MergeGate) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    merge_gate_test<Prec, Space>();
}

TYPED_TEST(MergeGateTest, LocalGateOnEitherSideOfControlledDenseMatrix) {
    constexpr auto P = TestFixture::Prec;
    constexpr auto S = TestFixture::Space;
    const auto fourier = [](int dimension) {
        ComplexMatrix matrix(dimension, dimension);
        for (int i = 0; i < dimension; ++i) {
            for (int j = 0; j < dimension; ++j) {
                matrix(i, j) = std::polar(1. / std::sqrt(dimension),
                                          2 * std::numbers::pi * i * j / dimension + .13 * j);
            }
        }
        return matrix;
    };
    const auto large = gate::DenseMatrix<P, S>({5, 0, 3, 2}, fourier(16), {8, 1}, {1, 0});
    const auto input = StateVector<P, S>::Haar_random_state(9, 42);
    constexpr double tolerance = P == Precision::F16 ? 1e-3 : P == Precision::BF16 ? 1e-2 : eps<P>;
    // Control 1 selects disjoint sectors. Control 3 is a target of large, so order matters.
    for (std::uint64_t control : {1ULL, 3ULL}) {
        const auto small = gate::DenseMatrix<P, S>({6, 2}, fourier(4), {8, 4, control}, {1, 0, 1});
        for (bool small_first : {false, true}) {
            const auto& first = small_first ? small : large;
            const auto& second = small_first ? large : small;
            auto expected = input.copy();
            first->update_quantum_state(expected);
            second->update_quantum_state(expected);

            const auto [merged, phase] = merge_gate<P, S>(first, second);
            EXPECT_EQ(merged->control_qubit_mask(), 1ULL << 8);
            EXPECT_EQ(merged->control_value_mask(), 1ULL << 8);
            auto actual = input.copy();
            merged->update_quantum_state(actual);
            actual.multiply_coef(std::polar(1., phase));
            EXPECT_TRUE(same_state(expected, actual, tolerance));
        }
    }
}
