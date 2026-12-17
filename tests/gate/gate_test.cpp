#include <gtest/gtest.h>

#include <Eigen/Core>
#include <functional>
#include <limits>
#include <scaluq/gate/gate_factory.hpp>

#include "../test_environment.hpp"
#include "../util/util.hpp"

using namespace scaluq;

template <typename T>
class GateTest : public FixtureBase<T> {};
TYPED_TEST_SUITE(GateTest, TestTypes, NameGenerator);

TYPED_TEST(GateTest, DenseMatrixInverseChecksInvertibility) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    ComplexMatrix matrix(2, 2);
    matrix << StdComplex(1, 1), StdComplex(0, 1), 0., 2.;
    auto dense_gate = gate::DenseMatrix<Prec, Space>({1}, matrix, {0});
    auto state = StateVector<Prec, Space>::Haar_random_state(2, 17);
    const auto initial = state.get_amplitudes();
    dense_gate->update_quantum_state(state);
    dense_gate->get_inverse()->update_quantum_state(state);
    const auto actual = state.get_amplitudes();
    for (std::uint64_t i = 0; i < actual.size(); ++i) {
        check_near<Prec>(actual[i], initial[i]);
    }
    matrix << 1., 2., 2., 4.;
    EXPECT_THROW(static_cast<void>(gate::DenseMatrix<Prec, Space>({0}, matrix)->get_inverse()),
                 std::runtime_error);
}

TYPED_TEST(GateTest, GetInversePreservesGateTypeAndDowncast) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;

    EXPECT_EQ(Gate<Prec>(gate::I<Prec>()->get_inverse()).gate_type(), GateType::I);
    EXPECT_EQ(Gate<Prec>(gate::GlobalPhase<Prec>(0.5)->get_inverse()).gate_type(),
              GateType::GlobalPhase);
    EXPECT_EQ(Gate<Prec>(gate::X<Prec>(0)->get_inverse()).gate_type(), GateType::X);
    EXPECT_EQ(Gate<Prec>(gate::Y<Prec>(0)->get_inverse()).gate_type(), GateType::Y);
    EXPECT_EQ(Gate<Prec>(gate::Z<Prec>(0)->get_inverse()).gate_type(), GateType::Z);
    EXPECT_EQ(Gate<Prec>(gate::H<Prec>(0)->get_inverse()).gate_type(), GateType::H);

    Gate<Prec> s_inv = gate::S<Prec>(0)->get_inverse();
    EXPECT_EQ(s_inv.gate_type(), GateType::Sdag);
    EXPECT_NO_THROW(static_cast<void>(SdagGate<Prec>(s_inv)));

    Gate<Prec> sdag_inv = gate::Sdag<Prec>(0)->get_inverse();
    EXPECT_EQ(sdag_inv.gate_type(), GateType::S);
    EXPECT_NO_THROW(static_cast<void>(SGate<Prec>(sdag_inv)));

    Gate<Prec> t_inv = gate::T<Prec>(0)->get_inverse();
    EXPECT_EQ(t_inv.gate_type(), GateType::Tdag);
    EXPECT_NO_THROW(static_cast<void>(TdagGate<Prec>(t_inv)));

    Gate<Prec> tdag_inv = gate::Tdag<Prec>(0)->get_inverse();
    EXPECT_EQ(tdag_inv.gate_type(), GateType::T);
    EXPECT_NO_THROW(static_cast<void>(TGate<Prec>(tdag_inv)));

    EXPECT_EQ(Gate<Prec>(gate::SqrtX<Prec>(0)->get_inverse()).gate_type(), GateType::SqrtXdag);
    EXPECT_EQ(Gate<Prec>(gate::SqrtXdag<Prec>(0)->get_inverse()).gate_type(), GateType::SqrtX);
    EXPECT_EQ(Gate<Prec>(gate::SqrtY<Prec>(0)->get_inverse()).gate_type(), GateType::SqrtYdag);
    EXPECT_EQ(Gate<Prec>(gate::SqrtYdag<Prec>(0)->get_inverse()).gate_type(), GateType::SqrtY);

    Gate<Prec> rx_inv = gate::RX<Prec>(0, 0.25)->get_inverse();
    EXPECT_EQ(rx_inv.gate_type(), GateType::RX);
    EXPECT_NEAR(RXGate<Prec>(rx_inv)->angle(), -0.25, eps<Prec>);

    EXPECT_EQ(Gate<Prec>(gate::RY<Prec>(0, 0.25)->get_inverse()).gate_type(), GateType::RY);
    EXPECT_EQ(Gate<Prec>(gate::RZ<Prec>(0, 0.25)->get_inverse()).gate_type(), GateType::RZ);
    EXPECT_EQ(Gate<Prec>(gate::U1<Prec>(0, 0.25)->get_inverse()).gate_type(), GateType::U1);
    EXPECT_EQ(Gate<Prec>(gate::U2<Prec>(0, 0.25, 0.5)->get_inverse()).gate_type(), GateType::U2);
    EXPECT_EQ(Gate<Prec>(gate::U3<Prec>(0, 0.25, 0.5, 0.75)->get_inverse()).gate_type(),
              GateType::U3);
    EXPECT_EQ(Gate<Prec>(gate::CX<Prec>(0, 1)->get_inverse()).gate_type(), GateType::X);
    EXPECT_EQ(Gate<Prec>(gate::CZ<Prec>(0, 1)->get_inverse()).gate_type(), GateType::Z);
    EXPECT_EQ(Gate<Prec>(gate::Swap<Prec>(0, 1)->get_inverse()).gate_type(), GateType::Swap);
    EXPECT_EQ(Gate<Prec>(gate::Ecr<Prec>(0, 1)->get_inverse()).gate_type(), GateType::Ecr);
    if constexpr (Prec == Precision::F32 || Prec == Precision::F64) {
        EXPECT_EQ(Gate<Prec>(gate::Permutation<Prec, Space>({1, 0})->get_inverse()).gate_type(),
                  GateType::Permutation);
    }
    EXPECT_EQ(
        Gate<Prec>(gate::Pauli<Prec>(PauliOperator<Prec>("X 0 Z 1"))->get_inverse()).gate_type(),
        GateType::Pauli);
    EXPECT_EQ(
        Gate<Prec>(gate::PauliRotation<Prec>(PauliOperator<Prec>("X 0 Z 1"), 0.5)->get_inverse())
            .gate_type(),
        GateType::PauliRotation);
    EXPECT_EQ(Gate<Prec>(gate::DenseMatrix<Prec, Space>({0}, make_H())->get_inverse()).gate_type(),
              GateType::DenseMatrix);
    EXPECT_EQ(Gate<Prec>(gate::Probabilistic<Prec>({0.5, 0.5}, {gate::X<Prec>(0), gate::S<Prec>(0)})
                             ->get_inverse())
                  .gate_type(),
              GateType::Probabilistic);
}

TYPED_TEST(GateTest, SparseMatrixInverseChecksInvertibility) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    ComplexMatrix matrix(2, 2);
    matrix << StdComplex(1, 1), StdComplex(0, 1), 0., 2.;
    auto sparse_gate = gate::SparseMatrix<Prec, Space>({1}, matrix.sparseView(), {0});
    auto state = StateVector<Prec, Space>::Haar_random_state(2, 17);
    const auto initial = state.get_amplitudes();
    sparse_gate->update_quantum_state(state);
    auto inverse = sparse_gate->get_inverse();
    EXPECT_EQ(Gate<Prec>(inverse).gate_type(), GateType::DenseMatrix);
    using DenseImpl = scaluq::internal::DenseMatrixGateImpl<Prec, Space>;
    EXPECT_NE(std::dynamic_pointer_cast<const DenseImpl>(inverse), nullptr);
    inverse->update_quantum_state(state);
    const auto actual = state.get_amplitudes();
    for (std::uint64_t i = 0; i < actual.size(); ++i) {
        check_near<Prec>(actual[i], initial[i]);
    }
    matrix << 1., 2., 2., 4.;
    EXPECT_THROW(
        static_cast<void>(gate::SparseMatrix<Prec, Space>({0}, matrix.sparseView())->get_inverse()),
        std::runtime_error);
    EXPECT_THROW(
        static_cast<void>(
            gate::SparseMatrix<Prec, Space>({0}, SparseComplexMatrix(0, 0))->get_inverse()),
        std::runtime_error);
    EXPECT_THROW(
        static_cast<void>(
            gate::SparseMatrix<Prec, Space>({0}, SparseComplexMatrix(2, 3))->get_inverse()),
        std::runtime_error);
    const ComplexMatrix wrong_dimension = ComplexMatrix::Identity(4, 4);
    EXPECT_THROW(
        static_cast<void>(
            gate::SparseMatrix<Prec, Space>({0}, wrong_dimension.sparseView())->get_inverse()),
        std::runtime_error);
    ComplexMatrix inf_matrix = ComplexMatrix::Identity(2, 2);
    inf_matrix(0, 0) = std::numeric_limits<double>::infinity();
    EXPECT_THROW(static_cast<void>(
                     gate::SparseMatrix<Prec, Space>({0}, inf_matrix.sparseView())->get_inverse()),
                 std::runtime_error);
    ComplexMatrix nan_matrix = ComplexMatrix::Identity(2, 2);
    nan_matrix(0, 0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(static_cast<void>(
                     gate::SparseMatrix<Prec, Space>({0}, nan_matrix.sparseView())->get_inverse()),
                 std::runtime_error);
    if constexpr (Prec == Precision::F32) {
        // The inverse is finite in double but overflows the returned gate's float storage.
        ComplexMatrix small(2, 2);
        small << 1e-33, 1e-33, 1e-33, 1.000001e-33;
        EXPECT_THROW(static_cast<void>(
                         gate::SparseMatrix<Prec, Space>({0}, small.sparseView())->get_inverse()),
                     std::runtime_error);
    }
    if constexpr (Prec == Precision::F16 || Prec == Precision::BF16) {
        // Keep the inputs normal while making the inverse overflow half precision.
        constexpr double value = Prec == Precision::F16 ? 1e-4 : 1e-37;
        ComplexMatrix small(2, 2);
        small << value, value, value, value * (1.0 + 1.0 / 64.0);
        EXPECT_THROW(static_cast<void>(
                         gate::SparseMatrix<Prec, Space>({0}, small.sparseView())->get_inverse()),
                     std::runtime_error);
    }
}

template <Precision Prec, ExecutionSpace Space, Gate<Prec> (*QuantumGateConstructor)()>
void run_random_gate_apply(std::uint64_t n_qubits) {
    const int dim = 1ULL << n_qubits;

    ComplexVector test_state = ComplexVector::Zero(dim);
    for (int repeat = 0; repeat < 10; repeat++) {
        auto state = StateVector<Prec, Space>::Haar_random_state(n_qubits);
        auto state_cp = state.get_amplitudes();
        for (int i = 0; i < dim; i++) {
            test_state[i] = state_cp[i];
        }

        const Gate<Prec> gate = QuantumGateConstructor();
        gate->update_quantum_state(state);
        state_cp = state.get_amplitudes();

        for (int i = 0; i < dim; i++) {
            check_near<Prec>(state_cp[i], test_state[i]);
        }
    }
}

template <Precision Prec,
          ExecutionSpace Space,
          Gate<Prec> (*QuantumGateConstructor)(
              double, const std::vector<std::uint64_t>&, std::vector<std::uint64_t>)>
void run_random_gate_apply(std::uint64_t n_qubits) {
    const int dim = 1ULL << n_qubits;
    Random random;

    ComplexVector test_state = ComplexVector::Zero(dim);
    for (int repeat = 0; repeat < 10; repeat++) {
        auto state = StateVector<Prec, Space>::Haar_random_state(n_qubits);
        auto state_cp = state.get_amplitudes();
        for (int i = 0; i < dim; i++) {
            test_state[i] = state_cp[i];
        }

        const double angle = std::numbers::pi * random.uniform();
        const Gate<Prec> gate = QuantumGateConstructor(angle, {}, {});
        gate->update_quantum_state(state);
        state_cp = state.get_amplitudes();

        test_state = std::polar(1., angle) * test_state;

        for (int i = 0; i < dim; i++) {
            check_near<Prec>(state_cp[i], test_state[i]);
        }
    }
}

template <Precision Prec,
          ExecutionSpace Space,
          Gate<Prec> (*QuantumGateConstructor)(
              std::uint64_t, const std::vector<std::uint64_t>&, std::vector<std::uint64_t>)>
void run_random_gate_apply(std::uint64_t n_qubits, std::function<ComplexMatrix()> matrix_factory) {
    const auto matrix = matrix_factory();
    const int dim = 1ULL << n_qubits;
    Random random;

    ComplexVector test_state = ComplexVector::Zero(dim);
    for (int repeat = 0; repeat < 10; repeat++) {
        auto state = StateVector<Prec, Space>::Haar_random_state(n_qubits);
        auto state_cp = state.get_amplitudes();
        for (int i = 0; i < dim; i++) {
            test_state[i] = state_cp[i];
        }

        const std::uint64_t target = random.int64() % n_qubits;
        const Gate<Prec> gate = QuantumGateConstructor(target, {}, {});
        gate->update_quantum_state(state);
        state_cp = state.get_amplitudes();

        test_state = get_expanded_eigen_matrix_with_identity(target, matrix, n_qubits) * test_state;

        for (int i = 0; i < dim; i++) {
            check_near<Prec>(state_cp[i], test_state[i]);
        }
    }
}

template <Precision Prec,
          ExecutionSpace Space,
          Gate<Prec> (*QuantumGateConstructor)(
              std::uint64_t, double, const std::vector<std::uint64_t>&, std::vector<std::uint64_t>)>
void run_random_gate_apply(std::uint64_t n_qubits,
                           std::function<ComplexMatrix(double)> matrix_factory) {
    const int dim = 1ULL << n_qubits;
    Random random;

    ComplexVector test_state = ComplexVector::Zero(dim);
    for (int repeat = 0; repeat < 10; repeat++) {
        auto state = StateVector<Prec, Space>::Haar_random_state(n_qubits);
        auto state_cp = state.get_amplitudes();
        for (int i = 0; i < dim; i++) {
            test_state[i] = state_cp[i];
        }

        const double angle = std::numbers::pi * random.uniform();
        const auto matrix = matrix_factory(angle);
        const std::uint64_t target = random.int64() % n_qubits;
        const Gate<Prec> gate = QuantumGateConstructor(target, angle, {}, {});
        gate->update_quantum_state(state);
        state_cp = state.get_amplitudes();

        test_state = get_expanded_eigen_matrix_with_identity(target, matrix, n_qubits) * test_state;

        for (int i = 0; i < dim; i++) {
            check_near<Prec>(state_cp[i], test_state[i]);
        }
    }
}

template <Precision Prec, ExecutionSpace Space>
void run_random_gate_apply_IBMQ(
    std::uint64_t n_qubits, std::function<ComplexMatrix(double, double, double)> matrix_factory) {
    const int dim = 1ULL << n_qubits;
    Random random;

    ComplexVector test_state = ComplexVector::Zero(dim);
    for (int repeat = 0; repeat < 10; repeat++) {
        auto state = StateVector<Prec, Space>::Haar_random_state(n_qubits);
        auto state_cp = state.get_amplitudes();
        for (int gate_type = 0; gate_type < 3; gate_type++) {
            for (int i = 0; i < dim; i++) {
                test_state[i] = state_cp[i];
            }

            double theta = std::numbers::pi * random.uniform();
            double phi = std::numbers::pi * random.uniform();
            double lambda = std::numbers::pi * random.uniform();
            if (gate_type == 0) {
                theta = 0;
                phi = 0;
            } else if (gate_type == 1) {
                theta = std::numbers::pi / 2;
            }
            const auto matrix = matrix_factory(theta, phi, lambda);
            const std::uint64_t target = random.int64() % n_qubits;
            Gate<Prec> gate;
            if (gate_type == 0) {
                gate = gate::U1<Prec>(target, lambda, {}, {});
            } else if (gate_type == 1) {
                gate = gate::U2<Prec>(target, phi, lambda, {}, {});
            } else {
                gate = gate::U3<Prec>(target, theta, phi, lambda, {}, {});
            }
            gate->update_quantum_state(state);
            state_cp = state.get_amplitudes();

            test_state =
                get_expanded_eigen_matrix_with_identity(target, matrix, n_qubits) * test_state;

            for (int i = 0; i < dim; i++) {
                check_near<Prec>(state_cp[i], test_state[i]);
            }
        }
    }
}

template <Precision Prec, ExecutionSpace Space>
void run_random_gate_apply_two_target(std::uint64_t n_qubits) {
    const int dim = 1ULL << n_qubits;
    Random random;

    ComplexVector test_state = ComplexVector::Zero(dim);
    std::function<ComplexMatrix(std::uint64_t, std::uint64_t, std::uint64_t)> func_eig;
    for (int repeat = 0; repeat < 10; repeat++) {
        auto state = StateVector<Prec, Space>::Haar_random_state(n_qubits);
        for (int g = 0; g < 2; g++) {
            Gate<Prec> gate;
            auto state_cp = state.get_amplitudes();
            for (int i = 0; i < dim; i++) {
                test_state[i] = state_cp[i];
            }

            std::uint64_t target = random.int64() % n_qubits;
            std::uint64_t control = random.int64() % n_qubits;
            if (target == control) target = (target + 1) % n_qubits;
            if (g == 0) {
                gate = gate::CX<Prec>(control, target);
                func_eig = get_eigen_matrix_full_qubit_CX;
            } else {
                gate = gate::CZ<Prec>(control, target);
                func_eig = get_eigen_matrix_full_qubit_CZ;
            }
            gate->update_quantum_state(state);
            state_cp = state.get_amplitudes();

            ComplexMatrix test_mat = func_eig(control, target, n_qubits);
            test_state = test_mat * test_state;

            for (int i = 0; i < dim; i++) {
                check_near<Prec>(state_cp[i], test_state[i]);
            }
        }
    }

    for (int repeat = 0; repeat < 10; repeat++) {
        auto state = StateVector<Prec, Space>::Haar_random_state(n_qubits);
        auto state_cp = state.get_amplitudes();
        for (int i = 0; i < dim; i++) {
            test_state[i] = state_cp[i];
        }

        std::uint64_t target1 = random.int64() % n_qubits;
        std::uint64_t target2 = random.int64() % n_qubits;
        if (target1 == target2) target1 = (target1 + 1) % n_qubits;
        auto gate = gate::Swap<Prec>(target1, target2);
        gate->update_quantum_state(state);
        state_cp = state.get_amplitudes();

        ComplexMatrix test_mat = get_eigen_matrix_full_qubit_Swap(target1, target2, n_qubits);
        test_state = test_mat * test_state;

        for (int i = 0; i < dim; i++) {
            check_near<Prec>(state_cp[i], test_state[i]);
        }
    }

    for (int repeat = 0; repeat < 10; repeat++) {
        auto state = StateVector<Prec, Space>::Haar_random_state(n_qubits);
        auto state_cp = state.get_amplitudes();
        for (int i = 0; i < dim; i++) {
            test_state[i] = state_cp[i];
        }

        std::uint64_t physical_control = random.int64() % n_qubits;
        std::uint64_t physical_target = random.int64() % n_qubits;
        if (physical_control == physical_target)
            physical_control = (physical_control + 1) % n_qubits;
        auto gate = gate::Ecr<Prec>(physical_control, physical_target);
        gate->update_quantum_state(state);
        state_cp = state.get_amplitudes();

        ComplexMatrix test_mat =
            get_eigen_matrix_full_qubit_Ecr(physical_control, physical_target, n_qubits);
        test_state = test_mat * test_state;

        for (int i = 0; i < dim; i++) {
            check_near<Prec>(state_cp[i], test_state[i]);
        }
    }
}

template <Precision Prec, ExecutionSpace Space>
void run_random_gate_apply_none_dense(std::uint64_t n_qubits) {
    const std::uint64_t dim = 1ULL << n_qubits;
    const std::uint64_t max_repeat = 10;
    Eigen::Matrix<StdComplex, 1, 1, Eigen::RowMajor> U;
    Random random;
    for (std::uint64_t rep = 0; rep < max_repeat; rep++) {
        StateVector state = StateVector<Prec, Space>::Haar_random_state(n_qubits);
        auto state_cp = state.get_amplitudes();
        ComplexVector test_state = ComplexVector::Zero(dim);
        for (std::uint64_t i = 0; i < dim; i++) {
            test_state[i] = state_cp[i];
        }
        std::vector<std::uint64_t> target_list = {};
        auto re = random.uniform();
        auto im = random.uniform();
        auto val = StdComplex(re, im);
        double norm = std::sqrt(std::norm(val));
        U(0, 0) = val / norm;
        // matは全ての要素がval/normの対角行列
        ComplexMatrix mat = ComplexMatrix::Identity(dim, dim);
        mat *= val / norm;
        std::vector<std::uint64_t> control_list = {};
        Gate<Prec> dense_gate = gate::DenseMatrix<Prec, Space>(target_list, U, control_list);
        dense_gate->update_quantum_state(state);
        test_state = mat * test_state;
        state_cp = state.get_amplitudes();
        for (std::uint64_t i = 0; i < dim; i++) {
            check_near<Prec>(state_cp[i], test_state[i]);
        }
    }
}

template <Precision Prec, ExecutionSpace Space>
void run_random_gate_apply_single_dense(std::uint64_t n_qubits) {
    const std::uint64_t dim = 1ULL << n_qubits;
    const std::uint64_t max_repeat = 10;

    Eigen::Matrix<StdComplex, 2, 2, Eigen::RowMajor> U;
    std::uint64_t target;
    Random random;
    for (std::uint64_t rep = 0; rep < max_repeat; rep++) {
        StateVector state = StateVector<Prec, Space>::Haar_random_state(n_qubits);
        auto state_cp = state.get_amplitudes();
        ComplexVector test_state = ComplexVector::Zero(dim);
        for (std::uint64_t i = 0; i < dim; i++) {
            test_state[i] = state_cp[i];
        }
        target = random.int64() % n_qubits;
        std::vector<std::uint64_t> target_list = {target};
        U = get_eigen_matrix_random_one_target_unitary();
        ComplexMatrix mat(U.rows(), U.cols());
        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 2; j++) {
                mat(i, j) = U(i, j);
            }
        }
        std::vector<std::uint64_t> control_list = {};
        Gate<Prec> dense_gate = gate::DenseMatrix<Prec, Space>(target_list, mat, control_list);
        dense_gate->update_quantum_state(state);
        test_state = get_expanded_eigen_matrix_with_identity(target, U, n_qubits) * test_state;
        state_cp = state.get_amplitudes();
        for (std::uint64_t i = 0; i < dim; i++) {
            check_near<Prec>(state_cp[i], test_state[i]);
        }
    }
}

template <Precision Prec, ExecutionSpace Space>
void run_random_gate_apply_general_dense(std::uint64_t n_qubits) {
    const std::uint64_t dim = 1ULL << n_qubits;
    const std::uint64_t max_repeat = 10;

    ComplexVector test_state = ComplexVector::Zero(dim);
    Eigen::Matrix<StdComplex, 2, 2, Eigen::RowMajor> U1, U2, U3;
    std::vector<std::uint64_t> targets(3);
    std::vector<std::uint64_t> index_list;
    std::random_device seed_gen;
    std::mt19937 engine(seed_gen());
    for (std::uint64_t i = 0; i < n_qubits; i++) {
        index_list.push_back(i);
    }
    // general single
    {
        for (std::uint64_t rep = 0; rep < max_repeat; rep++) {
            StateVector<Prec, Space> state = StateVector<Prec, Space>::Haar_random_state(n_qubits);
            auto state_cp = state.get_amplitudes();
            for (std::uint64_t i = 0; i < dim; i++) {
                test_state[i] = state_cp[i];
            }
            U1 = get_eigen_matrix_random_one_target_unitary();
            std::shuffle(index_list.begin(), index_list.end(), engine);
            targets[0] = index_list[0];
            test_state =
                get_expanded_eigen_matrix_with_identity(targets[0], U1, n_qubits) * test_state;
            std::vector<std::uint64_t> target_list = {targets[0]};
            std::vector<std::uint64_t> control_list = {};
            Gate<Prec> dense_gate = gate::DenseMatrix<Prec, Space>(target_list, U1, control_list);
            dense_gate->update_quantum_state(state);
            state_cp = state.get_amplitudes();
            for (std::uint64_t i = 0; i < dim; i++) {
                check_near<Prec>(state_cp[i], test_state[i]);
            }
        }
    }
    // general double
    {
        Eigen::Matrix<StdComplex, 4, 4, Eigen::RowMajor> Umerge;
        for (std::uint64_t rep = 0; rep < max_repeat; rep++) {
            StateVector<Prec, Space> state = StateVector<Prec, Space>::Haar_random_state(n_qubits);
            auto state_cp = state.get_amplitudes();
            for (std::uint64_t i = 0; i < dim; i++) {
                test_state[i] = state_cp[i];
            }
            U1 = get_eigen_matrix_random_one_target_unitary();
            U2 = get_eigen_matrix_random_one_target_unitary();

            std::shuffle(index_list.begin(), index_list.end(), engine);
            targets[0] = index_list[0];
            targets[1] = index_list[1];
            Umerge = scaluq::internal::kronecker_product(U2, U1);
            test_state = get_expanded_eigen_matrix_with_identity(targets[1], U2, n_qubits) *
                         get_expanded_eigen_matrix_with_identity(targets[0], U1, n_qubits) *
                         test_state;
            std::vector<std::uint64_t> target_list = {targets[0], targets[1]};
            std::vector<std::uint64_t> control_list = {};
            Gate<Prec> dense_gate =
                gate::DenseMatrix<Prec, Space>(target_list, Umerge, control_list);
            dense_gate->update_quantum_state(state);
            state_cp = state.get_amplitudes();
            for (std::uint64_t i = 0; i < dim; i++) {
                check_near<Prec>(state_cp[i], test_state[i]);
            }
        }
    }
    // general triple
    {
        Eigen::Matrix<StdComplex, 8, 8, Eigen::RowMajor> Umerge;
        for (std::uint64_t rep = 0; rep < max_repeat; rep++) {
            StateVector<Prec, Space> state = StateVector<Prec, Space>::Haar_random_state(n_qubits);
            auto state_cp = state.get_amplitudes();
            for (std::uint64_t i = 0; i < dim; i++) {
                test_state[i] = state_cp[i];
            }
            U1 = get_eigen_matrix_random_one_target_unitary();
            U2 = get_eigen_matrix_random_one_target_unitary();
            U3 = get_eigen_matrix_random_one_target_unitary();

            std::shuffle(index_list.begin(), index_list.end(), engine);
            targets[0] = index_list[0];
            targets[1] = index_list[1];
            targets[2] = index_list[2];
            Umerge = scaluq::internal::kronecker_product(
                U3, scaluq::internal::kronecker_product(U2, U1));

            test_state = get_expanded_eigen_matrix_with_identity(targets[2], U3, n_qubits) *
                         get_expanded_eigen_matrix_with_identity(targets[1], U2, n_qubits) *
                         get_expanded_eigen_matrix_with_identity(targets[0], U1, n_qubits) *
                         test_state;
            std::vector<std::uint64_t> target_list = {targets[0], targets[1], targets[2]};
            std::vector<std::uint64_t> control_list = {};
            Gate<Prec> dense_gate =
                gate::DenseMatrix<Prec, Space>(target_list, Umerge, control_list);
            dense_gate->update_quantum_state(state);
            state_cp = state.get_amplitudes();
            for (std::uint64_t i = 0; i < dim; i++) {
                check_near<Prec>(state_cp[i], test_state[i]);
            }
        }
    }
}

template <Precision Prec, ExecutionSpace Space>
void run_specialized_dense_matrix_gate_apply(std::uint64_t n_qubits) {
    {
        auto state = StateVector<Prec, Space>::Haar_random_state(n_qubits);
        auto specialized_state = StateVector<Prec, Space>(n_qubits);
        specialized_state.load(state.get_amplitudes());

        ComplexMatrix matrix = get_eigen_matrix_random_one_target_unitary();
        auto dense_gate = gate::DenseMatrix<Prec, Space>({2}, matrix);
        auto specialized_gate = gate::DenseMatrix<Prec, Space>({2}, matrix);
        dense_gate->update_quantum_state(state);
        specialized_gate->update_quantum_state(specialized_state);
        auto amplitudes = state.get_amplitudes();
        auto specialized_amplitudes = specialized_state.get_amplitudes();
        for (std::uint64_t i = 0; i < amplitudes.size(); ++i) {
            check_near<Prec>(amplitudes[i], specialized_amplitudes[i]);
        }
    }
    {
        auto state = StateVector<Prec, Space>::Haar_random_state(n_qubits);
        auto specialized_state = StateVector<Prec, Space>(n_qubits);
        specialized_state.load(state.get_amplitudes());

        auto matrix0 = get_eigen_matrix_random_one_target_unitary();
        auto matrix1 = get_eigen_matrix_random_one_target_unitary();
        ComplexMatrix matrix = scaluq::internal::kronecker_product(matrix1, matrix0);
        auto dense_gate = gate::DenseMatrix<Prec, Space>({3, 1}, matrix);
        auto specialized_gate = gate::DenseMatrix<Prec, Space>({3, 1}, matrix);
        dense_gate->update_quantum_state(state);
        specialized_gate->update_quantum_state(specialized_state);
        auto amplitudes = state.get_amplitudes();
        auto specialized_amplitudes = specialized_state.get_amplitudes();
        for (std::uint64_t i = 0; i < amplitudes.size(); ++i) {
            check_near<Prec>(amplitudes[i], specialized_amplitudes[i]);
        }
    }
}

template <Precision Prec, ExecutionSpace Space>
void run_two_target_dense_matrix_simd_placements(std::uint64_t n_qubits) {
    ComplexMatrix matrix(4, 4);
    for (std::uint64_t row = 0; row < 4; ++row) {
        for (std::uint64_t col = 0; col < 4; ++col) {
            matrix(row, col) =
                StdComplex(0.03125 * static_cast<double>(1 + row * 4 + col),
                           0.015625 * (static_cast<double>(row) - static_cast<double>(col)));
        }
    }

    // Include the third in-register target bit used by FP32 AVX512.
    for (const std::vector<std::uint64_t>& targets : {std::vector<std::uint64_t>{3, 4},
                                                      std::vector<std::uint64_t>{2, 3},
                                                      std::vector<std::uint64_t>{0, 3},
                                                      std::vector<std::uint64_t>{1, 3},
                                                      std::vector<std::uint64_t>{0, 2},
                                                      std::vector<std::uint64_t>{1, 2},
                                                      std::vector<std::uint64_t>{0, 1}}) {
        auto state = StateVector<Prec, Space>::Haar_random_state(n_qubits);
        auto expected = state.get_amplitudes();
        const std::uint64_t target0_mask = 1ULL << targets[0];
        const std::uint64_t target1_mask = 1ULL << targets[1];
        const std::uint64_t target_mask = target0_mask | target1_mask;
        for (std::uint64_t compressed = 0; compressed < (1ULL << (n_qubits - 2)); ++compressed) {
            const std::uint64_t basis0 =
                scaluq::internal::insert_zero_at_mask_positions(compressed, target_mask);
            const std::uint64_t basis[4] = {
                basis0, basis0 | target0_mask, basis0 | target1_mask, basis0 | target_mask};
            const auto values = {
                expected[basis[0]], expected[basis[1]], expected[basis[2]], expected[basis[3]]};
            for (std::uint64_t row = 0; row < 4; ++row) {
                StdComplex result = 0;
                std::uint64_t col = 0;
                for (const auto& value : values) {
                    result += matrix(row, col++) * value;
                }
                expected[basis[row]] = result;
            }
        }

        gate::DenseMatrix<Prec, Space>(targets, matrix)->update_quantum_state(state);
        const auto actual = state.get_amplitudes();
        for (std::uint64_t i = 0; i < actual.size(); ++i) {
            check_near<Prec>(actual[i], expected[i]);
        }
    }
}

template <Precision Prec, ExecutionSpace Space>
void run_random_gate_apply_sparse(std::uint64_t n_qubits) {
    const std::uint64_t dim = 1ULL << n_qubits;
    const std::uint64_t max_repeat = 10;

    ComplexVector test_state = ComplexVector::Zero(dim);
    SparseComplexMatrix mat;
    std::vector<std::uint64_t> targets(3);
    std::vector<std::uint64_t> index_list;
    std::random_device seed_gen;
    std::mt19937 engine(seed_gen());
    Eigen::Matrix<StdComplex, 2, 2, Eigen::RowMajor> u1, u2, u3;
    Eigen::Matrix<StdComplex, 8, 8, Eigen::RowMajor> Umerge;
    for (std::uint64_t i = 0; i < n_qubits; i++) {
        index_list.push_back(i);
    }
    for (std::uint64_t rep = 0; rep < max_repeat; rep++) {
        StateVector<Prec, Space> state = StateVector<Prec, Space>::Haar_random_state(n_qubits);
        auto state_cp = state.get_amplitudes();
        for (std::uint64_t i = 0; i < dim; i++) {
            test_state[i] = state_cp[i];
        }
        std::shuffle(index_list.begin(), index_list.end(), engine);
        targets[0] = index_list[0];
        targets[1] = index_list[1];
        targets[2] = index_list[2];
        u1 = get_eigen_matrix_random_one_target_unitary();
        u2 = get_eigen_matrix_random_one_target_unitary();
        u3 = get_eigen_matrix_random_one_target_unitary();
        std::vector<std::uint64_t> target_list = {targets[0], targets[1], targets[2]};
        std::vector<std::uint64_t> control_list = {};

        test_state = get_expanded_eigen_matrix_with_identity(target_list[2], u3, n_qubits) *
                     get_expanded_eigen_matrix_with_identity(target_list[1], u2, n_qubits) *
                     get_expanded_eigen_matrix_with_identity(target_list[0], u1, n_qubits) *
                     test_state;

        Umerge =
            scaluq::internal::kronecker_product(u3, scaluq::internal::kronecker_product(u2, u1));
        mat = Umerge.sparseView();
        Gate<Prec> sparse_gate = gate::SparseMatrix<Prec, Space>(target_list, mat, control_list);
        sparse_gate->update_quantum_state(state);
        state_cp = state.get_amplitudes();
        for (std::uint64_t i = 0; i < dim; i++) {
            check_near<Prec>(state_cp[i], test_state[i]);
        }
    }
}

template <Precision Prec, ExecutionSpace Space>
void run_random_gate_apply_pauli(std::uint64_t n_qubits) {
    const std::uint64_t dim = 1ULL << n_qubits;
    Random random;
    ComplexVector test_state = ComplexVector::Zero(dim);
    ComplexMatrix matrix;

    // Test for PauliGate
    for (int repeat = 0; repeat < 10; repeat++) {
        StateVector<Prec, Space> state = StateVector<Prec, Space>::Haar_random_state(n_qubits);
        auto state_cp = state.get_amplitudes();
        auto state_bef = state.copy();

        for (std::uint64_t i = 0; i < dim; i++) {
            test_state[i] = state_cp[i];
        }

        std::vector<std::uint64_t> target_vec, pauli_id_vec;
        for (std::uint64_t target = 0; target < n_qubits; target++) {
            target_vec.emplace_back(target);
            pauli_id_vec.emplace_back(random.int64() % 4);
        }

        if (pauli_id_vec[0] == 0) {
            matrix = make_I();
        } else if (pauli_id_vec[0] == 1) {
            matrix = make_X();
        } else if (pauli_id_vec[0] == 2) {
            matrix = make_Y();
        } else if (pauli_id_vec[0] == 3) {
            matrix = make_Z();
        }
        for (int i = 1; i < (int)n_qubits; i++) {
            if (pauli_id_vec[i] == 0) {
                matrix = scaluq::internal::kronecker_product(make_I(), matrix);
            } else if (pauli_id_vec[i] == 1) {
                matrix = scaluq::internal::kronecker_product(make_X(), matrix);
            } else if (pauli_id_vec[i] == 2) {
                matrix = scaluq::internal::kronecker_product(make_Y(), matrix);
            } else if (pauli_id_vec[i] == 3) {
                matrix = scaluq::internal::kronecker_product(make_Z(), matrix);
            }
        }

        PauliOperator<Prec> pauli(target_vec, pauli_id_vec, 1.0);
        auto pauli_gate = gate::Pauli<Prec>(pauli);
        pauli_gate->update_quantum_state(state);

        state_cp = state.get_amplitudes();
        test_state = matrix * test_state;

        // check if the state is updated correctly
        for (std::uint64_t i = 0; i < dim; i++) {
            check_near<Prec>(state_cp[i], test_state[i]);
        }

        auto state_bef_cp = state_bef.get_amplitudes();
        auto pauli_gate_inv = pauli_gate->get_inverse();
        pauli_gate_inv->update_quantum_state(state);
        state_cp = state.get_amplitudes();

        // check if the state is restored correctly
        for (std::uint64_t i = 0; i < dim; i++) {
            check_near<Prec>(state_cp[i], state_bef_cp[i]);
        }
    }

    // Test for PauliRotationGate
    for (int repeat = 0; repeat < 10; repeat++) {
        StateVector<Prec, Space> state = StateVector<Prec, Space>::Haar_random_state(n_qubits);
        auto state_cp = state.get_amplitudes();
        auto state_bef = state.copy();
        assert(test_state.size() == (int)state_cp.size());
        for (std::uint64_t i = 0; i < dim; i++) {
            test_state[i] = state_cp[i];
        }
        const double angle = std::numbers::pi * random.uniform();
        std::vector<std::uint64_t> target_vec, pauli_id_vec;
        for (std::uint64_t target = 0; target < n_qubits; target++) {
            target_vec.emplace_back(target);
            pauli_id_vec.emplace_back(random.int64() % 4);
        }

        if (pauli_id_vec[0] == 0) {
            matrix = make_I();
        } else if (pauli_id_vec[0] == 1) {
            matrix = make_X();
        } else if (pauli_id_vec[0] == 2) {
            matrix = make_Y();
        } else if (pauli_id_vec[0] == 3) {
            matrix = make_Z();
        }
        for (int i = 1; i < (int)n_qubits; i++) {
            if (pauli_id_vec[i] == 0) {
                matrix = scaluq::internal::kronecker_product(make_I(), matrix);
            } else if (pauli_id_vec[i] == 1) {
                matrix = scaluq::internal::kronecker_product(make_X(), matrix);
            } else if (pauli_id_vec[i] == 2) {
                matrix = scaluq::internal::kronecker_product(make_Y(), matrix);
            } else if (pauli_id_vec[i] == 3) {
                matrix = scaluq::internal::kronecker_product(make_Z(), matrix);
            }
        }
        matrix = std::cos(angle / 2) * ComplexMatrix::Identity(dim, dim) -
                 StdComplex(0, 1) * std::sin(angle / 2) * matrix;
        PauliOperator<Prec> pauli(target_vec, pauli_id_vec, 1.0);
        Gate<Prec> pauli_gate = gate::PauliRotation(pauli, angle);
        pauli_gate->update_quantum_state(state);
        state_cp = state.get_amplitudes();
        test_state = matrix * test_state;
        assert((int)state_cp.size() == test_state.size());
        // check if the state is updated correctly
        for (std::uint64_t i = 0; i < dim; i++) {
            check_near<Prec>(state_cp[i], test_state[i]);
        }
        auto pauli_gate_inv = pauli_gate->get_inverse();
        pauli_gate_inv->update_quantum_state(state);
        state_cp = state.get_amplitudes();
        auto state_bef_cp = state_bef.get_amplitudes();
        // check if the state is restored correctly
        for (std::uint64_t i = 0; i < dim; i++) {
            check_near<Prec>(state_cp[i], state_bef_cp[i]);
        }
    }
}

TYPED_TEST(GateTest, SingleQubitPauliRotationMatchesMatrix) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    constexpr std::uint64_t n_qubits = 3;
    const double angle = -0.83;
    const std::vector<StdComplex> coefficients = {StdComplex(0.7, 0.), StdComplex(0.55, -0.2)};

    for (const char* pauli_name : {"X", "Y", "Z"}) {
        for (const auto& coefficient : coefficients) {
            StateVector<Prec, Space> state(n_qubits);
            std::vector<StdComplex> initial(state.dim());
            for (std::uint64_t i = 0; i < state.dim(); ++i)
                initial[i] = StdComplex(0.17 * (i + 1), -0.09 * (i + 2));
            state.load(initial);

            PauliOperator<Prec> pauli(std::string(pauli_name) + " 2", coefficient);
            auto rotation = gate::PauliRotation(pauli, angle, {0}, {1});
            const auto matrix = rotation->get_matrix();
            auto expected = initial;
            for (std::uint64_t base = 0; base < state.dim(); ++base) {
                if ((base & (1ULL << 2)) != 0 || (base & 1ULL) == 0) continue;
                const std::uint64_t one = base | (1ULL << 2);
                expected[base] = matrix(0, 0) * initial[base] + matrix(0, 1) * initial[one];
                expected[one] = matrix(1, 0) * initial[base] + matrix(1, 1) * initial[one];
            }
            rotation->update_quantum_state(state);
            const auto actual = state.get_amplitudes();
            for (std::uint64_t i = 0; i < state.dim(); ++i)
                check_near<Prec>(actual[i], expected[i]);
        }
    }
}

TYPED_TEST(GateTest, ApplyI) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_gate_apply<Prec, Space, gate::I<Prec>>(5);
}
TYPED_TEST(GateTest, ApplyGlobalPhase) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_gate_apply<Prec, Space, gate::GlobalPhase<Prec>>(5);
}
TYPED_TEST(GateTest, ApplyX) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_gate_apply<Prec, Space, gate::X<Prec>>(5, make_X);
}
TYPED_TEST(GateTest, ApplyY) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_gate_apply<Prec, Space, gate::Y<Prec>>(5, make_Y);
}
TYPED_TEST(GateTest, ApplyZ) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_gate_apply<Prec, Space, gate::Z<Prec>>(5, make_Z);
}
TYPED_TEST(GateTest, ApplyH) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_gate_apply<Prec, Space, gate::H<Prec>>(5, make_H);
}
TYPED_TEST(GateTest, ApplyS) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_gate_apply<Prec, Space, gate::S<Prec>>(5, make_S);
}
TYPED_TEST(GateTest, ApplySdag) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_gate_apply<Prec, Space, gate::Sdag<Prec>>(5, make_Sdag);
}
TYPED_TEST(GateTest, ApplyT) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_gate_apply<Prec, Space, gate::T<Prec>>(5, make_T);
}
TYPED_TEST(GateTest, ApplyTdag) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_gate_apply<Prec, Space, gate::Tdag<Prec>>(5, make_Tdag);
}
TYPED_TEST(GateTest, ApplySqrtX) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_gate_apply<Prec, Space, gate::SqrtX<Prec>>(5, make_SqrtX);
}
TYPED_TEST(GateTest, ApplySqrtY) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_gate_apply<Prec, Space, gate::SqrtY<Prec>>(5, make_SqrtY);
}
TYPED_TEST(GateTest, ApplySqrtXdag) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_gate_apply<Prec, Space, gate::SqrtXdag<Prec>>(5, make_SqrtXdag);
}
TYPED_TEST(GateTest, ApplySqrtYdag) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_gate_apply<Prec, Space, gate::SqrtYdag<Prec>>(5, make_SqrtYdag);
}
TYPED_TEST(GateTest, ApplyP0) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_gate_apply<Prec, Space, gate::P0<Prec>>(5, make_P0);
}
TYPED_TEST(GateTest, ApplyP1) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_gate_apply<Prec, Space, gate::P1<Prec>>(5, make_P1);
}
TYPED_TEST(GateTest, ApplyRX) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_gate_apply<Prec, Space, gate::RX<Prec>>(5, make_RX);
}
TYPED_TEST(GateTest, ApplyRY) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_gate_apply<Prec, Space, gate::RY<Prec>>(5, make_RY);
}
TYPED_TEST(GateTest, ApplyRZ) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_gate_apply<Prec, Space, gate::RZ<Prec>>(5, make_RZ);
}

TYPED_TEST(GateTest, ApplyIBMQ) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_gate_apply_IBMQ<Prec, Space>(5, make_U);
}

TYPED_TEST(GateTest, ApplyTwoTargetGate) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_gate_apply_two_target<Prec, Space>(5);
}

TYPED_TEST(GateTest, ApplySparseMatrixGate) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_gate_apply_sparse<Prec, Space>(6);
}
TYPED_TEST(GateTest, ApplyDenseMatrixGate) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_gate_apply_none_dense<Prec, Space>(6);
    run_random_gate_apply_single_dense<Prec, Space>(6);
    run_random_gate_apply_general_dense<Prec, Space>(6);
    run_specialized_dense_matrix_gate_apply<Prec, Space>(6);
    run_two_target_dense_matrix_simd_placements<Prec, Space>(6);
}

TYPED_TEST(GateTest, ApplyPermutationGate) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;

    if constexpr (Prec == Precision::F32 || Prec == Precision::F64) {
        constexpr std::uint64_t n_qubits = 4;
        const std::vector<std::uint64_t> destination_indices = {2, 0, 3, 1};
        auto state = StateVector<Prec, Space>::Haar_random_state(n_qubits);
        const auto before = state.get_amplitudes();

        gate::Permutation<Prec, Space>(destination_indices)->update_quantum_state(state);

        const auto after = state.get_amplitudes();
        ComplexVector before_vec(1ULL << n_qubits);
        for (std::uint64_t i = 0; i < (1ULL << n_qubits); ++i) {
            before_vec[i] = before[i];
        }
        const ComplexVector expected =
            get_eigen_matrix_full_qubit_reorder(destination_indices) * before_vec;
        for (std::uint64_t i = 0; i < (1ULL << n_qubits); ++i) {
            check_near<Prec>(after[i], expected[i]);
        }
    }
}

TYPED_TEST(GateTest, ApplyPauliGate) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_gate_apply_pauli<Prec, Space>(5);
}

TYPED_TEST(GateTest, ApplyProbabilisticGate) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    {
        auto probgate = gate::Probabilistic<Prec>({.1, .9}, {gate::X<Prec>(0), gate::I<Prec>()});
        std::uint64_t x_cnt = 0, i_cnt = 0;
        StateVector<Prec, Space> state(1);
        ClassicalRegister classical_register(0);
        for (std::uint64_t seed : std::views::iota(0ULL, 100ULL)) {
            std::uint64_t before = state.sampling(1, seed)[0];
            probgate->update_quantum_state(state, classical_register, seed);
            std::uint64_t after = state.sampling(1, seed)[0];
            if (before != after) {
                x_cnt++;
            } else {
                i_cnt++;
            }
        }
        // These test is probabilistic, but pass at least 99.99% cases.
        ASSERT_GT(x_cnt, 0);
        ASSERT_GT(i_cnt, 0);
        ASSERT_LT(x_cnt, i_cnt);
    }
}

TYPED_TEST(GateTest, ApplyMeasurementGateOnZeroState) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;

    StateVector<Prec, Space> state(1);
    ClassicalRegister classical_register(1);

    gate::Measurement<Prec>(0, 0)->update_quantum_state(state, classical_register, 0);

    EXPECT_FALSE(classical_register[0]);
    const auto amplitudes = state.get_amplitudes();
    check_near<Prec>(amplitudes[0], StdComplex{1.0, 0.0});
    check_near<Prec>(amplitudes[1], StdComplex{0.0, 0.0});
}

TYPED_TEST(GateTest, ApplyMeasurementGateOnOneState) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;

    StateVector<Prec, Space> state(1);
    gate::X<Prec>(0)->update_quantum_state(state);
    ClassicalRegister classical_register(1);

    gate::Measurement<Prec>(0, 0)->update_quantum_state(state, classical_register, 0);

    EXPECT_TRUE(classical_register[0]);
    const auto amplitudes = state.get_amplitudes();
    check_near<Prec>(amplitudes[0], StdComplex{0.0, 0.0});
    check_near<Prec>(amplitudes[1], StdComplex{1.0, 0.0});
}

template <Precision Prec, ExecutionSpace Space>
void check_gate_json_roundtrip(const Gate<Prec>& gate,
                               std::uint64_t n_qubits,
                               Gate<Prec>& loaded,
                               std::uint64_t cr_size = 0) {
    ASSERT_NO_THROW({ loaded = Json(gate).template get<Gate<Prec>>(); });
    ASSERT_EQ(loaded.gate_type(), gate.gate_type());
    EXPECT_EQ(loaded->to_string(), gate->to_string());

    const bool is_probabilistic = gate.gate_type() == GateType::Probabilistic;
    const bool has_matrix = !is_probabilistic && gate.gate_type() != GateType::Measurement;

    if (!is_probabilistic) {
        EXPECT_EQ(loaded->target_qubit_list(), gate->target_qubit_list());
        EXPECT_EQ(loaded->control_qubit_list(), gate->control_qubit_list());
        EXPECT_EQ(loaded->control_value_list(), gate->control_value_list());
    }

    if (has_matrix) {
        const auto original_matrix = gate->get_matrix();
        const auto loaded_matrix = loaded->get_matrix();
        ASSERT_EQ(original_matrix.rows(), loaded_matrix.rows());
        ASSERT_EQ(original_matrix.cols(), loaded_matrix.cols());
        for (Eigen::Index r = 0; r < original_matrix.rows(); ++r) {
            for (Eigen::Index c = 0; c < original_matrix.cols(); ++c) {
                check_near<Prec>(original_matrix(r, c), loaded_matrix(r, c));
            }
        }
    }

    auto state_original = StateVector<Prec, Space>::Haar_random_state(n_qubits, 42);
    auto state_loaded = state_original.copy();
    ClassicalRegister cr_original(cr_size);
    ClassicalRegister cr_loaded(cr_size);
    gate->update_quantum_state(state_original, cr_original, 123ULL);
    loaded->update_quantum_state(state_loaded, cr_loaded, 123ULL);

    const auto amps_original = state_original.get_amplitudes();
    const auto amps_loaded = state_loaded.get_amplitudes();
    ASSERT_EQ(amps_original.size(), amps_loaded.size());
    for (std::size_t k = 0; k < amps_original.size(); ++k) {
        check_near<Prec>(amps_original[k], amps_loaded[k]);
    }
    for (std::uint64_t k = 0; k < cr_size; ++k) {
        EXPECT_EQ(cr_original[k], cr_loaded[k]);
    }
}

TYPED_TEST(GateTest, GateJsonRoundTrip) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;

    Gate<Prec> loaded;
    const std::vector<Gate<Prec>> matrix_gates = {
        gate::I<Prec>(),
        gate::GlobalPhase<Prec>(0.5, {1}, {0}),
        gate::X<Prec>(0, {1}, {1}),
        gate::Y<Prec>(0, {1}, {0}),
        gate::Z<Prec>(0, {1, 2}, {1, 0}),
        gate::H<Prec>(0, {2}, {1}),
        gate::S<Prec>(0, {1}, {1}),
        gate::Sdag<Prec>(0, {1}, {0}),
        gate::T<Prec>(0, {2}, {1}),
        gate::Tdag<Prec>(0, {2}, {0}),
        gate::SqrtX<Prec>(0, {1}, {1}),
        gate::SqrtXdag<Prec>(0, {1}, {0}),
        gate::SqrtY<Prec>(0, {2}, {1}),
        gate::SqrtYdag<Prec>(0, {2}, {0}),
        gate::P0<Prec>(0),
        gate::P0<Prec>(1, {0, 2}, {0, 1}),
        gate::P1<Prec>(0),
        gate::P1<Prec>(1, {0, 2}, {1, 0}),
        gate::RX<Prec>(0, 0.5, {1}, {1}),
        gate::RY<Prec>(0, -0.25, {1}, {0}),
        gate::RZ<Prec>(0, 0.75, {1, 2}, {1, 0}),
        gate::Swap<Prec>(0, 2, {1}, {1}),
        gate::Ecr<Prec>(0, 2, {1}, {0}),
        gate::Permutation<Prec, Space>({1, 2, 0}),
        gate::Pauli<Prec>(PauliOperator<Prec>("X 0 Y 2"), {1}, {1}),
        gate::PauliRotation<Prec>(PauliOperator<Prec>("Z 0 X 2"), 0.5, {1}, {0}),
    };
    for (const auto& gate : matrix_gates) {
        check_gate_json_roundtrip<Prec, Space>(gate, 3, loaded);
    }

    ASSERT_NO_FATAL_FAILURE(
        (check_gate_json_roundtrip<Prec, Space>(gate::U1<Prec>(0, 0.75, {2}, {1}), 5, loaded)));
    EXPECT_NEAR(U1Gate<Prec>(loaded)->lambda(), 0.75, 1e-12);

    ASSERT_NO_FATAL_FAILURE((check_gate_json_roundtrip<Prec, Space>(
        gate::U2<Prec>(1, 0.25, 0.75, {3}, {1}), 5, loaded)));
    EXPECT_NEAR(U2Gate<Prec>(loaded)->phi(), 0.25, 1e-12);
    EXPECT_NEAR(U2Gate<Prec>(loaded)->lambda(), 0.75, 1e-12);

    ASSERT_NO_FATAL_FAILURE((check_gate_json_roundtrip<Prec, Space>(
        gate::U3<Prec>(2, 0.5, 0.25, 0.75, {4}, {1}), 5, loaded)));
    EXPECT_NEAR(U3Gate<Prec>(loaded)->theta(), 0.5, 1e-12);
    EXPECT_NEAR(U3Gate<Prec>(loaded)->phi(), 0.25, 1e-12);
    EXPECT_NEAR(U3Gate<Prec>(loaded)->lambda(), 0.75, 1e-12);

    ASSERT_NO_FATAL_FAILURE(
        (check_gate_json_roundtrip<Prec, Space>(gate::Measurement<Prec>(0, 3), 2, loaded, 4)));
    EXPECT_EQ(MeasurementGate<Prec>(loaded)->classical_bit_index(), 3);
    EXPECT_FALSE(MeasurementGate<Prec>(loaded)->reset());

    ASSERT_NO_FATAL_FAILURE((
        check_gate_json_roundtrip<Prec, Space>(gate::Measurement<Prec>(1, 2, true), 2, loaded, 4)));
    EXPECT_EQ(MeasurementGate<Prec>(loaded)->classical_bit_index(), 2);
    EXPECT_TRUE(MeasurementGate<Prec>(loaded)->reset());

    const Gate<Prec> prob_gate =
        gate::Probabilistic<Prec>({0.25, 0.75}, {gate::P0<Prec>(0), gate::X<Prec>(0)});
    ASSERT_NO_FATAL_FAILURE((check_gate_json_roundtrip<Prec, Space>(prob_gate, 2, loaded)));
    const auto loaded_prob = ProbabilisticGate<Prec>(loaded);
    ASSERT_EQ(loaded_prob->distribution(), (std::vector<double>{0.25, 0.75}));
    ASSERT_EQ(loaded_prob->gate_list().size(), 2);
    EXPECT_EQ(loaded_prob->gate_list()[0].gate_type(), GateType::P0);
    EXPECT_EQ(loaded_prob->gate_list()[1].gate_type(), GateType::X);
}

TYPED_TEST(GateTest, GateJsonRejectsUnsupportedType) {
    constexpr Precision Prec = TestFixture::Prec;

    const Json j = {{"type", "UnsupportedGate"}};

    EXPECT_THROW({ (void)j.template get<Gate<Prec>>(); }, std::runtime_error);
}

TYPED_TEST(GateTest, FlattenNestedProbabilisticGate) {
    constexpr Precision Prec = TestFixture::Prec;
    Gate<Prec> nested_gate = gate::Probabilistic<Prec>(
        {0.4, 0.6},
        {gate::Probabilistic<Prec>({0.2, 0.8}, {gate::X<Prec>(0), gate::Y<Prec>(0)}),
         gate::Z<Prec>(0)});
    auto probabilistic_gate = ProbabilisticGate<Prec>(nested_gate);

    const auto& distribution = probabilistic_gate->distribution();
    const auto& gate_list = probabilistic_gate->gate_list();
    ASSERT_EQ(distribution.size(), 3);
    ASSERT_EQ(gate_list.size(), 3);
    ASSERT_NEAR(distribution[0], 0.08, 1e-12);
    ASSERT_NEAR(distribution[1], 0.32, 1e-12);
    ASSERT_NEAR(distribution[2], 0.6, 1e-12);
    ASSERT_EQ(gate_list[0].gate_type(), GateType::X);
    ASSERT_EQ(gate_list[1].gate_type(), GateType::Y);
    ASSERT_EQ(gate_list[2].gate_type(), GateType::Z);
}

TYPED_TEST(GateTest, ProbabilisticGateRejectsInvalidDistributionValues) {
    constexpr Precision Prec = TestFixture::Prec;

    EXPECT_THROW(gate::Probabilistic<Prec>({-0.2, 1.2}, {gate::X<Prec>(0), gate::I<Prec>()}),
                 std::runtime_error);
    EXPECT_THROW(gate::Probabilistic<Prec>({std::numeric_limits<double>::quiet_NaN(), 1.0},
                                           {gate::X<Prec>(0), gate::I<Prec>()}),
                 std::runtime_error);
    EXPECT_THROW(gate::Probabilistic<Prec>({std::numeric_limits<double>::infinity(), 0.0},
                                           {gate::X<Prec>(0), gate::I<Prec>()}),
                 std::runtime_error);
}

template <Precision Prec, ExecutionSpace Space>
void test_gate(Gate<Prec> gate_control,
               Gate<Prec> gate_simple,
               std::uint64_t n_qubits,
               std::uint64_t control_mask,
               std::uint64_t control_value_mask) {
    StateVector<Prec, Space> state = StateVector<Prec, Space>::Haar_random_state(n_qubits);
    auto amplitudes = state.get_amplitudes();
    StateVector<Prec, Space> state_controlled(n_qubits - std::popcount(control_mask));
    std::vector<StdComplex> amplitudes_controlled(state_controlled.dim());
    for (std::uint64_t i : std::views::iota(0ULL, state_controlled.dim())) {
        amplitudes_controlled[i] =
            amplitudes[scaluq::internal::insert_zero_at_mask_positions(i, control_mask) |
                       control_value_mask];
    }
    state_controlled.load(amplitudes_controlled);
    gate_control->update_quantum_state(state);
    gate_simple->update_quantum_state(state_controlled);
    amplitudes = state.get_amplitudes();
    amplitudes_controlled = state_controlled.get_amplitudes();
    for (std::uint64_t i : std::views::iota(0ULL, state_controlled.dim())) {
        check_near<Prec>(
            amplitudes_controlled[i],
            amplitudes[scaluq::internal::insert_zero_at_mask_positions(i, control_mask) |
                       control_value_mask]);
    }
}

template <Precision Prec,
          ExecutionSpace Space,
          std::uint64_t num_target,
          std::uint64_t num_rotation,
          typename Factory>
void test_standard_gate_control(Factory factory, std::uint64_t n) {
    Random random;
    std::vector<std::uint64_t> shuffled = random.permutation(n);
    std::vector<std::uint64_t> targets(num_target);
    for (std::uint64_t i : std::views::iota(0ULL, num_target)) {
        targets[i] = shuffled[i];
    }
    std::uint64_t num_control = random.int32() % (n - num_target + 1);
    std::vector<std::uint64_t> controls(num_control), control_values(num_control);
    for (std::uint64_t i : std::views::iota(0ULL, num_control)) {
        controls[i] = shuffled[num_target + i];
        control_values[i] = random.int32() & 1;
    }
    std::uint64_t control_mask = 0ULL, control_value_mask = 0ULL;
    for (std::uint64_t i = 0; i < num_control; ++i) {
        control_mask |= 1ULL << controls[i];
        control_value_mask |= control_values[i] << controls[i];
    }
    std::vector<double> angles(num_rotation);
    for (double& angle : angles) angle = random.uniform() * std::numbers::pi * 2;
    if constexpr (num_target == 0 && num_rotation == 1) {
        Gate<Prec> g1 = factory(angles[0], controls, control_values);
        Gate<Prec> g2 = factory(angles[0], {}, {});
        test_gate<Prec, Space>(g1, g2, n, control_mask, control_value_mask);
    } else if constexpr (num_target == 1 && num_rotation == 0) {
        Gate<Prec> g1 = factory(targets[0], controls, control_values);
        Gate<Prec> g2 =
            factory(targets[0] - std::popcount(control_mask & ((1ULL << targets[0]) - 1)), {}, {});
        test_gate<Prec, Space>(g1, g2, n, control_mask, control_value_mask);
    } else if constexpr (num_target == 1 && num_rotation == 1) {
        Gate<Prec> g1 = factory(targets[0], angles[0], controls, control_values);
        Gate<Prec> g2 =
            factory(targets[0] - std::popcount(control_mask & ((1ULL << targets[0]) - 1)),
                    angles[0],
                    {},
                    {});
        test_gate<Prec, Space>(g1, g2, n, control_mask, control_value_mask);
    } else if constexpr (num_target == 1 && num_rotation == 2) {
        Gate<Prec> g1 = factory(targets[0], angles[0], angles[1], controls, control_values);
        Gate<Prec> g2 =
            factory(targets[0] - std::popcount(control_mask & ((1ULL << targets[0]) - 1)),
                    angles[0],
                    angles[1],
                    {},
                    {});
        test_gate<Prec, Space>(g1, g2, n, control_mask, control_value_mask);
    } else if constexpr (num_target == 1 && num_rotation == 3) {
        Gate<Prec> g1 =
            factory(targets[0], angles[0], angles[1], angles[2], controls, control_values);
        Gate<Prec> g2 =
            factory(targets[0] - std::popcount(control_mask & ((1ULL << targets[0]) - 1)),
                    angles[0],
                    angles[1],
                    angles[2],
                    {},
                    {});
        test_gate<Prec, Space>(g1, g2, n, control_mask, control_value_mask);
    } else if constexpr (num_target == 2 && num_rotation == 0) {
        Gate<Prec> g1 = factory(targets[0], targets[1], controls, control_values);
        Gate<Prec> g2 =
            factory(targets[0] - std::popcount(control_mask & ((1ULL << targets[0]) - 1)),
                    targets[1] - std::popcount(control_mask & ((1ULL << targets[1]) - 1)),
                    {},
                    {});
        test_gate<Prec, Space>(g1, g2, n, control_mask, control_value_mask);
    } else {
        FAIL();
    }
}

template <Precision Prec, ExecutionSpace Space, bool rotation>
void test_pauli_control(std::uint64_t n) {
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
    if constexpr (!rotation) {
        Gate<Prec> g1 = gate::Pauli(pauli1, controls, control_values);
        Gate<Prec> g2 = gate::Pauli(pauli2, {});
        test_gate<Prec, Space>(g1, g2, n, control_mask, control_value_mask);
    } else {
        double angle = random.uniform() * std::numbers::pi * 2;
        Gate<Prec> g1 = gate::PauliRotation(pauli1, angle, controls, control_values);
        Gate<Prec> g2 = gate::PauliRotation(pauli2, angle, {});
        test_gate<Prec, Space>(g1, g2, n, control_mask, control_value_mask);
    }
}

template <Precision Prec, ExecutionSpace Space, std::uint64_t num_target>
void test_matrix_control(std::uint64_t n_qubits) {
    Random random;
    std::vector<std::uint64_t> shuffled = random.permutation(n_qubits);
    std::vector<std::uint64_t> targets(num_target);
    for (std::uint64_t i : std::views::iota(0ULL, num_target)) {
        targets[i] = shuffled[i];
    }
    std::uint64_t num_control = random.int32() % (n_qubits - num_target + 1);
    std::vector<std::uint64_t> controls(num_control), control_values(num_control);
    for (std::uint64_t i : std::views::iota(0ULL, num_control)) {
        controls[i] = shuffled[num_target + i];
        control_values[i] = random.int32() & 1;
    }
    std::uint64_t control_mask = 0ULL, control_value_mask = 0ULL;
    for (std::uint64_t i = 0; i < num_control; ++i) {
        control_mask |= 1ULL << controls[i];
        control_value_mask |= control_values[i] << controls[i];
    }
    auto adjust = [](std::vector<std::uint64_t> targets, std::uint64_t control_mask) {
        std::vector<std::uint64_t> new_targets;
        for (auto i : targets) {
            new_targets.push_back(i - std::popcount(control_mask & ((1ULL << i) - 1)));
        }
        return new_targets;
    };
    auto new_targets = adjust(targets, control_mask);
    if constexpr (num_target == 0) {
        auto re = random.uniform();
        auto im = random.uniform();
        auto val = StdComplex(re, im);
        auto norm = std::sqrt(std::norm(val));
        ComplexMatrix mat(1, 1);
        mat(0, 0) = val / norm;
        Gate<Prec> d1 = gate::DenseMatrix<Prec, Space>(targets, mat, controls, control_values);
        Gate<Prec> d2 = gate::DenseMatrix<Prec, Space>(new_targets, mat, {});
        Gate<Prec> s1 =
            gate::SparseMatrix<Prec, Space>(targets, mat.sparseView(), controls, control_values);
        Gate<Prec> s2 = gate::SparseMatrix<Prec, Space>(new_targets, mat.sparseView(), {});
        test_gate<Prec, Space>(d1, d2, n_qubits, control_mask, control_value_mask);
        test_gate<Prec, Space>(s1, s2, n_qubits, control_mask, control_value_mask);
    } else if constexpr (num_target == 1) {
        Eigen::Matrix<StdComplex, 2, 2, Eigen::RowMajor> U =
            get_eigen_matrix_random_one_target_unitary();
        ComplexMatrix mat = ComplexMatrix::Zero(U.rows(), U.cols());
        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 2; j++) {
                mat(i, j) = U(i, j);
            }
        }
        Gate<Prec> d1 = gate::DenseMatrix<Prec, Space>(targets, mat, controls, control_values);
        Gate<Prec> d2 = gate::DenseMatrix<Prec, Space>(new_targets, mat, {});
        Gate<Prec> s1 =
            gate::SparseMatrix<Prec, Space>(targets, mat.sparseView(), controls, control_values);
        Gate<Prec> s2 = gate::SparseMatrix<Prec, Space>(new_targets, mat.sparseView(), {});
        test_gate<Prec, Space>(d1, d2, n_qubits, control_mask, control_value_mask);
        test_gate<Prec, Space>(s1, s2, n_qubits, control_mask, control_value_mask);
    } else if constexpr (num_target == 2) {
        Eigen::Matrix<StdComplex, 2, 2, Eigen::RowMajor> U1 =
            get_eigen_matrix_random_one_target_unitary();
        Eigen::Matrix<StdComplex, 2, 2, Eigen::RowMajor> U2 =
            get_eigen_matrix_random_one_target_unitary();
        auto U = scaluq::internal::kronecker_product(U2, U1);
        ComplexMatrix mat = ComplexMatrix::Zero(U.rows(), U.cols());
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) {
                mat(i, j) = U(i, j);
            }
        }
        Gate<Prec> d1 = gate::DenseMatrix<Prec, Space>(targets, mat, controls, control_values);
        Gate<Prec> d2 = gate::DenseMatrix<Prec, Space>(new_targets, mat, {});
        Gate<Prec> s1 =
            gate::SparseMatrix<Prec, Space>(targets, mat.sparseView(), controls, control_values);
        Gate<Prec> s2 = gate::SparseMatrix<Prec, Space>(new_targets, mat.sparseView(), {});
        test_gate<Prec, Space>(d1, d2, n_qubits, control_mask, control_value_mask);
        test_gate<Prec, Space>(s1, s2, n_qubits, control_mask, control_value_mask);
    } else {
        Eigen::Matrix<StdComplex, 2, 2, Eigen::RowMajor> U1 =
            get_eigen_matrix_random_one_target_unitary();
        Eigen::Matrix<StdComplex, 2, 2, Eigen::RowMajor> U2 =
            get_eigen_matrix_random_one_target_unitary();
        Eigen::Matrix<StdComplex, 2, 2, Eigen::RowMajor> U3 =
            get_eigen_matrix_random_one_target_unitary();
        auto U =
            scaluq::internal::kronecker_product(U3, scaluq::internal::kronecker_product(U2, U1));
        ComplexMatrix mat = ComplexMatrix::Zero(U.rows(), U.cols());
        for (int i = 0; i < 8; i++) {
            for (int j = 0; j < 8; j++) {
                mat(i, j) = U(i, j);
            }
        }
        Gate<Prec> d1 = gate::DenseMatrix<Prec, Space>(targets, mat, controls, control_values);
        Gate<Prec> d2 = gate::DenseMatrix<Prec, Space>(new_targets, mat, {});
        Gate<Prec> s1 =
            gate::SparseMatrix<Prec, Space>(targets, mat.sparseView(), controls, control_values);
        Gate<Prec> s2 = gate::SparseMatrix<Prec, Space>(new_targets, mat.sparseView(), {});
        test_gate<Prec, Space>(d1, d2, n_qubits, control_mask, control_value_mask);
        test_gate<Prec, Space>(s1, s2, n_qubits, control_mask, control_value_mask);
    }
}

TYPED_TEST(GateTest, Control) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    std::uint64_t n = 10;
    for ([[maybe_unused]] std::uint64_t _ : std::views::iota(0, 10)) {
        test_standard_gate_control<Prec, Space, 0, 1>(gate::GlobalPhase<Prec>, n);
        test_standard_gate_control<Prec, Space, 1, 0>(gate::X<Prec>, n);
        test_standard_gate_control<Prec, Space, 1, 0>(gate::Y<Prec>, n);
        test_standard_gate_control<Prec, Space, 1, 0>(gate::Z<Prec>, n);
        test_standard_gate_control<Prec, Space, 1, 0>(gate::S<Prec>, n);
        test_standard_gate_control<Prec, Space, 1, 0>(gate::Sdag<Prec>, n);
        test_standard_gate_control<Prec, Space, 1, 0>(gate::T<Prec>, n);
        test_standard_gate_control<Prec, Space, 1, 0>(gate::Tdag<Prec>, n);
        test_standard_gate_control<Prec, Space, 1, 0>(gate::SqrtX<Prec>, n);
        test_standard_gate_control<Prec, Space, 1, 0>(gate::SqrtXdag<Prec>, n);
        test_standard_gate_control<Prec, Space, 1, 0>(gate::SqrtY<Prec>, n);
        test_standard_gate_control<Prec, Space, 1, 0>(gate::SqrtYdag<Prec>, n);
        test_standard_gate_control<Prec, Space, 1, 0>(gate::P0<Prec>, n);
        test_standard_gate_control<Prec, Space, 1, 0>(gate::P1<Prec>, n);
        test_standard_gate_control<Prec, Space, 1, 1>(gate::RX<Prec>, n);
        test_standard_gate_control<Prec, Space, 1, 1>(gate::RY<Prec>, n);
        test_standard_gate_control<Prec, Space, 1, 1>(gate::RZ<Prec>, n);
        test_standard_gate_control<Prec, Space, 1, 1>(gate::U1<Prec>, n);
        test_standard_gate_control<Prec, Space, 1, 2>(gate::U2<Prec>, n);
        test_standard_gate_control<Prec, Space, 1, 3>(gate::U3<Prec>, n);
        test_standard_gate_control<Prec, Space, 2, 0>(gate::Swap<Prec>, n);
        test_standard_gate_control<Prec, Space, 2, 0>(gate::Ecr<Prec>, n);
        test_pauli_control<Prec, Space, false>(n);
        test_pauli_control<Prec, Space, true>(n);
        test_matrix_control<Prec, Space, 0>(n);
        test_matrix_control<Prec, Space, 1>(n);
        test_matrix_control<Prec, Space, 2>(n);
        test_matrix_control<Prec, Space, 3>(n);
    }
}
