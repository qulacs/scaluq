#include <gtest/gtest.h>

#include <Eigen/Core>
#include <functional>
#include <numbers>
#include <scaluq/gate/gate.hpp>
#include <scaluq/gate/gate_factory.hpp>
#include <scaluq/state/state_vector.hpp>
#include <scaluq/state/state_vector_batched.hpp>
#include <scaluq/types.hpp>
#include <scaluq/util/random.hpp>

#include "../test_environment.hpp"
#include "../util/util.hpp"

using namespace scaluq;

template <typename T>
class BatchedGateTest : public FixtureBase<T> {};
TYPED_TEST_SUITE(BatchedGateTest, TestTypes, NameGenerator);

const std::uint64_t BATCH_SIZE = 10;

template <Precision Prec, ExecutionSpace Space, Gate<Prec> (*QuantumGateConstructor)()>
void run_random_batched_gate_apply(std::uint64_t n_qubits) {
    const int dim = 1ULL << n_qubits;

    ComplexVector test_state = ComplexVector::Zero(dim);
    for (int repeat = 0; repeat < 10; repeat++) {
        auto states =
            StateVectorBatched<Prec, Space>::Haar_random_state(BATCH_SIZE, n_qubits, true);
        auto state_cp = states.get_state_vector_at(0).get_amplitudes();
        for (int i = 0; i < dim; i++) {
            test_state[i] = state_cp[i];
        }

        const Gate<Prec> gate = QuantumGateConstructor();
        gate->update_quantum_state(states);
        auto states_cp = states.get_amplitudes();

        for (std::uint64_t batch_id = 0; batch_id < states.batch_size(); batch_id++) {
            for (int i = 0; i < dim; i++) {
                check_near<Prec>(states_cp[batch_id][i], test_state[i]);
            }
        }
    }
}

template <Precision Prec,
          ExecutionSpace Space,
          Gate<Prec> (*QuantumGateConstructor)(
              double, const std::vector<std::uint64_t>&, std::vector<std::uint64_t>)>
void run_random_batched_gate_apply(std::uint64_t n_qubits) {
    const int dim = 1ULL << n_qubits;
    Random random;

    ComplexVector test_state = ComplexVector::Zero(dim);
    for (int repeat = 0; repeat < 10; repeat++) {
        auto states =
            StateVectorBatched<Prec, Space>::Haar_random_state(BATCH_SIZE, n_qubits, true);
        auto state_cp = states.get_state_vector_at(0).get_amplitudes();
        for (int i = 0; i < dim; i++) {
            test_state[i] = state_cp[i];
        }

        const double angle = std::numbers::pi * random.uniform();
        const Gate<Prec> gate = QuantumGateConstructor(angle, {}, {});
        gate->update_quantum_state(states);

        test_state = std::polar(1., angle) * test_state;

        for (std::uint64_t batch_id = 0; batch_id < states.batch_size(); batch_id++) {
            auto states_cp = states.get_amplitudes();
            for (int i = 0; i < dim; i++) {
                check_near<Prec>(states_cp[batch_id][i], test_state[i]);
            }
        }
    }
}

template <Precision Prec,
          ExecutionSpace Space,
          Gate<Prec> (*QuantumGateConstructor)(
              std::uint64_t, const std::vector<std::uint64_t>&, std::vector<std::uint64_t>)>
void run_random_batched_gate_apply(std::uint64_t n_qubits,
                                   std::function<ComplexMatrix()> matrix_factory) {
    const auto matrix = matrix_factory();
    const int dim = 1ULL << n_qubits;
    Random random;

    ComplexVector test_state = ComplexVector::Zero(dim);
    for (int repeat = 0; repeat < 10; repeat++) {
        auto states =
            StateVectorBatched<Prec, Space>::Haar_random_state(BATCH_SIZE, n_qubits, true);
        auto state_cp = states.get_state_vector_at(0).get_amplitudes();
        for (int i = 0; i < dim; i++) {
            test_state[i] = state_cp[i];
        }

        const std::uint64_t target = random.int64() % n_qubits;
        const Gate<Prec> gate = QuantumGateConstructor(target, {}, {});
        gate->update_quantum_state(states);

        test_state = get_expanded_eigen_matrix_with_identity(target, matrix, n_qubits) * test_state;

        auto states_cp = states.get_amplitudes();
        for (std::uint64_t batch_id = 0; batch_id < states.batch_size(); batch_id++) {
            for (int i = 0; i < dim; i++) {
                check_near<Prec>(states_cp[batch_id][i], test_state[i]);
            }
        }
    }
}

template <Precision Prec,
          ExecutionSpace Space,
          Gate<Prec> (*QuantumGateConstructor)(
              std::uint64_t, double, const std::vector<std::uint64_t>&, std::vector<std::uint64_t>)>
void run_random_batched_gate_apply(std::uint64_t n_qubits,
                                   std::function<ComplexMatrix(double)> matrix_factory) {
    const int dim = 1ULL << n_qubits;
    Random random;

    ComplexVector test_state = ComplexVector::Zero(dim);
    for (int repeat = 0; repeat < 10; repeat++) {
        auto states =
            StateVectorBatched<Prec, Space>::Haar_random_state(BATCH_SIZE, n_qubits, true);
        auto state_cp = states.get_state_vector_at(0).get_amplitudes();
        for (int i = 0; i < dim; i++) {
            test_state[i] = state_cp[i];
        }

        const double angle = std::numbers::pi * random.uniform();
        const auto matrix = matrix_factory(angle);
        const std::uint64_t target = random.int64() % n_qubits;
        const Gate<Prec> gate = QuantumGateConstructor(target, angle, {}, {});
        gate->update_quantum_state(states);

        test_state = get_expanded_eigen_matrix_with_identity(target, matrix, n_qubits) * test_state;

        auto states_cp = states.get_amplitudes();
        for (std::uint64_t batch_id = 0; batch_id < states.batch_size(); batch_id++) {
            for (int i = 0; i < dim; i++) {
                check_near<Prec>(states_cp[batch_id][i], test_state[i]);
            }
        }
    }
}

template <Precision Prec, ExecutionSpace Space>
void run_random_batched_gate_apply_IBMQ(
    std::uint64_t n_qubits, std::function<ComplexMatrix(double, double, double)> matrix_factory) {
    const int dim = 1ULL << n_qubits;
    Random random;

    ComplexVector test_state = ComplexVector::Zero(dim);
    for (int repeat = 0; repeat < 10; repeat++) {
        auto states =
            StateVectorBatched<Prec, Space>::Haar_random_state(BATCH_SIZE, n_qubits, true);
        for (int gate_type = 0; gate_type < 3; gate_type++) {
            auto state_cp = states.get_state_vector_at(0).get_amplitudes();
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
                gate = gate::U1<Prec>(target, lambda, {});
            } else if (gate_type == 1) {
                gate = gate::U2<Prec>(target, phi, lambda, {});
            } else {
                gate = gate::U3<Prec>(target, theta, phi, lambda, {});
            }
            gate->update_quantum_state(states);

            test_state =
                get_expanded_eigen_matrix_with_identity(target, matrix, n_qubits) * test_state;

            auto states_cp = states.get_amplitudes();
            for (std::uint64_t batch_id = 0; batch_id < states.batch_size(); batch_id++) {
                for (int i = 0; i < dim; i++) {
                    check_near<Prec>(states_cp[batch_id][i], test_state[i]);
                }
            }
        }
    }
}

template <Precision Prec, ExecutionSpace Space>
void run_random_batched_gate_apply_two_target(std::uint64_t n_qubits) {
    const int dim = 1ULL << n_qubits;
    Random random;

    ComplexVector test_state = ComplexVector::Zero(dim);
    std::function<ComplexMatrix(std::uint64_t, std::uint64_t, std::uint64_t)> func_eig;
    for (int repeat = 0; repeat < 10; repeat++) {
        auto states =
            StateVectorBatched<Prec, Space>::Haar_random_state(BATCH_SIZE, n_qubits, true);
        for (int g = 0; g < 2; g++) {
            Gate<Prec> gate;
            auto state_cp = states.get_state_vector_at(0).get_amplitudes();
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
            gate->update_quantum_state(states);

            ComplexMatrix test_mat = func_eig(control, target, n_qubits);
            test_state = test_mat * test_state;

            auto states_cp = states.get_amplitudes();
            for (std::uint64_t batch_id = 0; batch_id < states.batch_size(); batch_id++) {
                for (int i = 0; i < dim; i++) {
                    check_near<Prec>(states_cp[batch_id][i], test_state[i]);
                }
            }
        }
    }

    for (int repeat = 0; repeat < 10; repeat++) {
        auto states =
            StateVectorBatched<Prec, Space>::Haar_random_state(BATCH_SIZE, n_qubits, true);
        auto state_cp = states.get_state_vector_at(0).get_amplitudes();
        for (int i = 0; i < dim; i++) {
            test_state[i] = state_cp[i];
        }

        std::uint64_t target1 = random.int64() % n_qubits;
        std::uint64_t target2 = random.int64() % n_qubits;
        if (target1 == target2) target1 = (target1 + 1) % n_qubits;
        auto gate = gate::Swap<Prec>(target1, target2);
        gate->update_quantum_state(states);

        ComplexMatrix test_mat = get_eigen_matrix_full_qubit_Swap(target1, target2, n_qubits);
        test_state = test_mat * test_state;

        auto states_cp = states.get_amplitudes();
        for (std::uint64_t batch_id = 0; batch_id < states.batch_size(); batch_id++) {
            for (int i = 0; i < dim; i++) {
                check_near<Prec>(states_cp[batch_id][i], test_state[i]);
            }
        }
    }

    for (int repeat = 0; repeat < 10; repeat++) {
        auto states =
            StateVectorBatched<Prec, Space>::Haar_random_state(BATCH_SIZE, n_qubits, true);
        auto state_cp = states.get_state_vector_at(0).get_amplitudes();
        for (int i = 0; i < dim; i++) {
            test_state[i] = state_cp[i];
        }

        std::uint64_t physical_control = random.int64() % n_qubits;
        std::uint64_t physical_target = random.int64() % n_qubits;
        if (physical_control == physical_target)
            physical_control = (physical_control + 1) % n_qubits;
        auto gate = gate::Ecr<Prec>(physical_control, physical_target);
        gate->update_quantum_state(states);

        ComplexMatrix test_mat =
            get_eigen_matrix_full_qubit_Ecr(physical_control, physical_target, n_qubits);
        test_state = test_mat * test_state;

        auto states_cp = states.get_amplitudes();
        for (std::uint64_t batch_id = 0; batch_id < states.batch_size(); batch_id++) {
            for (int i = 0; i < dim; i++) {
                check_near<Prec>(states_cp[batch_id][i], test_state[i]);
            }
        }
    }
}

template <Precision Prec, ExecutionSpace Space>
void run_random_batched_gate_apply_pauli(std::uint64_t n_qubits) {
    const std::uint64_t dim = 1ULL << n_qubits;
    Random random;
    ComplexVector test_state = ComplexVector::Zero(dim);
    ComplexMatrix matrix;

    // Test for PauliGate
    for (int repeat = 0; repeat < 10; repeat++) {
        auto states =
            StateVectorBatched<Prec, Space>::Haar_random_state(BATCH_SIZE, n_qubits, true);
        auto state_cp = states.get_state_vector_at(0).get_amplitudes();
        auto states_bef = states.copy();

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
        Gate<Prec> pauli_gate = gate::Pauli<Prec>(pauli);
        pauli_gate->update_quantum_state(states);

        test_state = matrix * test_state;

        auto states_cp = states.get_amplitudes();
        for (std::uint64_t batch_id = 0; batch_id < states.batch_size(); batch_id++) {
            for (std::uint64_t i = 0; i < dim; i++) {
                check_near<Prec>(states_cp[batch_id][i], test_state[i]);
            }
        }

        auto states_bef_cp = states_bef.get_amplitudes();
        Gate<Prec> pauli_gate_inv = pauli_gate->get_inverse();
        pauli_gate_inv->update_quantum_state(states);
        states_cp = states.get_amplitudes();

        for (std::uint64_t batch_id = 0; batch_id < states.batch_size(); batch_id++) {
            for (std::uint64_t i = 0; i < dim; i++) {
                check_near<Prec>(states_cp[batch_id][i], states_bef_cp[batch_id][i]);
            }
        }
    }

    // Test for PauliRotationGate
    for (int repeat = 0; repeat < 10; repeat++) {
        auto states =
            StateVectorBatched<Prec, Space>::Haar_random_state(BATCH_SIZE, n_qubits, true);
        auto state_cp = states.get_state_vector_at(0).get_amplitudes();
        auto states_bef = states.copy();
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
        pauli_gate->update_quantum_state(states);

        test_state = matrix * test_state;

        auto states_cp = states.get_amplitudes();
        for (std::uint64_t batch_id = 0; batch_id < states.batch_size(); batch_id++) {
            for (std::uint64_t i = 0; i < dim; i++) {
                check_near<Prec>(states_cp[batch_id][i], test_state[i]);
            }
        }

        Gate<Prec> pauli_gate_inv = pauli_gate->get_inverse();
        pauli_gate_inv->update_quantum_state(states);
        states_cp = states.get_amplitudes();
        auto states_bef_cp = states_bef.get_amplitudes();

        for (std::uint64_t batch_id = 0; batch_id < states.batch_size(); batch_id++) {
            for (std::uint64_t i = 0; i < dim; i++) {
                check_near<Prec>(states_cp[batch_id][i], states_bef_cp[batch_id][i]);
            }
        }
    }
}

template <Precision Prec, ExecutionSpace Space>
void run_random_batched_gate_apply_none_dense(std::uint64_t n_qubits) {
    const std::uint64_t dim = 1ULL << n_qubits;
    const std::uint64_t max_repeat = 10;
    Eigen::Matrix<StdComplex, 1, 1, Eigen::RowMajor> U;
    Random random;
    ComplexVector test_state = ComplexVector::Zero(dim);
    for (std::uint64_t rep = 0; rep < max_repeat; rep++) {
        StateVectorBatched<Prec, Space> states =
            StateVectorBatched<Prec, Space>::Haar_random_state(BATCH_SIZE, n_qubits, true);
        auto state_cp = states.get_state_vector_at(0).get_amplitudes();
        for (std::uint64_t i = 0; i < dim; i++) {
            test_state[i] = state_cp[i];
        }
        std::vector<std::uint64_t> target_list = {};
        auto re = random.uniform();
        auto im = random.uniform();
        auto val = StdComplex(re, im);
        auto norm = std::sqrt(std::norm(val));
        U(0, 0) = val / norm;
        ComplexMatrix mat = ComplexMatrix::Identity(dim, dim);
        mat *= val / norm;
        std::vector<std::uint64_t> control_list = {};
        Gate<Prec> dense_gate = gate::DenseMatrix<Prec, Space>(target_list, U, control_list);
        dense_gate->update_quantum_state(states);
        test_state = mat * test_state;
        auto states_cp = states.get_amplitudes();
        for (std::uint64_t batch_id = 0; batch_id < states.batch_size(); batch_id++) {
            for (std::uint64_t i = 0; i < dim; i++) {
                check_near<Prec>(states_cp[batch_id][i], test_state[i]);
            }
        }
    }
}

template <Precision Prec, ExecutionSpace Space>
void run_random_batched_gate_apply_single_dense(std::uint64_t n_qubits) {
    const std::uint64_t dim = 1ULL << n_qubits;
    const std::uint64_t max_repeat = 10;

    Eigen::Matrix<StdComplex, 2, 2, Eigen::RowMajor> U;
    std::uint64_t target;
    Random random;
    ComplexVector test_state = ComplexVector::Zero(dim);
    for (std::uint64_t rep = 0; rep < max_repeat; rep++) {
        StateVectorBatched<Prec, Space> states =
            StateVectorBatched<Prec, Space>::Haar_random_state(BATCH_SIZE, n_qubits, true);
        auto state_cp = states.get_state_vector_at(0).get_amplitudes();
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
        dense_gate->update_quantum_state(states);
        test_state = get_expanded_eigen_matrix_with_identity(target, U, n_qubits) * test_state;
        auto states_cp = states.get_amplitudes();
        for (std::uint64_t batch_id = 0; batch_id < states.batch_size(); batch_id++) {
            for (std::uint64_t i = 0; i < dim; i++) {
                check_near<Prec>(states_cp[batch_id][i], test_state[i]);
            }
        }
    }
}

template <Precision Prec, ExecutionSpace Space>
void run_random_batched_gate_apply_sparse(std::uint64_t n_qubits) {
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
        StateVectorBatched<Prec, Space> states =
            StateVectorBatched<Prec, Space>::Haar_random_state(BATCH_SIZE, n_qubits, true);
        auto state_cp = states.get_state_vector_at(0).get_amplitudes();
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
        sparse_gate->update_quantum_state(states);
        auto states_cp = states.get_amplitudes();
        for (std::uint64_t batch_id = 0; batch_id < states.batch_size(); batch_id++) {
            for (std::uint64_t i = 0; i < dim; i++) {
                check_near<Prec>(states_cp[batch_id][i], test_state[i]);
            }
        }
    }
}

template <Precision Prec, ExecutionSpace Space>
void run_random_batched_gate_apply_general_dense(std::uint64_t n_qubits) {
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
            StateVectorBatched states =
                StateVectorBatched<Prec, Space>::Haar_random_state(BATCH_SIZE, n_qubits, true);
            auto state_cp = states.get_state_vector_at(0).get_amplitudes();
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
            dense_gate->update_quantum_state(states);
            auto states_cp = states.get_amplitudes();
            for (std::uint64_t batch_id = 0; batch_id < states.batch_size(); batch_id++) {
                for (std::uint64_t i = 0; i < dim; i++) {
                    check_near<Prec>(states_cp[batch_id][i], test_state[i]);
                }
            }
        }
    }
    // general double
    {
        Eigen::Matrix<StdComplex, 4, 4, Eigen::RowMajor> Umerge;
        for (std::uint64_t rep = 0; rep < max_repeat; rep++) {
            StateVectorBatched<Prec, Space> states =
                StateVectorBatched<Prec, Space>::Haar_random_state(BATCH_SIZE, n_qubits, true);
            auto state_cp = states.get_state_vector_at(0).get_amplitudes();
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
            dense_gate->update_quantum_state(states);
            auto states_cp = states.get_amplitudes();
            for (std::uint64_t batch_id = 0; batch_id < states.batch_size(); batch_id++) {
                for (std::uint64_t i = 0; i < dim; i++) {
                    check_near<Prec>(states_cp[batch_id][i], test_state[i]);
                }
            }
        }
    }
    // general triple
    {
        Eigen::Matrix<StdComplex, 8, 8, Eigen::RowMajor> Umerge;
        for (std::uint64_t rep = 0; rep < max_repeat; rep++) {
            StateVectorBatched<Prec, Space> states =
                StateVectorBatched<Prec, Space>::Haar_random_state(BATCH_SIZE, n_qubits, true);
            auto state_cp = states.get_state_vector_at(0).get_amplitudes();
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
            dense_gate->update_quantum_state(states);
            auto states_cp = states.get_amplitudes();
            for (std::uint64_t batch_id = 0; batch_id < states.batch_size(); batch_id++) {
                for (std::uint64_t i = 0; i < dim; i++) {
                    check_near<Prec>(states_cp[batch_id][i], test_state[i]);
                }
            }
        }
    }
}

TYPED_TEST(BatchedGateTest, SingleQubitPauliRotationBatchedControls) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    constexpr std::uint64_t n_qubits = 3;
    std::vector<std::vector<StdComplex>> initial(2, std::vector<StdComplex>(1ULL << n_qubits));
    for (std::uint64_t b = 0; b < initial.size(); ++b) {
        for (std::uint64_t i = 0; i < initial[b].size(); ++i)
            initial[b][i] = StdComplex(0.13 * (i + b + 1), -0.06 * (2 * i + b));
    }

    for (const char* pauli_name : {"X", "Y", "Z"}) {
        StateVectorBatched<Prec, Space> states(2, n_qubits);
        states.load(initial);
        PauliOperator<Prec> pauli(std::string(pauli_name) + " 2", StdComplex(0.7, 0.));
        auto rotation = gate::PauliRotation(pauli, -0.91, {0}, {1});
        const auto matrix = rotation->get_matrix();
        rotation->update_quantum_state(states);
        const auto actual = states.get_amplitudes();
        for (std::uint64_t b = 0; b < initial.size(); ++b) {
            auto expected = initial[b];
            for (std::uint64_t base = 0; base < expected.size(); ++base) {
                if ((base & (1ULL << 2)) != 0 || (base & 1ULL) == 0) continue;
                const std::uint64_t one = base | (1ULL << 2);
                expected[base] = matrix(0, 0) * initial[b][base] + matrix(0, 1) * initial[b][one];
                expected[one] = matrix(1, 0) * initial[b][base] + matrix(1, 1) * initial[b][one];
            }
            for (std::uint64_t i = 0; i < expected.size(); ++i)
                check_near<Prec>(actual[b][i], expected[i]);
        }
    }
}

TYPED_TEST(BatchedGateTest, ApplyI) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_batched_gate_apply<Prec, Space, gate::I<Prec>>(5);
}

TYPED_TEST(BatchedGateTest, GatePacketRunsStayWithinEachRow) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    for (std::uint64_t n : {1, 2, 3, 12}) {
        SCOPED_TRACE(n);
        // On HostSerial, 129 short rows also leave a partial block of flat indices.
        StateVectorBatched<Prec, Space> states(n == 12 ? 5 : 129, n);
        std::vector<std::vector<StdComplex>> initial(states.batch_size(),
                                                     std::vector<StdComplex>(states.dim()));
        for (std::uint64_t b = 0; b < states.batch_size(); ++b) {
            for (std::uint64_t i = 0; i < states.dim(); ++i) {
                // Unique amplitudes with both components exactly representable even in BF16.
                const auto k = b * states.dim() + i;
                initial[b][i] = StdComplex(1 + k % 128, 1 + k / 128);
            }
        }

        const auto check = [&](const std::vector<std::uint64_t>& targets,
                               const std::vector<std::uint64_t>& controls = {},
                               const std::vector<std::uint64_t>& values = {}) {
            SCOPED_TRACE(::testing::PrintToString(targets));
            SCOPED_TRACE(::testing::PrintToString(controls));
            // Each output reads the next target index, cyclically, and multiplies it by i.
            const auto dim = 1ULL << targets.size();
            ComplexMatrix matrix = ComplexMatrix::Zero(dim, dim);
            for (std::uint64_t r = 0; r < dim; ++r) matrix(r, (r + 1) % dim) = StdComplex(0, 1);
            states.load(initial);
            gate::DenseMatrix<Prec, Space>(targets, matrix, controls, values)
                ->update_quantum_state(states);
            const auto actual = states.get_amplitudes();
            for (std::uint64_t i = 0; i < states.dim(); ++i) {
                bool active = true;
                for (std::size_t j = 0; j < controls.size(); ++j)
                    active &= ((i >> controls[j]) & 1) == values[j];
                // Propagate the carry directly through the target qubits.
                auto src = i;
                for (auto q : targets) {
                    src ^= 1ULL << q;
                    if (src & (1ULL << q)) break;
                }
                for (std::uint64_t b = 0; b < states.batch_size(); ++b) {
                    const auto z = initial[b][src];
                    const auto expected = active ? StdComplex(-z.imag(), z.real()) : initial[b][i];
                    ASSERT_EQ(actual[b][i], expected) << "batch=" << b << " basis=" << i;
                }
            }
        };

        check({});
        check({0});
        if (n >= 2) check({0, 1});
        if (n >= 3) check({0, 1, 2});
        if (n >= 2) check({}, {0}, {1});
        if (n != 12) continue;

        // Exercise both sides of the packet cap, mixed lane/outer targets and open controls.
        for (std::uint64_t q : {4, 5, 6, 7}) check({q}, {11}, {0});
        check({11}, {5}, {1});
        check({0, 9}, {7}, {1});
        check({6, 11}, {8}, {0});
        check({0, 5, 11}, {8}, {1});
        check({7, 9, 11}, {5, 10}, {1, 0});

        // Low controls exercise strided runs, including a free bit below the control.
        // Adjacent controls leave no free bits between them.
        check({7, 9, 11}, {0, 1}, {1, 0});
        check({8, 11}, {1, 4}, {0, 1});
        check({7, 9, 11}, {0, 2}, {0, 1});
        for (std::uint64_t control : {0, 1}) {
            check({}, {control}, {1});
            check({11}, {control}, {0});
            check({4, 11}, {control}, {1});
            check({4, 7, 11}, {control, 6}, {0, 1});
        }
    }
}

TYPED_TEST(BatchedGateTest, ApplyGlobalPhase) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_batched_gate_apply<Prec, Space, gate::GlobalPhase<Prec>>(5);
}
TYPED_TEST(BatchedGateTest, ApplyX) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_batched_gate_apply<Prec, Space, gate::X<Prec>>(5, make_X);
}

TYPED_TEST(BatchedGateTest, ControlledPairsAcrossRows) {
    constexpr auto prec = TestFixture::Prec;
    // Two active pairs per row. A group of four spans two rows, while an odd
    // batch leaves an incomplete group.
    for (std::uint64_t rows : {3, 6}) {
        StateVectorBatched<prec, TestFixture::Space> states(rows, 3);
        std::vector input(rows, std::vector<StdComplex>(8));
        for (std::uint64_t r = 0; r < rows; ++r)
            for (std::uint64_t i = 0; i < 8; ++i) input[r][i] = 8 * r + i;
        states.load(input);
        gate::CX<prec>(0, 2)->update_quantum_state(states);
        const auto actual = states.get_amplitudes();
        for (std::uint64_t r = 0; r < rows; ++r)
            for (std::uint64_t i = 0; i < 8; ++i)
                EXPECT_EQ(actual[r][i], input[r][(i & 1) ? i ^ 4 : i]);
    }
}

TYPED_TEST(BatchedGateTest, ApplyY) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_batched_gate_apply<Prec, Space, gate::Y<Prec>>(5, make_Y);
}
TYPED_TEST(BatchedGateTest, ApplyZ) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_batched_gate_apply<Prec, Space, gate::Z<Prec>>(5, make_Z);
}
TYPED_TEST(BatchedGateTest, ApplyH) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_batched_gate_apply<Prec, Space, gate::H<Prec>>(5, make_H);
}
TYPED_TEST(BatchedGateTest, ApplyS) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_batched_gate_apply<Prec, Space, gate::S<Prec>>(5, make_S);
}
TYPED_TEST(BatchedGateTest, ApplySdag) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_batched_gate_apply<Prec, Space, gate::Sdag<Prec>>(5, make_Sdag);
}
TYPED_TEST(BatchedGateTest, ApplyT) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_batched_gate_apply<Prec, Space, gate::T<Prec>>(5, make_T);
}
TYPED_TEST(BatchedGateTest, ApplyTdag) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_batched_gate_apply<Prec, Space, gate::Tdag<Prec>>(5, make_Tdag);
}
TYPED_TEST(BatchedGateTest, ApplySqrtX) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_batched_gate_apply<Prec, Space, gate::SqrtX<Prec>>(5, make_SqrtX);
}
TYPED_TEST(BatchedGateTest, ApplySqrtY) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_batched_gate_apply<Prec, Space, gate::SqrtY<Prec>>(5, make_SqrtY);
}
TYPED_TEST(BatchedGateTest, ApplySqrtXdag) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_batched_gate_apply<Prec, Space, gate::SqrtXdag<Prec>>(5, make_SqrtXdag);
}
TYPED_TEST(BatchedGateTest, ApplySqrtYdag) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_batched_gate_apply<Prec, Space, gate::SqrtYdag<Prec>>(5, make_SqrtYdag);
}
TYPED_TEST(BatchedGateTest, ApplyP0) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_batched_gate_apply<Prec, Space, gate::P0<Prec>>(5, make_P0);
}
TYPED_TEST(BatchedGateTest, ApplyP1) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_batched_gate_apply<Prec, Space, gate::P1<Prec>>(5, make_P1);
}
TYPED_TEST(BatchedGateTest, ApplyRX) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_batched_gate_apply<Prec, Space, gate::RX<Prec>>(5, make_RX);
}
TYPED_TEST(BatchedGateTest, ApplyRY) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_batched_gate_apply<Prec, Space, gate::RY<Prec>>(5, make_RY);
}
TYPED_TEST(BatchedGateTest, ApplyRZ) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_batched_gate_apply<Prec, Space, gate::RZ<Prec>>(5, make_RZ);
}

TYPED_TEST(BatchedGateTest, ApplyIBMQ) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_batched_gate_apply_IBMQ<Prec, Space>(5, make_U);
}
TYPED_TEST(BatchedGateTest, ApplyTwoTargetGate) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_batched_gate_apply_two_target<Prec, Space>(5);
}
TYPED_TEST(BatchedGateTest, ApplySparseMatrixGate) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_batched_gate_apply_sparse<Prec, Space>(6);
}
TYPED_TEST(BatchedGateTest, ApplyDenseMatrixGate) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_batched_gate_apply_none_dense<Prec, Space>(6);
    run_random_batched_gate_apply_single_dense<Prec, Space>(6);
    run_random_batched_gate_apply_general_dense<Prec, Space>(6);
}
TYPED_TEST(BatchedGateTest, ApplyPauliGate) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    run_random_batched_gate_apply_pauli<Prec, Space>(5);
}

TYPED_TEST(BatchedGateTest, ApplyProbabilisticGate) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    {
        auto probgate = gate::Probabilistic<Prec>({.1, .9}, {gate::X<Prec>(0), gate::I<Prec>()});
        StateVectorBatched<Prec, Space> states(BATCH_SIZE, 1);
        ClassicalRegisterBatched classical_register(0, BATCH_SIZE);
        std::vector<std::vector<std::uint64_t>> befores, afters;
        std::vector<std::uint64_t> x_counts(BATCH_SIZE), i_counts(BATCH_SIZE);
        for (std::uint64_t seed : std::views::iota(0ULL, 100ULL)) {
            befores = states.sampling(1, seed);
            probgate->update_quantum_state(states, classical_register, seed);
            afters = states.sampling(1, seed);
            for (std::size_t i = 0; i < BATCH_SIZE; i++) {
                if (befores[i][0] != afters[i][0]) {
                    x_counts[i]++;
                } else {
                    i_counts[i]++;
                }
            }
        }
        // These test is probabilistic, but pass at least 99.9% cases.
        for (std::size_t i = 0; i < BATCH_SIZE; i++) {
            ASSERT_GT(x_counts[i], 0);
            ASSERT_GT(i_counts[i], 0);
            ASSERT_LT(x_counts[i], i_counts[i]);
        }
    }
}

TYPED_TEST(BatchedGateTest, ApplyMeasurementGate) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;

    StateVectorBatched<Prec, Space> states(BATCH_SIZE, 1);
    std::vector<std::vector<StdComplex>> amplitudes(BATCH_SIZE, std::vector<StdComplex>(2, 0.));
    ClassicalRegisterBatched classical_register(2, BATCH_SIZE);

    for (std::size_t i = 0; i < BATCH_SIZE; ++i) {
        amplitudes[i][i % 2] = 1.;
    }
    states.load(amplitudes);

    gate::Measurement<Prec>(0, 1)->update_quantum_state(states, classical_register, 0);

    const auto states_amp = states.get_amplitudes();
    for (std::size_t i = 0; i < BATCH_SIZE; ++i) {
        EXPECT_FALSE(classical_register[i][0]);
        EXPECT_EQ(classical_register[i][1], static_cast<bool>(i % 2));
        check_near<Prec>(states_amp[i][0], amplitudes[i][0]);
        check_near<Prec>(states_amp[i][1], amplitudes[i][1]);
    }
}

template <Precision Prec, ExecutionSpace Space>
void test_batched_gate(Gate<Prec> gate_control,
                       Gate<Prec> gate_simple,
                       std::uint64_t n_qubits,
                       std::uint64_t control_mask,
                       std::uint64_t control_value_mask) {
    StateVectorBatched<Prec, Space> states =
        StateVectorBatched<Prec, Space>::Haar_random_state(BATCH_SIZE, n_qubits, true);
    auto amplitudes = states.get_amplitudes();
    StateVectorBatched<Prec, Space> states_controlled(BATCH_SIZE,
                                                      n_qubits - std::popcount(control_mask));
    std::vector<std::vector<StdComplex>> amplitudes_controlled(
        BATCH_SIZE, std::vector<StdComplex>(states_controlled.dim()));
    for (std::size_t i = 0; i < BATCH_SIZE; i++) {
        for (std::uint64_t j = 0; j < states_controlled.dim(); j++) {
            amplitudes_controlled[i][j] =
                amplitudes[i][scaluq::internal::insert_zero_at_mask_positions(j, control_mask) |
                              control_value_mask];
        }
    }
    states_controlled.load(amplitudes_controlled);
    gate_control->update_quantum_state(states);
    gate_simple->update_quantum_state(states_controlled);
    amplitudes = states.get_amplitudes();
    amplitudes_controlled = states_controlled.get_amplitudes();
    for (std::uint64_t i = 0; i < BATCH_SIZE; i++) {
        for (std::uint64_t j : std::views::iota(0ULL, states_controlled.dim())) {
            check_near<Prec>(
                amplitudes_controlled[i][j],
                amplitudes[i][scaluq::internal::insert_zero_at_mask_positions(j, control_mask) |
                              control_value_mask]);
        }
    }
}

template <Precision Prec,
          ExecutionSpace Space,
          std::uint64_t num_target,
          std::uint64_t num_rotation,
          typename Factory>
void test_batched_standard_gate_control(Factory factory, std::uint64_t n) {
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
        test_batched_gate<Prec, Space>(g1, g2, n, control_mask, control_value_mask);
    } else if constexpr (num_target == 1 && num_rotation == 0) {
        Gate<Prec> g1 = factory(targets[0], controls, control_values);
        Gate<Prec> g2 =
            factory(targets[0] - std::popcount(control_mask & ((1ULL << targets[0]) - 1)), {}, {});
        test_batched_gate<Prec, Space>(g1, g2, n, control_mask, control_value_mask);
    } else if constexpr (num_target == 1 && num_rotation == 1) {
        Gate<Prec> g1 = factory(targets[0], angles[0], controls, control_values);
        Gate<Prec> g2 =
            factory(targets[0] - std::popcount(control_mask & ((1ULL << targets[0]) - 1)),
                    angles[0],
                    {},
                    {});
        test_batched_gate<Prec, Space>(g1, g2, n, control_mask, control_value_mask);
    } else if constexpr (num_target == 1 && num_rotation == 2) {
        Gate<Prec> g1 = factory(targets[0], angles[0], angles[1], controls, control_values);
        Gate<Prec> g2 =
            factory(targets[0] - std::popcount(control_mask & ((1ULL << targets[0]) - 1)),
                    angles[0],
                    angles[1],
                    {},
                    {});
        test_batched_gate<Prec, Space>(g1, g2, n, control_mask, control_value_mask);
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
        test_batched_gate<Prec, Space>(g1, g2, n, control_mask, control_value_mask);
    } else if constexpr (num_target == 2 && num_rotation == 0) {
        Gate<Prec> g1 = factory(targets[0], targets[1], controls, control_values);
        Gate<Prec> g2 =
            factory(targets[0] - std::popcount(control_mask & ((1ULL << targets[0]) - 1)),
                    targets[1] - std::popcount(control_mask & ((1ULL << targets[1]) - 1)),
                    {},
                    {});
        test_batched_gate<Prec, Space>(g1, g2, n, control_mask, control_value_mask);
    } else {
        FAIL();
    }
}

template <Precision Prec, ExecutionSpace Space, bool rotation>
void test_batched_pauli_control(std::uint64_t n) {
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
        Gate<Prec> g1 = gate::Pauli<Prec>(pauli1, controls, control_values);
        Gate<Prec> g2 = gate::Pauli<Prec>(pauli2, {});
        test_batched_gate<Prec, Space>(g1, g2, n, control_mask, control_value_mask);
    } else {
        double angle = random.uniform() * std::numbers::pi * 2;
        Gate<Prec> g1 = gate::PauliRotation<Prec>(pauli1, angle, controls, control_values);
        Gate<Prec> g2 = gate::PauliRotation<Prec>(pauli2, angle, {});
        test_batched_gate<Prec, Space>(g1, g2, n, control_mask, control_value_mask);
    }
}

template <Precision Prec, ExecutionSpace Space, std::uint64_t num_target>
void test_batched_matrix_control(std::uint64_t n_qubits) {
    Random random;
    std::vector<std::uint64_t> shuffled(n_qubits);
    std::iota(shuffled.begin(), shuffled.end(), 0ULL);
    for (std::uint64_t i : std::views::iota(0ULL, n_qubits) | std::views::reverse) {
        std::uint64_t j = random.int32() % (i + 1);
        if (i != j) std::swap(shuffled[i], shuffled[j]);
    }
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
        test_batched_gate<Prec, Space>(d1, d2, n_qubits, control_mask, control_value_mask);
        test_batched_gate<Prec, Space>(s1, s2, n_qubits, control_mask, control_value_mask);
    } else if constexpr (num_target == 1) {
        Eigen::Matrix<StdComplex, 2, 2, Eigen::RowMajor> U =
            get_eigen_matrix_random_one_target_unitary();
        ComplexMatrix mat(U.rows(), U.cols());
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
        test_batched_gate<Prec, Space>(d1, d2, n_qubits, control_mask, control_value_mask);
        test_batched_gate<Prec, Space>(s1, s2, n_qubits, control_mask, control_value_mask);
    } else if constexpr (num_target == 2) {
        Eigen::Matrix<StdComplex, 2, 2, Eigen::RowMajor> U1 =
            get_eigen_matrix_random_one_target_unitary();
        Eigen::Matrix<StdComplex, 2, 2, Eigen::RowMajor> U2 =
            get_eigen_matrix_random_one_target_unitary();
        auto U = scaluq::internal::kronecker_product(U2, U1);
        ComplexMatrix mat(U.rows(), U.cols());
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
        test_batched_gate<Prec, Space>(d1, d2, n_qubits, control_mask, control_value_mask);
        test_batched_gate<Prec, Space>(s1, s2, n_qubits, control_mask, control_value_mask);
    } else {
        Eigen::Matrix<StdComplex, 2, 2, Eigen::RowMajor> U1 =
            get_eigen_matrix_random_one_target_unitary();
        Eigen::Matrix<StdComplex, 2, 2, Eigen::RowMajor> U2 =
            get_eigen_matrix_random_one_target_unitary();
        Eigen::Matrix<StdComplex, 2, 2, Eigen::RowMajor> U3 =
            get_eigen_matrix_random_one_target_unitary();
        auto U =
            scaluq::internal::kronecker_product(U3, scaluq::internal::kronecker_product(U2, U1));
        ComplexMatrix mat(U.rows(), U.cols());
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
        test_batched_gate<Prec, Space>(d1, d2, n_qubits, control_mask, control_value_mask);
        test_batched_gate<Prec, Space>(s1, s2, n_qubits, control_mask, control_value_mask);
    }
}
TYPED_TEST(BatchedGateTest, Control) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    std::uint64_t n = 10;
    for ([[maybe_unused]] std::uint64_t _ : std::views::iota(0, 10)) {
        test_batched_standard_gate_control<Prec, Space, 0, 1>(gate::GlobalPhase<Prec>, n);
        test_batched_standard_gate_control<Prec, Space, 1, 0>(gate::X<Prec>, n);
        test_batched_standard_gate_control<Prec, Space, 1, 0>(gate::Y<Prec>, n);
        test_batched_standard_gate_control<Prec, Space, 1, 0>(gate::Z<Prec>, n);
        test_batched_standard_gate_control<Prec, Space, 1, 0>(gate::S<Prec>, n);
        test_batched_standard_gate_control<Prec, Space, 1, 0>(gate::Sdag<Prec>, n);
        test_batched_standard_gate_control<Prec, Space, 1, 0>(gate::T<Prec>, n);
        test_batched_standard_gate_control<Prec, Space, 1, 0>(gate::Tdag<Prec>, n);
        test_batched_standard_gate_control<Prec, Space, 1, 0>(gate::SqrtX<Prec>, n);
        test_batched_standard_gate_control<Prec, Space, 1, 0>(gate::SqrtXdag<Prec>, n);
        test_batched_standard_gate_control<Prec, Space, 1, 0>(gate::SqrtY<Prec>, n);
        test_batched_standard_gate_control<Prec, Space, 1, 0>(gate::SqrtYdag<Prec>, n);
        test_batched_standard_gate_control<Prec, Space, 1, 0>(gate::P0<Prec>, n);
        test_batched_standard_gate_control<Prec, Space, 1, 0>(gate::P1<Prec>, n);
        test_batched_standard_gate_control<Prec, Space, 1, 1>(gate::RX<Prec>, n);
        test_batched_standard_gate_control<Prec, Space, 1, 1>(gate::RY<Prec>, n);
        test_batched_standard_gate_control<Prec, Space, 1, 1>(gate::RZ<Prec>, n);
        test_batched_standard_gate_control<Prec, Space, 1, 1>(gate::U1<Prec>, n);
        test_batched_standard_gate_control<Prec, Space, 1, 2>(gate::U2<Prec>, n);
        test_batched_standard_gate_control<Prec, Space, 1, 3>(gate::U3<Prec>, n);
        test_batched_standard_gate_control<Prec, Space, 2, 0>(gate::Swap<Prec>, n);
        test_batched_standard_gate_control<Prec, Space, 2, 0>(gate::Ecr<Prec>, n);
        test_batched_pauli_control<Prec, Space, false>(n);
        test_batched_pauli_control<Prec, Space, true>(n);
        test_batched_matrix_control<Prec, Space, 0>(n);
        test_batched_matrix_control<Prec, Space, 1>(n);
        test_batched_matrix_control<Prec, Space, 2>(n);
        test_batched_matrix_control<Prec, Space, 3>(n);
    }
}
