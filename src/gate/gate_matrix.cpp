#include <bit>
#include <cmath>
#include <limits>
#include <scaluq/gate/gate_matrix.hpp>
#include <scaluq/prec_space.hpp>

#ifndef SCALUQ_STATIC_ANALYSIS
#include <Eigen/LU>
#endif

#include "update_ops.hpp"
#include "update_ops_matrix_fixed.hpp"

namespace scaluq::internal {
template <Precision Prec, ExecutionSpace Space>
DenseMatrixGateImpl<Prec, Space>::DenseMatrixGateImpl(std::uint64_t target_mask,
                                                      std::uint64_t control_mask,
                                                      std::uint64_t control_value_mask,
                                                      const ComplexMatrix& mat,
                                                      bool is_unitary)
    : GateBase<Prec>(target_mask, control_mask, control_value_mask), _is_unitary(is_unitary) {
    if (mat.rows() == 1 && mat.cols() == 1) {
        _matrix = Complex<Prec>(static_cast<Float<Prec>>(mat(0, 0).real()),
                                static_cast<Float<Prec>>(mat(0, 0).imag()));
    } else if (mat.rows() == 2 && mat.cols() == 2) {
        Matrix2x2<Prec> matrix;
        for (std::uint64_t i = 0; i < 2; ++i) {
            for (std::uint64_t j = 0; j < 2; ++j) {
                matrix[i][j] = Complex<Prec>(static_cast<Float<Prec>>(mat(i, j).real()),
                                             static_cast<Float<Prec>>(mat(i, j).imag()));
            }
        }
        _matrix = matrix;
    } else if (mat.rows() == 4 && mat.cols() == 4) {
        Matrix4x4<Prec> matrix;
        for (std::uint64_t i = 0; i < 4; ++i) {
            for (std::uint64_t j = 0; j < 4; ++j) {
                matrix[i][j] = Complex<Prec>(static_cast<Float<Prec>>(mat(i, j).real()),
                                             static_cast<Float<Prec>>(mat(i, j).imag()));
            }
        }
        _matrix = matrix;
    } else if (mat.rows() == 8 && mat.cols() == 8) {
        Matrix8x8<Prec> matrix;
        for (std::uint64_t i = 0; i < 8; ++i) {
            for (std::uint64_t j = 0; j < 8; ++j) {
                matrix[i][j] = Complex<Prec>(static_cast<Float<Prec>>(mat(i, j).real()),
                                             static_cast<Float<Prec>>(mat(i, j).imag()));
            }
        }
        _matrix = matrix;
    } else {
        _matrix = convert_external_matrix_to_internal_matrix<Prec, Space>(mat);
    }
}
template <Precision Prec, ExecutionSpace Space>
std::shared_ptr<const GateBase<Prec>> DenseMatrixGateImpl<Prec, Space>::get_inverse() const {
    ComplexMatrix mat_eigen = get_matrix();
    ComplexMatrix inv_eigen;
    if (_is_unitary) {
        inv_eigen = mat_eigen.adjoint();
    } else {
        const Eigen::FullPivLU<ComplexMatrix> decomposition(mat_eigen);
        if (!decomposition.isInvertible()) {
            throw std::runtime_error("DenseMatrixGate::get_inverse(): matrix is singular.");
        }
        inv_eigen = decomposition.inverse();
    }
    return std::make_shared<const DenseMatrixGateImpl>(
        this->_target_mask, this->_control_mask, this->_control_value_mask, inv_eigen, _is_unitary);
}
template <Precision Prec, ExecutionSpace Space>
Matrix<Prec, Space> DenseMatrixGateImpl<Prec, Space>::get_matrix_internal() const {
    if (std::holds_alternative<Matrix<Prec, Space>>(_matrix)) {
        const auto& matrix = std::get<Matrix<Prec, Space>>(_matrix);
        Matrix<Prec, Space> ret("return matrix", matrix.extent(0), matrix.extent(1));
        Kokkos::deep_copy(ret, matrix);
        return ret;
    }

    ComplexMatrix external;
    if (std::holds_alternative<Complex<Prec>>(_matrix)) {
        const auto& matrix = std::get<Complex<Prec>>(_matrix);
        external.resize(1, 1);
        external(0, 0) = static_cast<StdComplex>(matrix);
    } else if (std::holds_alternative<Matrix2x2<Prec>>(_matrix)) {
        const auto& matrix = std::get<Matrix2x2<Prec>>(_matrix);
        external.resize(2, 2);
        for (std::uint64_t i = 0; i < 2; ++i) {
            for (std::uint64_t j = 0; j < 2; ++j) {
                external(i, j) = static_cast<StdComplex>(matrix[i][j]);
            }
        }
    } else if (std::holds_alternative<Matrix4x4<Prec>>(_matrix)) {
        const auto& matrix = std::get<Matrix4x4<Prec>>(_matrix);
        external.resize(4, 4);
        for (std::uint64_t i = 0; i < 4; ++i) {
            for (std::uint64_t j = 0; j < 4; ++j) {
                external(i, j) = static_cast<StdComplex>(matrix[i][j]);
            }
        }
    } else if (std::holds_alternative<Matrix8x8<Prec>>(_matrix)) {
        const auto& matrix = std::get<Matrix8x8<Prec>>(_matrix);
        external.resize(8, 8);
        for (std::uint64_t i = 0; i < 8; ++i) {
            for (std::uint64_t j = 0; j < 8; ++j) {
                external(i, j) = static_cast<StdComplex>(matrix[i][j]);
            }
        }
    }
    return convert_external_matrix_to_internal_matrix<Prec, Space>(external);
}
template <Precision Prec, ExecutionSpace Space>
ComplexMatrix DenseMatrixGateImpl<Prec, Space>::get_matrix() const {
    if (std::holds_alternative<Matrix<Prec, Space>>(_matrix)) {
        const auto& matrix = std::get<Matrix<Prec, Space>>(_matrix);
        return convert_internal_matrix_to_external_matrix<Prec, Space>(matrix);
    } else if (std::holds_alternative<Complex<Prec>>(_matrix)) {
        const auto& matrix = std::get<Complex<Prec>>(_matrix);
        ComplexMatrix ret(1, 1);
        ret(0, 0) = static_cast<StdComplex>(matrix);
        return ret;
    } else if (std::holds_alternative<Matrix2x2<Prec>>(_matrix)) {
        const auto& matrix = std::get<Matrix2x2<Prec>>(_matrix);
        ComplexMatrix ret(2, 2);
        for (std::uint64_t i = 0; i < 2; ++i) {
            for (std::uint64_t j = 0; j < 2; ++j) {
                ret(i, j) = static_cast<StdComplex>(matrix[i][j]);
            }
        }
        return ret;
    } else if (std::holds_alternative<Matrix4x4<Prec>>(_matrix)) {
        const auto& matrix = std::get<Matrix4x4<Prec>>(_matrix);
        ComplexMatrix ret(4, 4);
        for (std::uint64_t i = 0; i < 4; ++i) {
            for (std::uint64_t j = 0; j < 4; ++j) {
                ret(i, j) = static_cast<StdComplex>(matrix[i][j]);
            }
        }
        return ret;
    } else {
        const auto& matrix = std::get<Matrix8x8<Prec>>(_matrix);
        ComplexMatrix ret(8, 8);
        for (std::uint64_t i = 0; i < 8; ++i) {
            for (std::uint64_t j = 0; j < 8; ++j) {
                ret(i, j) = static_cast<StdComplex>(matrix[i][j]);
            }
        }
        return ret;
    }
}
template <Precision Prec, ExecutionSpace Space>
std::string DenseMatrixGateImpl<Prec, Space>::to_string(const std::string& indent) const {
    std::ostringstream ss;
    ss << indent << "Gate Type: DenseMatrix\n";
    ss << this->get_qubit_info_as_string(indent);
    return ss.str();
}
#define DEFINE_DENSE_MATRIX_GATE_UPDATE(ContextClass, state_member, TargetSpace)            \
    template <Precision Prec, ExecutionSpace GateSpace>                                     \
    void DenseMatrixGateImpl<Prec, GateSpace>::update_quantum_state(                        \
        ContextClass<Prec, TargetSpace>& context) const {                                   \
        if constexpr (GateSpace == TargetSpace) {                                           \
            this->check_qubit_mask_within_bounds(*context.state_member);                    \
            if (std::holds_alternative<Complex<Prec>>(_matrix)) {                           \
                fixed_dense_matrix_gate(                                                    \
                    0,                                                                      \
                    this->_control_mask,                                                    \
                    this->_control_value_mask,                                              \
                    FixedMatrix<Prec, 1>{{{{std::get<Complex<Prec>>(_matrix)}}}},           \
                    *context.state_member);                                                 \
            } else if (std::holds_alternative<Matrix2x2<Prec>>(_matrix)) {                  \
                fixed_dense_matrix_gate(this->_target_mask,                                 \
                                        this->_control_mask,                                \
                                        this->_control_value_mask,                          \
                                        std::get<Matrix2x2<Prec>>(_matrix),                 \
                                        *context.state_member);                             \
            } else if (std::holds_alternative<Matrix4x4<Prec>>(_matrix)) {                  \
                fixed_dense_matrix_gate(this->_target_mask,                                 \
                                        this->_control_mask,                                \
                                        this->_control_value_mask,                          \
                                        std::get<Matrix4x4<Prec>>(_matrix),                 \
                                        *context.state_member);                             \
            } else if (std::holds_alternative<Matrix8x8<Prec>>(_matrix)) {                  \
                fixed_dense_matrix_gate(this->_target_mask,                                 \
                                        this->_control_mask,                                \
                                        this->_control_value_mask,                          \
                                        std::get<Matrix8x8<Prec>>(_matrix),                 \
                                        *context.state_member);                             \
            } else {                                                                        \
                multi_dense_matrix_gate(this->_target_mask,                                 \
                                        this->_control_mask,                                \
                                        this->_control_value_mask,                          \
                                        std::get<Matrix<Prec, GateSpace>>(_matrix),         \
                                        *context.state_member);                             \
            }                                                                               \
        } else {                                                                            \
            throw std::runtime_error(                                                       \
                "Error: DenseMatrixGateImpl::update_quantum_state(" #ContextClass           \
                "& state_vector): Trying to run on " #TargetSpace                           \
                " execution space, but the gate is defined on different execution space."); \
        }                                                                                   \
    }
DEFINE_DENSE_MATRIX_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Host)
DEFINE_DENSE_MATRIX_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Host)
DEFINE_DENSE_MATRIX_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::HostSerial)
DEFINE_DENSE_MATRIX_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::HostSerial)
#ifdef SCALUQ_USE_DEVICE
DEFINE_DENSE_MATRIX_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Default)
DEFINE_DENSE_MATRIX_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Default)
#endif
#undef DEFINE_DENSE_MATRIX_GATE_UPDATE

#define DEFINE_DENSE_MATRIX_GATE_DM_UPDATE(TargetSpace)                                 \
    template <Precision Prec, ExecutionSpace GateSpace>                                 \
    void DenseMatrixGateImpl<Prec, GateSpace>::update_quantum_state(                    \
        ExecutionContextDensityMatrix<Prec, TargetSpace>& context) const {              \
        if constexpr (GateSpace == TargetSpace) {                                       \
            this->check_qubit_mask_within_bounds(*context.state);                       \
            if (std::holds_alternative<Complex<Prec>>(_matrix)) {                       \
                zero_target_dense_matrix_gate(this->_control_mask,                      \
                                              this->_control_value_mask,                \
                                              std::get<Complex<Prec>>(_matrix),         \
                                              *context.state);                          \
            } else if (std::holds_alternative<Matrix2x2<Prec>>(_matrix)) {              \
                one_target_dense_matrix_gate(this->_target_mask,                        \
                                             this->_control_mask,                       \
                                             this->_control_value_mask,                 \
                                             std::get<Matrix2x2<Prec>>(_matrix),        \
                                             *context.state);                           \
            } else if (std::holds_alternative<Matrix4x4<Prec>>(_matrix)) {              \
                two_target_dense_matrix_gate(this->_target_mask,                        \
                                             this->_control_mask,                       \
                                             this->_control_value_mask,                 \
                                             std::get<Matrix4x4<Prec>>(_matrix),        \
                                             *context.state);                           \
            } else if (std::holds_alternative<Matrix8x8<Prec>>(_matrix)) {              \
                multi_dense_matrix_gate(this->_target_mask,                             \
                                        this->_control_mask,                            \
                                        this->_control_value_mask,                      \
                                        get_matrix_internal(),                          \
                                        *context.state);                                \
            } else {                                                                    \
                multi_dense_matrix_gate(this->_target_mask,                             \
                                        this->_control_mask,                            \
                                        this->_control_value_mask,                      \
                                        std::get<Matrix<Prec, GateSpace>>(_matrix),     \
                                        *context.state);                                \
            }                                                                           \
        } else {                                                                        \
            throw std::runtime_error(                                                   \
                "Error: DenseMatrixGateImpl::update_quantum_state("                     \
                "ExecutionContextDensityMatrix& state): Trying to run on " #TargetSpace \
                " execution space, but the gate is defined on different execution "     \
                "space.");                                                              \
        }                                                                               \
    }
DEFINE_DENSE_MATRIX_GATE_DM_UPDATE(ExecutionSpace::Host)
DEFINE_DENSE_MATRIX_GATE_DM_UPDATE(ExecutionSpace::HostSerial)
#ifdef SCALUQ_USE_DEVICE
DEFINE_DENSE_MATRIX_GATE_DM_UPDATE(ExecutionSpace::Default)
#endif
#undef DEFINE_DENSE_MATRIX_GATE_DM_UPDATE
template class DenseMatrixGateImpl<Prec, Space>;

template <Precision Prec, ExecutionSpace Space>
SparseMatrixGateImpl<Prec, Space>::SparseMatrixGateImpl(std::uint64_t target_mask,
                                                        std::uint64_t control_mask,
                                                        std::uint64_t control_value_mask,
                                                        const SparseComplexMatrix& mat)
    : GateBase<Prec>(target_mask, control_mask, control_value_mask),
      _matrix(SparseMatrix<Prec, Space>(mat)),
      num_nnz(mat.nonZeros()) {}
template <Precision Prec, ExecutionSpace Space>
std::shared_ptr<const GateBase<Prec>> SparseMatrixGateImpl<Prec, Space>::get_inverse() const {
    const auto target_count = std::popcount(this->_target_mask);
    if (target_count >= 64 || _matrix._rows != (std::uint64_t{1} << target_count) ||
        _matrix._cols != _matrix._rows) {
        throw std::runtime_error(
            "SparseMatrixGate::get_inverse(): matrix dimensions must match the number of targets.");
    }
    const ComplexMatrix mat = get_matrix();
    if (!mat.allFinite()) {
        throw std::runtime_error(
            "SparseMatrixGate::get_inverse(): matrix contains non-finite values.");
    }
    const Eigen::FullPivLU<ComplexMatrix> decomposition(mat);
    if (!decomposition.isInvertible()) {
        throw std::runtime_error("SparseMatrixGate::get_inverse(): matrix is singular.");
    }
    const ComplexMatrix inverse = decomposition.inverse();
    if (!inverse.allFinite()) {
        throw std::runtime_error(
            "SparseMatrixGate::get_inverse(): inverted matrix contains non-finite values.");
    }
    if constexpr (Prec != Precision::F64) {
        // Use format limits directly because the backend half types differ.
        constexpr double limit = [] {
            if constexpr (Prec == Precision::F16) {
                return 0x1.ffcp15;  // IEEE binary16
            } else if constexpr (Prec == Precision::BF16) {
                return 0x1.fep127;  // bfloat16
            } else {
                return static_cast<double>(std::numeric_limits<float>::max());
            }
        }();
        for (decltype(inverse.cols()) col = 0; col < inverse.cols(); ++col) {
            for (decltype(inverse.rows()) row = 0; row < inverse.rows(); ++row) {
                const auto value = inverse(row, col);
                if (std::abs(value.real()) > limit || std::abs(value.imag()) > limit) {
                    throw std::runtime_error(
                        "SparseMatrixGate::get_inverse(): inverse exceeds the gate precision.");
                }
            }
        }
    }
    // The inverse of a sparse matrix is generally dense, so return a dense matrix gate.
    return std::make_shared<const DenseMatrixGateImpl<Prec, Space>>(
        this->_target_mask, this->_control_mask, this->_control_value_mask, inverse);
}
template <Precision Prec, ExecutionSpace Space>
Matrix<Prec, Space> SparseMatrixGateImpl<Prec, Space>::get_matrix_internal() const {
    Matrix<Prec, Space> ret("return matrix", _matrix._rows, _matrix._cols);
    auto _row_ptr = _matrix._row_ptr;
    auto _col_idx = _matrix._col_idx;
    auto _vals = _matrix._vals;
    Kokkos::parallel_for(
        "get_matrix_internal",
        Kokkos::TeamPolicy<SpaceType<Space>>(SpaceType<Space>(), _matrix._rows, Kokkos::AUTO),
        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<SpaceType<Space>>::member_type& team) {
            std::uint64_t r = team.league_rank();
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, _row_ptr[r], _row_ptr[r + 1]),
                                 [&](std::uint64_t idx) { ret(r, _col_idx[idx]) = _vals[idx]; });
        });
    return ret;
}
template <Precision Prec, ExecutionSpace Space>
ComplexMatrix SparseMatrixGateImpl<Prec, Space>::get_matrix() const {
    return convert_csr_to_external_matrix(_matrix);
}
template <Precision Prec, ExecutionSpace Space>
std::string SparseMatrixGateImpl<Prec, Space>::to_string(const std::string& indent) const {
    std::ostringstream ss;
    ss << indent << "Gate Type: SparseMatrix\n";
    ss << this->get_qubit_info_as_string(indent);
    return ss.str();
}

#define DEFINE_SPARSE_MATRIX_GATE_UPDATE(ContextClass, state_member, TargetSpace)           \
    template <Precision Prec, ExecutionSpace GateSpace>                                     \
    void SparseMatrixGateImpl<Prec, GateSpace>::update_quantum_state(                       \
        ContextClass<Prec, TargetSpace>& context) const {                                   \
        if constexpr (GateSpace == TargetSpace) {                                           \
            this->check_qubit_mask_within_bounds(*context.state_member);                    \
            sparse_matrix_gate(this->_target_mask,                                          \
                               this->_control_mask,                                         \
                               this->_control_value_mask,                                   \
                               _matrix,                                                     \
                               *context.state_member);                                      \
        } else {                                                                            \
            throw std::runtime_error(                                                       \
                "Error: SparseMatrixGateImpl::update_quantum_state(" #ContextClass          \
                "& state_vector): Trying to run on " #TargetSpace                           \
                " execution space, but the gate is defined on different execution space."); \
        }                                                                                   \
    }
DEFINE_SPARSE_MATRIX_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Host)
DEFINE_SPARSE_MATRIX_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Host)
DEFINE_SPARSE_MATRIX_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::HostSerial)
DEFINE_SPARSE_MATRIX_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::HostSerial)
#ifdef SCALUQ_USE_DEVICE
DEFINE_SPARSE_MATRIX_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Default)
DEFINE_SPARSE_MATRIX_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Default)
#endif
#undef DEFINE_SPARSE_MATRIX_GATE_UPDATE

// ≤2 targets: densify so the register-resident block kernels are used.
// More targets: CSR-based team kernel that only visits stored entries.
#define DEFINE_SPARSE_MATRIX_GATE_DM_UPDATE(TargetSpace)                                           \
    template <Precision Prec, ExecutionSpace GateSpace>                                            \
    void SparseMatrixGateImpl<Prec, GateSpace>::update_quantum_state(                              \
        ExecutionContextDensityMatrix<Prec, TargetSpace>& context) const {                         \
        if constexpr (GateSpace == TargetSpace) {                                                  \
            this->check_qubit_mask_within_bounds(*context.state);                                  \
            const auto n_targets = std::popcount(this->_target_mask);                              \
            if (n_targets <= 2) {                                                                  \
                const ComplexMatrix dense = get_matrix();                                          \
                auto at = [&](int r, int c) {                                                      \
                    return Complex<Prec>(static_cast<Float<Prec>>(dense(r, c).real()),             \
                                         static_cast<Float<Prec>>(dense(r, c).imag()));            \
                };                                                                                 \
                if (n_targets == 0) {                                                              \
                    zero_target_dense_matrix_gate(                                                 \
                        this->_control_mask, this->_control_value_mask, at(0, 0), *context.state); \
                } else if (n_targets == 1) {                                                       \
                    Matrix2x2<Prec> m = {{{{at(0, 0), at(0, 1)}}, {{at(1, 0), at(1, 1)}}}};        \
                    one_target_dense_matrix_gate(this->_target_mask,                               \
                                                 this->_control_mask,                              \
                                                 this->_control_value_mask,                        \
                                                 m,                                                \
                                                 *context.state);                                  \
                } else {                                                                           \
                    Matrix4x4<Prec> m;                                                             \
                    for (int r = 0; r < 4; ++r)                                                    \
                        for (int c = 0; c < 4; ++c) m[r][c] = at(r, c);                            \
                    two_target_dense_matrix_gate(this->_target_mask,                               \
                                                 this->_control_mask,                              \
                                                 this->_control_value_mask,                        \
                                                 m,                                                \
                                                 *context.state);                                  \
                }                                                                                  \
            } else {                                                                               \
                sparse_matrix_gate(this->_target_mask,                                             \
                                   this->_control_mask,                                            \
                                   this->_control_value_mask,                                      \
                                   _matrix,                                                        \
                                   *context.state);                                                \
            }                                                                                      \
        } else {                                                                                   \
            throw std::runtime_error(                                                              \
                "Error: SparseMatrixGateImpl::update_quantum_state("                               \
                "ExecutionContextDensityMatrix& state): Trying to run on " #TargetSpace            \
                " execution space, but the gate is defined on different execution space.");        \
        }                                                                                          \
    }
DEFINE_SPARSE_MATRIX_GATE_DM_UPDATE(ExecutionSpace::Host)
DEFINE_SPARSE_MATRIX_GATE_DM_UPDATE(ExecutionSpace::HostSerial)
#ifdef SCALUQ_USE_DEVICE
DEFINE_SPARSE_MATRIX_GATE_DM_UPDATE(ExecutionSpace::Default)
#endif
#undef DEFINE_SPARSE_MATRIX_GATE_DM_UPDATE
template class SparseMatrixGateImpl<Prec, Space>;

template <Precision Prec, ExecutionSpace Space>
std::shared_ptr<const DenseMatrixGateImpl<Prec, Space>>
GetGateFromJson<DenseMatrixGateImpl<Prec, Space>>::get(const Json& j) {
    auto control_qubits = j.at("control").get<std::vector<std::uint64_t>>();
    auto control_values = j.at("control_value").get<std::vector<std::uint64_t>>();
    return std::make_shared<const DenseMatrixGateImpl<Prec, Space>>(
        vector_to_mask(j.at("target").get<std::vector<std::uint64_t>>()),
        vector_to_mask(control_qubits),
        vector_to_mask(control_qubits, control_values),
        j.at("matrix").get<ComplexMatrix>());
}
template struct GetGateFromJson<DenseMatrixGateImpl<Prec, Space>>;
template <Precision Prec, ExecutionSpace Space>
std::shared_ptr<const SparseMatrixGateImpl<Prec, Space>>
GetGateFromJson<SparseMatrixGateImpl<Prec, Space>>::get(const Json& j) {
    auto control_qubits = j.at("control").get<std::vector<std::uint64_t>>();
    auto control_values = j.at("control_value").get<std::vector<std::uint64_t>>();
    return std::make_shared<const SparseMatrixGateImpl<Prec, Space>>(
        vector_to_mask(j.at("target").get<std::vector<std::uint64_t>>()),
        vector_to_mask(control_qubits),
        vector_to_mask(control_qubits, control_values),
        j.at("matrix").get<SparseComplexMatrix>());
}
template struct GetGateFromJson<SparseMatrixGateImpl<Prec, Space>>;
}  // namespace scaluq::internal
