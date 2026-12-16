#include <bit>
#include <scaluq/prec_space.hpp>
#include <scaluq/state/density_matrix.hpp>
#include <scaluq/util/device_random.hpp>
#include <scaluq/util/math.hpp>
#include <stdexcept>
#include <type_traits>

#include "sampling.hpp"

namespace scaluq {
namespace {
// The flattened range can exceed the 32-bit index type used by some backends.
template <typename Exec>
using MatrixRangePolicy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::int64_t>>;
}  // namespace

template <Precision Prec, ExecutionSpace Space>
DensityMatrix<Prec, Space>::DensityMatrix(std::uint64_t n_qubits)
    : _n_qubits(n_qubits),
      _dim(1ULL << n_qubits),
      _is_hermitian(true),
      _raw(Kokkos::ViewAllocateWithoutInitializing("state"), this->_dim, this->_dim) {
    set_zero_state();
}

template <Precision Prec, ExecutionSpace Space>
DensityMatrix<Prec, Space>::DensityMatrix(RawView view, bool is_hermitian)
    : _dim(view.extent(0)), _is_hermitian(is_hermitian), _raw(view) {
    if (_dim != view.extent(1) || (_dim != 0 && !std::has_single_bit(_dim))) {
        throw std::invalid_argument(
            "DensityMatrix: RawView must be empty or square with a power-of-two dimension.");
    }
    _n_qubits = _dim == 0 ? 0 : std::bit_width(_dim) - 1;
}

template <Precision Prec, ExecutionSpace Space>
DensityMatrix<Prec, Space>::DensityMatrix(const StateVector<Prec, Space>& other)
    : _n_qubits(other.n_qubits()),
      _dim(other.dim()),
      _is_hermitian(true),
      _raw(Kokkos::ViewAllocateWithoutInitializing("state"), this->_dim, this->_dim) {
    this->load(other);
}

template <Precision Prec, ExecutionSpace Space>
StdComplex DensityMatrix<Prec, Space>::get_coherence_at(std::uint64_t row_index,
                                                        std::uint64_t col_index) const {
    if (row_index >= this->_dim || col_index >= this->_dim) {
        throw std::runtime_error(
            "DensityMatrix::get_coherence_at: Row index or column index is out of range.");
    }
    Kokkos::View<ComplexType, Kokkos::HostSpace> host_view("single_value");
    Kokkos::deep_copy(host_view, Kokkos::subview(_raw, row_index, col_index));
    ComplexType val = host_view();
    return StdComplex(static_cast<double>(val.real()), static_cast<double>(val.imag()));
}

template <Precision Prec, ExecutionSpace Space>
void DensityMatrix<Prec, Space>::set_coherence_at(std::uint64_t row_index,
                                                  std::uint64_t col_index,
                                                  StdComplex c) {
    if (row_index >= this->_dim || col_index >= this->_dim) {
        throw std::runtime_error(
            "DensityMatrix::set_coherence_at: Row index or column index is out of range.");
    }
    Kokkos::View<ComplexType, Kokkos::HostSpace> host_view("single_value");
    host_view() = c;
    Kokkos::deep_copy(Kokkos::subview(_raw, row_index, col_index), host_view());
    _is_hermitian &= (row_index == col_index) && (c.imag() == 0);
}

template <Precision Prec, ExecutionSpace Space>
void DensityMatrix<Prec, Space>::set_coherence_pair_at(std::uint64_t row_index,
                                                       std::uint64_t col_index,
                                                       StdComplex c) {
    if (row_index >= this->_dim || col_index >= this->_dim) {
        throw std::runtime_error(
            "DensityMatrix::set_coherence_pair_at: Row index or column index is out of range.");
    }
    Kokkos::View<ComplexType, Kokkos::HostSpace> host_view("single_value");
    host_view() = c;
    Kokkos::deep_copy(Kokkos::subview(_raw, row_index, col_index), host_view());
    if (row_index != col_index) {
        host_view() = internal::conj(host_view());
        Kokkos::deep_copy(Kokkos::subview(_raw, col_index, row_index), host_view());
    }
}

template <Precision Prec, ExecutionSpace Space>
ComplexMatrix DensityMatrix<Prec, Space>::get_matrix() const {
    auto host_view = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), this->_raw);
    ComplexMatrix matrix(this->_dim, this->_dim);
    matrix.setZero();
    for (std::uint64_t i = 0; i < this->_dim; i++) {
        for (std::uint64_t j = 0; j < this->_dim; j++) {
            matrix(i, j) = StdComplex(static_cast<double>(host_view(i, j).real()),
                                      static_cast<double>(host_view(i, j).imag()));
        }
    }
    return matrix;
}
template <Precision Prec, ExecutionSpace Space>
DensityMatrix<Prec, Space> DensityMatrix<Prec, Space>::copy() const {
    auto new_state = DensityMatrix<Prec, Space>::uninitialized_state(this->_n_qubits);
    new_state._is_hermitian = this->_is_hermitian;
    Kokkos::deep_copy(new_state._raw, this->_raw);
    return new_state;
}
template <Precision Prec, ExecutionSpace Space>
DensityMatrix<Prec, ExecutionSpace::Default> DensityMatrix<Prec, Space>::copy_to_default_space()
    const {
    auto new_state =
        DensityMatrix<Prec, ExecutionSpace::Default>::uninitialized_state(this->_n_qubits);
    new_state._is_hermitian = this->_is_hermitian;
    // _raw is LayoutRight in every space, so a direct cross-space deep_copy is valid.
    Kokkos::deep_copy(new_state._raw, this->_raw);
    return new_state;
}
template <Precision Prec, ExecutionSpace Space>
DensityMatrix<Prec, ExecutionSpace::Host> DensityMatrix<Prec, Space>::copy_to_host_space() const {
    auto new_state =
        DensityMatrix<Prec, ExecutionSpace::Host>::uninitialized_state(this->_n_qubits);
    new_state._is_hermitian = this->_is_hermitian;
    Kokkos::deep_copy(new_state._raw, this->_raw);
    return new_state;
}

template <Precision Prec, ExecutionSpace Space>
void DensityMatrix<Prec, Space>::load(const ComplexMatrix& other, bool is_hermitian) {
    if (static_cast<std::uint64_t>(other.rows()) != _dim ||
        static_cast<std::uint64_t>(other.cols()) != _dim) {
        throw std::runtime_error(
            "DensityMatrix::load(const ComplexMatrix&): Input matrix size "
            "does not match density matrix size.");
    }
    _is_hermitian = is_hermitian;
    const auto n_qubits = _n_qubits;
    const auto mask = _dim - 1;
    const auto convert = [&](const auto& dst, const auto& exec) {
        using Exec = std::remove_cvref_t<decltype(exec)>;
        Kokkos::parallel_for("load_from_ComplexMatrix",
                             MatrixRangePolicy<Exec>(exec, 0, _dim * _dim),
                             [&](std::uint64_t idx) {
                                 const std::uint64_t r = idx >> n_qubits;
                                 const std::uint64_t c = idx & mask;
                                 const auto& v = other(r, c);
                                 dst(r, c) = ComplexType(static_cast<FloatType>(v.real()),
                                                         static_cast<FloatType>(v.imag()));
                             });
        // Complete the reads from the borrowed matrix before returning.
        exec.fence();
    };
    if constexpr (std::is_same_v<typename ExecutionSpaceType::memory_space, Kokkos::HostSpace>) {
        convert(_raw, ExecutionSpaceType{});
    } else {
        Kokkos::View<ComplexType**, Kokkos::LayoutRight, Kokkos::HostSpace> staging(
            Kokkos::ViewAllocateWithoutInitializing("load_staging"), _dim, _dim);
        convert(staging, Kokkos::DefaultHostExecutionSpace{});
        Kokkos::deep_copy(_raw, staging);
    }
}

template <Precision Prec, ExecutionSpace Space>
void DensityMatrix<Prec, Space>::load(const DensityMatrix& other) {
    if (other.n_qubits() != this->n_qubits()) {
        throw std::runtime_error(
            "DensityMatrix::load(const DensityMatrix&): Input density matrix size does not match "
            "density matrix size.");
    }
    this->_is_hermitian = other._is_hermitian;
    Kokkos::deep_copy(this->_raw, other._raw);
}

template <Precision Prec, ExecutionSpace Space>
void DensityMatrix<Prec, Space>::load(const StateVector<Prec, Space>& other) {
    if (other.n_qubits() != this->n_qubits()) {
        throw std::runtime_error(
            "DensityMatrix::load(const StateVector&): Input state vector size does not match "
            "density matrix size.");
    }
    this->_is_hermitian = true;
    Kokkos::parallel_for(
        "load_from_StateVector",
        MatrixRangePolicy<ExecutionSpaceType>(0, _dim * _dim),
        KOKKOS_CLASS_LAMBDA(std::uint64_t idx) {
            const std::uint64_t r = idx >> _n_qubits;
            const std::uint64_t c = idx & (_dim - 1);
            _raw(r, c) = other._raw(r) * internal::conj(other._raw(c));
        });
}

template <Precision Prec, ExecutionSpace Space>
[[nodiscard]] DensityMatrix<Prec, Space> DensityMatrix<Prec, Space>::uninitialized_state(
    std::uint64_t n_qubits) {
    DensityMatrix<Prec, Space> state;
    state._n_qubits = n_qubits;
    state._dim = 1ULL << n_qubits;
    state._is_hermitian = false;
    state._raw = RawView(Kokkos::ViewAllocateWithoutInitializing("state"), state._dim, state._dim);
    return state;
}

template <Precision Prec, ExecutionSpace Space>
[[nodiscard]] DensityMatrix<Prec, Space> DensityMatrix<Prec, Space>::Haar_random_state(
    std::uint64_t n_qubits, std::optional<std::uint64_t> seed) {
    auto state(DensityMatrix<Prec, Space>::uninitialized_state(n_qubits));
    state.set_Haar_random_state(seed);
    return state;
}

template <Precision Prec, ExecutionSpace Space>
void DensityMatrix<Prec, Space>::set_zero_state() {
    this->_is_hermitian = true;
    // Assign first-touch writes to the same threads as flat row-major CPU gate kernels.
    Kokkos::parallel_for(
        "set_zero_state",
        MatrixRangePolicy<ExecutionSpaceType>(0, _dim * _dim),
        KOKKOS_CLASS_LAMBDA(std::uint64_t idx) {
            const std::uint64_t r = idx >> _n_qubits;
            const std::uint64_t c = idx & (_dim - 1);
            _raw(r, c) = (r == 0 && c == 0);
        });
}

template <Precision Prec, ExecutionSpace Space>
void DensityMatrix<Prec, Space>::set_zero_norm_state() {
    this->_is_hermitian = true;
    Kokkos::deep_copy(_raw, 0);
}

template <Precision Prec, ExecutionSpace Space>
void DensityMatrix<Prec, Space>::set_computational_basis(std::uint64_t basis) {
    if (basis >= this->_dim) {
        throw std::runtime_error(
            "DensityMatrix::set_computational_basis: Basis index is out of range.");
    }
    this->_is_hermitian = true;
    Kokkos::parallel_for(
        "set_computational_basis",
        MatrixRangePolicy<ExecutionSpaceType>(0, _dim * _dim),
        KOKKOS_CLASS_LAMBDA(std::uint64_t idx) {
            const std::uint64_t r = idx >> _n_qubits;
            const std::uint64_t c = idx & (_dim - 1);
            _raw(r, c) = (r == basis && c == basis);
        });
}

template <Precision Prec, ExecutionSpace Space>
void DensityMatrix<Prec, Space>::set_Haar_random_state(std::optional<std::uint64_t> seed) {
    auto random_pure_state = StateVector<Prec, Space>::Haar_random_state(this->_n_qubits, seed);
    this->_is_hermitian = true;
    this->load(random_pure_state);
}

template <Precision Prec, ExecutionSpace Space>
StdComplex DensityMatrix<Prec, Space>::get_trace() const {
    using Accum = internal::DeviceReductionFloat<Space>;
    Kokkos::complex<Accum> trace;
    Kokkos::parallel_reduce(
        "get_trace",
        Kokkos::RangePolicy<internal::SpaceType<Space>>(0, this->_dim),
        KOKKOS_CLASS_LAMBDA(std::uint64_t i, Kokkos::complex<Accum>& tmp) {
            tmp += internal::to_reduction_complex<Accum>(_raw(i, i));
        },
        trace);
    return StdComplex(static_cast<double>(trace.real()), static_cast<double>(trace.imag()));
}

template <Precision Prec, ExecutionSpace Space>
DensityMatrix<Prec, Space> DensityMatrix<Prec, Space>::get_partial_trace(
    const std::vector<std::uint64_t>& traced_out_qubits) const {
    if (traced_out_qubits.empty()) {
        return this->copy();
    }
    if (*std::ranges::max_element(traced_out_qubits) >= this->_n_qubits) {
        throw std::runtime_error(
            "DensityMatrix::get_partial_trace: Input vector for traced out qubits contains "
            "invalid "
            "qubit index.");
    }

    const std::uint64_t traced_out_mask = internal::vector_to_mask(traced_out_qubits);
    if (std::popcount(traced_out_mask) != static_cast<int>(traced_out_qubits.size())) {
        throw std::runtime_error(
            "DensityMatrix::get_partial_trace: Input vector for traced out qubits contains "
            "duplicate indices.");
    }
    const std::uint64_t traced_out_dim = 1ULL << traced_out_qubits.size();
    const std::uint64_t remaining_dim = this->_dim / traced_out_dim;
    const std::uint64_t remaining_qubits = this->_n_qubits - traced_out_qubits.size();
    auto result =
        DensityMatrix<Prec, Space>::uninitialized_state(this->_n_qubits - traced_out_qubits.size());
    result._is_hermitian = this->_is_hermitian;
    Kokkos::parallel_for(
        "get_partial_trace",
        Kokkos::TeamPolicy<internal::SpaceType<Space>>(
            internal::SpaceType<Space>(), remaining_dim * remaining_dim, Kokkos::AUTO),
        KOKKOS_CLASS_LAMBDA(
            const Kokkos::TeamPolicy<internal::SpaceType<Space>>::member_type& team) {
            std::uint64_t i = team.league_rank() >> remaining_qubits;
            std::uint64_t j = team.league_rank() & (remaining_dim - 1);
            std::uint64_t row_base = internal::insert_zero_at_mask_positions(i, traced_out_mask);
            std::uint64_t col_base = internal::insert_zero_at_mask_positions(j, traced_out_mask);
            ComplexType sum = 0;
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, traced_out_dim),
                [&](std::uint64_t k, ComplexType& internal_sum) {
                    std::uint64_t row_index =
                        row_base | internal::insert_zero_at_mask_positions(k, ~traced_out_mask);
                    std::uint64_t col_index =
                        col_base | internal::insert_zero_at_mask_positions(k, ~traced_out_mask);
                    internal_sum += _raw(row_index, col_index);
                },
                sum);
            result._raw(i, j) = sum;
        });
    return result;
}

template <Precision Prec, ExecutionSpace Space>
void DensityMatrix<Prec, Space>::normalize() {
    const auto value = get_trace();
    if (!std::isfinite(value.real()) || !std::isfinite(value.imag()) || value == StdComplex(0.)) {
        throw std::invalid_argument("Cannot normalize a matrix with non-finite or zero trace.");
    }
    const ComplexType trace(value);
    Kokkos::parallel_for(
        "normalize",
        MatrixRangePolicy<ExecutionSpaceType>(0, _dim * _dim),
        KOKKOS_CLASS_LAMBDA(std::uint64_t idx) {
            const std::uint64_t r = idx >> _n_qubits;
            const std::uint64_t c = idx & (_dim - 1);
            _raw(r, c) /= trace;
        });
}

template <Precision Prec, ExecutionSpace Space>
double DensityMatrix<Prec, Space>::get_purity() const {
    if (!this->_is_hermitian) {
        throw std::runtime_error(
            "DensityMatrix::get_purity: Purity is only defined for hermitian "
            "density matrices.");
    }
    using Accum = internal::DeviceReductionFloat<Space>;
    Accum purity{0.0f};
    Kokkos::parallel_reduce(
        "get_purity",
        MatrixRangePolicy<ExecutionSpaceType>(0, _dim * _dim),
        KOKKOS_CLASS_LAMBDA(std::uint64_t idx, Accum& tmp) {
            const std::uint64_t r = idx >> _n_qubits;
            const std::uint64_t c = idx & (_dim - 1);
            tmp += static_cast<Accum>(internal::squared_norm(_raw(r, c)));
        },
        purity);
    return static_cast<double>(purity);
}

template <Precision Prec, ExecutionSpace Space>
double DensityMatrix<Prec, Space>::get_zero_probability(std::uint64_t target_qubit_index) const {
    if (target_qubit_index >= this->_n_qubits) {
        throw std::runtime_error(
            "DensityMatrix::get_zero_probability: Target qubit index is out of range.");
    }
    if (!this->_is_hermitian) {
        throw std::runtime_error(
            "DensityMatrix::get_zero_probability: Zero probability is only defined for hermitian "
            "density matrices.");
    }
    using Accum = internal::DeviceReductionFloat<Space>;
    Accum zero_prob{0.0f};
    Kokkos::parallel_reduce(
        "get_zero_probability",
        Kokkos::RangePolicy<internal::SpaceType<Space>>(0, this->_dim >> 1),
        KOKKOS_CLASS_LAMBDA(std::uint64_t i, Accum& internal_sum) {
            std::uint64_t basis = internal::insert_zero_to_basis_index(i, target_qubit_index);
            internal_sum += static_cast<Accum>(_raw(basis, basis).real());
        },
        zero_prob);
    return static_cast<double>(zero_prob);
}

template <Precision Prec, ExecutionSpace Space>
double DensityMatrix<Prec, Space>::get_marginal_probability(
    const std::vector<std::uint64_t>& measured_values) const {
    if (measured_values.size() != this->_n_qubits) {
        throw std::runtime_error(
            "DensityMatrix::get_marginal_probability: Input vector size does not match number of "
            "qubits.");
    }
    if (!this->_is_hermitian) {
        throw std::runtime_error(
            "DensityMatrix::get_marginal_probability: Marginal probability is only defined for "
            "hermitian density matrices.");
    }
    std::vector<std::uint64_t> target_index;
    std::vector<std::uint64_t> target_value;
    for (std::uint64_t i = 0; i < measured_values.size(); ++i) {
        std::uint64_t measured_value = measured_values[i];
        if (measured_value == 0 || measured_value == 1) {
            target_index.push_back(i);
            target_value.push_back(measured_value);
        } else if (measured_value != DensityMatrix<Prec, Space>::UNMEASURED) {
            throw std::runtime_error(
                "Error: DensityMatrix::get_marginal_probability(const vector<std::uint64_t>&): "
                "Invalid qubit state specified. Each qubit state must be 0, 1, or "
                "DensityMatrix::UNMEASURED.");
        }
    }

    using Accum = internal::DeviceReductionFloat<Space>;
    Accum sum{0.0f};
    auto d_target_index = internal::convert_vector_to_view<std::uint64_t, Space>(target_index);
    auto d_target_value = internal::convert_vector_to_view<std::uint64_t, Space>(target_value);

    Kokkos::parallel_reduce(
        "marginal_prob",
        Kokkos::RangePolicy<internal::SpaceType<Space>>(0, this->_dim >> target_index.size()),
        KOKKOS_CLASS_LAMBDA(std::uint64_t i, Accum& lsum) {
            std::uint64_t basis = i;
            for (std::uint64_t cursor = 0; cursor < d_target_index.size(); cursor++) {
                std::uint64_t insert_index = d_target_index(cursor);
                basis = internal::insert_zero_to_basis_index(basis, insert_index);
                basis |= d_target_value(cursor) << insert_index;
            }
            lsum += static_cast<Accum>(_raw(basis, basis).real());
        },
        sum);

    return static_cast<double>(sum);
}

template <Precision Prec, ExecutionSpace Space>
std::vector<std::uint64_t> DensityMatrix<Prec, Space>::sampling(
    std::uint64_t sampling_count, std::optional<std::uint64_t> seed) const {
    if (!this->_is_hermitian) {
        throw std::runtime_error(
            "DensityMatrix::sampling: Sampling is only defined for hermitian density matrices.");
    }

    const auto matrix = _raw;
    using Accum = internal::DeviceReductionFloat<Space>;
    return internal::sample_probabilities<Space>(
        1, _dim, sampling_count, seed, KOKKOS_LAMBDA(std::uint64_t, std::uint64_t i) {
            return static_cast<Accum>(matrix(i, i).real());
        })[0];
}

template <Precision Prec, ExecutionSpace Space>
double DensityMatrix<Prec, Space>::get_computational_basis_entropy() const {
    if (!this->_is_hermitian) {
        throw std::runtime_error(
            "DensityMatrix::get_computational_basis_entropy: Computational basis entropy is only "
            "defined for hermitian density matrices.");
    }
    using Accum = internal::DeviceReductionFloat<Space>;
    Accum entropy{0.0f};
    Kokkos::parallel_reduce(
        "computational_basis_entropy",
        Kokkos::RangePolicy<internal::SpaceType<Space>>(0, this->_dim),
        KOKKOS_CLASS_LAMBDA(std::uint64_t i, Accum& lsum) {
            const FloatType prob = _raw(i, i).real();
            if (prob > FloatType{0.0f}) {
                lsum += static_cast<Accum>(-prob * internal::log2(prob));
            }
        },
        entropy);
    return static_cast<double>(entropy);
}

template <Precision Prec, ExecutionSpace Space>
void DensityMatrix<Prec, Space>::add_density_matrix_with_coef(StdComplex coef,
                                                              const DensityMatrix& other) {
    if (other.n_qubits() != this->n_qubits()) {
        throw std::runtime_error(
            "DensityMatrix::add_density_matrix_with_coef: Input density matrix size does not match "
            "density matrix size.");
    }
    if (!other._is_hermitian || coef.imag() != 0) {
        this->_is_hermitian = false;
    }
    const ComplexType weight(coef);
    Kokkos::parallel_for(
        "add_density_matrix_with_coef",
        MatrixRangePolicy<ExecutionSpaceType>(0, _dim * _dim),
        KOKKOS_CLASS_LAMBDA(std::uint64_t idx) {
            const std::uint64_t r = idx >> _n_qubits;
            const std::uint64_t c = idx & (_dim - 1);
            _raw(r, c) += weight * other._raw(r, c);
        });
}

template <Precision Prec, ExecutionSpace Space>
void DensityMatrix<Prec, Space>::multiply_coef(StdComplex coef) {
    if (coef.imag() != 0) {
        this->_is_hermitian = false;
    }
    const ComplexType weight(coef);
    Kokkos::parallel_for(
        "multiply_coef",
        MatrixRangePolicy<ExecutionSpaceType>(0, _dim * _dim),
        KOKKOS_CLASS_LAMBDA(std::uint64_t idx) {
            const std::uint64_t r = idx >> _n_qubits;
            const std::uint64_t c = idx & (_dim - 1);
            _raw(r, c) *= weight;
        });
}

template <Precision Prec, ExecutionSpace Space>
std::string DensityMatrix<Prec, Space>::to_string() const {
    std::stringstream os;
    auto matrix = this->get_matrix();
    os << "Qubit Count : " << _n_qubits << '\n';
    os << "Dimension : " << _dim << '\n';
    os << "Is Hermitian : " << std::boolalpha << _is_hermitian << '\n';
    os << "Density Matrix : \n";
    auto binary = [](std::uint64_t n, std::uint64_t len) {
        std::string tmp;
        while (len--) {
            tmp += ((n >> len) & 1) + '0';
        }
        return tmp;
    };
    for (std::uint64_t i = 0; i < _dim; ++i) {
        auto i_binary = binary(i, _n_qubits);
        for (std::uint64_t j = 0; j < _dim; ++j) {
            os << "  (" << i_binary << ", " << binary(j, _n_qubits) << ") : " << matrix(i, j)
               << std::endl;
        }
    }
    return os.str();
}

template class DensityMatrix<internal::Prec, internal::Space>;

}  // namespace scaluq
