#include <scaluq/prec_space.hpp>
#include <scaluq/util/utility.hpp>

namespace scaluq {
namespace internal {
template <>
Matrix<Prec, Space> convert_external_matrix_to_internal_matrix<Prec, Space>(
    const ComplexMatrix& eigen_matrix) {
    std::uint64_t rows = eigen_matrix.rows();
    std::uint64_t cols = eigen_matrix.cols();
    Matrix<Prec, Space> ret(Kokkos::ViewAllocateWithoutInitializing("internal_matrix"), rows, cols);
    const SpaceType<Space> exec{};
    if constexpr (Prec == Precision::F64) {
        Kokkos::View<const Complex<Prec>**,
                     Kokkos::LayoutRight,
                     Kokkos::HostSpace,
                     Kokkos::MemoryTraits<Kokkos::Unmanaged>>
            host_view(reinterpret_cast<const Complex<Prec>*>(eigen_matrix.data()), rows, cols);
        Kokkos::deep_copy(exec, ret, host_view);
    } else {
        auto mat_h =
            Kokkos::create_mirror_view(Kokkos::WithoutInitializing, Kokkos::HostSpace{}, ret);
        using HostExec = typename decltype(mat_h)::execution_space;
        Kokkos::parallel_for(
            "convert_external_matrix_to_internal_matrix",
            Kokkos::MDRangePolicy<HostExec, Kokkos::Rank<2>>({0, 0}, {rows, cols}),
            [&](std::uint32_t r, std::uint32_t c) { mat_h(r, c) = eigen_matrix(r, c); });
        HostExec{}.fence();
        Kokkos::deep_copy(exec, ret, mat_h);
    }
    exec.fence();
    return ret;
}

template <>
ComplexMatrix convert_internal_matrix_to_external_matrix<Prec, Space>(
    const Matrix<Prec, Space>& matrix) {
    int rows = matrix.extent(0);
    int cols = matrix.extent(1);
    ComplexMatrix eigen_matrix(rows, cols);
    const SpaceType<Space> exec{};
    if constexpr (Prec == Precision::F64) {
        Kokkos::View<Complex<Prec>**, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
            host_view(reinterpret_cast<Complex<Prec>*>(eigen_matrix.data()), rows, cols);
        Kokkos::deep_copy(exec, host_view, matrix);
    } else {
        Kokkos::View<StdComplex**,
                     Kokkos::LayoutRight,
                     Kokkos::HostSpace,
                     Kokkos::MemoryTraits<Kokkos::Unmanaged>>
            host_view(eigen_matrix.data(), rows, cols);
        auto matrix_f64 =
            Kokkos::create_mirror_view(Kokkos::WithoutInitializing, SpaceType<Space>{}, host_view);
        Kokkos::parallel_for(
            "convert_internal_matrix_to_external_matrix",
            Kokkos::MDRangePolicy<Kokkos::Rank<2>, SpaceType<Space>>({0, 0}, {rows, cols}),
            KOKKOS_LAMBDA(std::uint64_t r, std::uint64_t c) {
                matrix_f64(r, c) = static_cast<StdComplex>(matrix(r, c));
            });
        Kokkos::deep_copy(exec, host_view, matrix_f64);
    }
    exec.fence();
    return eigen_matrix;
}

template <>
ComplexMatrix convert_csr_to_external_matrix<Prec, Space>(SparseMatrix<Prec, Space> mat) {
    ComplexMatrix eigen_matrix = ComplexMatrix::Zero(mat._rows, mat._cols);
    auto vals = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), mat._vals);
    auto col_idx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), mat._col_idx);
    auto row_ptr = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), mat._row_ptr);
    for (std::uint32_t i = 0; i < mat._rows; ++i) {
        for (std::uint32_t idx = row_ptr[i]; idx < row_ptr[i + 1]; ++idx) {
            eigen_matrix(i, col_idx[idx]) = vals[idx];
        }
    }
    return eigen_matrix;
}

}  // namespace internal
}  // namespace scaluq
