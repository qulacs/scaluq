#include "../../src/util/parallel.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <scaluq/gate/gate_factory.hpp>
#include <scaluq/state/state_vector.hpp>

#include "../test_environment.hpp"

#ifdef KOKKOS_ENABLE_OPENMP
#include <omp.h>
#endif

namespace {
using namespace scaluq;
using enum ExecutionSpace;
using scaluq::internal::HostChunks;
using scaluq::internal::parallel_for;
using scaluq::internal::SpaceType;

class HostDispatch : public testing::Test {
    const std::uint64_t saved = get_host_parallel_threshold_bytes();

public:
    ~HostDispatch() override { set_host_parallel_threshold_bytes(saved); }
};

TEST_F(HostDispatch, Threshold) {
    EXPECT_EQ(get_host_parallel_threshold_bytes(), 32 * 1024u);
    set_host_parallel_threshold_bytes(12345);
    EXPECT_EQ(get_host_parallel_threshold_bytes(), 12345u);
}

TEST_F(HostDispatch, Partition) {
    set_host_parallel_threshold_bytes(0);
    EXPECT_EQ(HostChunks::split<HostSerial>(17, 0).workers, 1u);
    const std::uint64_t threads = SpaceType<Host>().concurrency();
    for (const auto count : std::array<std::uint64_t, 4>{0, 1, 2, 2 * threads + 1}) {
        const auto chunks = HostChunks::split<Host>(count, 0);
        EXPECT_EQ(chunks.workers, count <= 1 ? 1 : std::min(count, threads));
        std::uint64_t next = 0;
        for (std::uint64_t w = 0; w < chunks.workers; ++w) {
            chunks.run(w, [&](auto begin, auto end) {
                EXPECT_EQ(begin, next);
                EXPECT_EQ(end - begin, count / chunks.workers + (w < count % chunks.workers));
                next = end;
            });
        }
        EXPECT_EQ(next, count);
    }
}

template <ExecutionSpace Space>
void check_dispatch(std::uint64_t bytes, bool allow_parallel) {
    std::array<int, 17> ids;
    const auto record = [&](std::uint64_t i) {
#ifdef KOKKOS_ENABLE_OPENMP
        ids[i] = omp_get_thread_num();
#else
        ids[i] = 0;
#endif
    };
    ids.fill(-1);
    parallel_for<Space>("parallel_for", ids.size(), bytes, record);
    const auto [lo, hi] = std::minmax_element(ids.begin(), ids.end());
    EXPECT_EQ(*lo, 0);
    EXPECT_EQ(*hi > 0, allow_parallel && SpaceType<Space>().concurrency() > 1);
}

TEST_F(HostDispatch, ThresholdBoundary) {
    constexpr auto threshold = default_host_parallel_threshold_bytes;
    set_host_parallel_threshold_bytes(threshold);
    check_dispatch<Host>(threshold - 1, false);
    check_dispatch<Host>(threshold, true);
    set_host_parallel_threshold_bytes(0);
    check_dispatch<Host>(0, true);
    check_dispatch<HostSerial>(threshold, false);
    set_host_parallel_threshold_bytes(std::numeric_limits<std::uint64_t>::max());
    check_dispatch<Host>(threshold, false);
}

template <Precision Prec>
void check_gate_kernels() {
    constexpr std::uint64_t n = 7;
    constexpr std::size_t dim = 1ULL << n;
    constexpr double tolerance = Prec == Precision::F64   ? 1e-12
                                 : Prec == Precision::F32 ? 1e-6
                                                          : 2e-2;
    std::vector<StdComplex> init(dim);
    for (std::size_t i = 0; i < dim; ++i) {
        init[i] = {static_cast<double>(static_cast<int>(i % 15) - 7) / 8.0,
                   static_cast<double>(static_cast<int>((i * 5) % 15) - 7) / 8.0};
    }
    ComplexMatrix matrix(2, 2);
    matrix << StdComplex(0.75, 0.0), StdComplex(0.0, 0.25), StdComplex(0.0, -0.25),
        StdComplex(0.5, 0.25);

    const auto apply_ref_2x2 = [&](std::vector<StdComplex> v,
                                   std::uint64_t target,
                                   std::uint64_t control_mask,
                                   std::uint64_t control_value_mask) {
        const auto bit = 1ULL << target;
        for (std::size_t i = 0; i < v.size(); ++i) {
            if ((i & bit) != 0 || (i & control_mask) != control_value_mask) continue;
            const auto a = v[i];
            const auto b = v[i | bit];
            v[i] = matrix(0, 0) * a + matrix(0, 1) * b;
            v[i | bit] = matrix(1, 0) * a + matrix(1, 1) * b;
        }
        return v;
    };
    const auto apply_ref_swap = [](std::vector<StdComplex> v, std::uint64_t q0, std::uint64_t q1) {
        const auto b0 = 1ULL << q0;
        const auto b1 = 1ULL << q1;
        for (std::size_t i = 0; i < v.size(); ++i) {
            if ((i & b0) != 0 && (i & b1) == 0) std::swap(v[i], v[(i ^ b0) | b1]);
        }
        return v;
    };

    const auto ref_dense_simd = apply_ref_2x2(init, 3, 0, 0);
    const auto ref_dense_scalar = apply_ref_2x2(init, 0, 1ULL << 1, 1ULL << 1);
    const auto ref_swap_simd = apply_ref_swap(init, 3, 4);
    const auto ref_swap_scalar = apply_ref_swap(init, 0, 1);

    const auto dense_simd = gate::DenseMatrix<Prec, Host>({3}, matrix);
    const auto dense_scalar = gate::DenseMatrix<Prec, Host>({0}, matrix, {1}, {1});
    const auto swap_simd = gate::Swap<Prec>(3, 4);
    const auto swap_scalar = gate::Swap<Prec>(0, 1);

    StateVector<Prec, Host> state(n);
    const auto verify =
        [&](const Gate<Prec>& g, const std::vector<StdComplex>& expected, double tol) {
            state.load(init);
            g->update_quantum_state(state);
            const auto actual = state.get_amplitudes();
            for (std::size_t i = 0; i < dim; ++i) ASSERT_LE(std::abs(actual[i] - expected[i]), tol);
        };

    for (const auto threshold :
         std::array<std::uint64_t, 2>{0, std::numeric_limits<std::uint64_t>::max()}) {
        set_host_parallel_threshold_bytes(threshold);
        verify(dense_simd, ref_dense_simd, tolerance);
        verify(dense_scalar, ref_dense_scalar, tolerance);
        verify(swap_simd, ref_swap_simd, 0.0);
        verify(swap_scalar, ref_swap_scalar, 0.0);
    }
}

TEST_F(HostDispatch, GateKernelsAcrossThresholds) {
#ifdef SCALUQ_FLOAT64
    check_gate_kernels<Precision::F64>();
#endif
#ifdef SCALUQ_FLOAT32
    check_gate_kernels<Precision::F32>();
#endif
#ifdef SCALUQ_FLOAT16
    check_gate_kernels<Precision::F16>();
#endif
#ifdef SCALUQ_BFLOAT16
    check_gate_kernels<Precision::BF16>();
#endif
}
}  // namespace
