#include <algorithm>
#include <scaluq/types.hpp>
#include <vector>

#ifdef KOKKOS_ENABLE_OPENMP
#include <omp.h>
#endif

#include "../../src/util/parallel.hpp"
#include "../test_environment.hpp"

namespace scaluq {
namespace {
class ParallelFor : public ::testing::Test {
    const std::uint64_t saved = get_host_parallel_threshold_bytes();

    void TearDown() override { set_host_parallel_threshold_bytes(saved); }
};

template <ExecutionSpace Space>
bool check_range(std::uint64_t count) {
    std::vector<int> visits(count);
    std::vector<int> worker(count);
    internal::parallel_for<Space, 8>("check_range", count, [&](std::uint64_t i) {
        ++visits[i];
#ifdef KOKKOS_ENABLE_OPENMP
        worker[i] = omp_get_thread_num();
#endif
    });
    EXPECT_EQ(visits, std::vector<int>(count, 1));
    return std::any_of(worker.begin(), worker.end(), [](int id) { return id != 0; });
}

TEST_F(ParallelFor, HostBoundary) {
    const auto workers = Kokkos::DefaultHostExecutionSpace().concurrency();
    const std::uint64_t count = 3 * workers + 1;
    set_host_parallel_threshold_bytes(8 * count + 1);
    EXPECT_EQ(get_profile_info().threshold_source, "manual");
    EXPECT_EQ(get_profile_info().host_parallel_threshold_bytes, 8 * count + 1);
    EXPECT_FALSE(check_range<ExecutionSpace::Host>(count));
    set_host_parallel_threshold_bytes(8 * count);
    EXPECT_EQ(check_range<ExecutionSpace::Host>(count), workers > 1);
    set_host_parallel_threshold_bytes(0);
    EXPECT_EQ(check_range<ExecutionSpace::Host>(count), workers > 1);
    EXPECT_FALSE(check_range<ExecutionSpace::HostSerial>(count));
    EXPECT_FALSE(check_range<ExecutionSpace::Host>(0));
    if (workers > 2) {
        EXPECT_TRUE(check_range<ExecutionSpace::Host>(workers - 1));
    }
    EXPECT_FALSE(check_range<ExecutionSpace::Host>(1));
}
}  // namespace
}  // namespace scaluq
