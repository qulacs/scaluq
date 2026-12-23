#include <Kokkos_Core.hpp>
#include <atomic>
#include <scaluq/kokkos.hpp>

namespace scaluq {
namespace {
std::atomic<std::uint64_t> host_parallel_threshold_bytes{default_host_parallel_threshold_bytes};
}

std::uint64_t get_host_parallel_threshold_bytes() {
    return host_parallel_threshold_bytes.load(std::memory_order_relaxed);
}

void set_host_parallel_threshold_bytes(std::uint64_t bytes) {
    host_parallel_threshold_bytes.store(bytes, std::memory_order_relaxed);
}

void initialize() { Kokkos::initialize(); }
void finalize() { Kokkos::finalize(); }
bool is_initialized() { return Kokkos::is_initialized(); }
bool is_finalized() { return Kokkos::is_finalized(); }
void synchronize() { Kokkos::fence(); }
}  // namespace scaluq
