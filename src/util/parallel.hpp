#pragma once

#include <algorithm>
#include <scaluq/types.hpp>

namespace scaluq::internal {

template <ExecutionSpace Space>
inline constexpr bool is_host_space =
    Space == ExecutionSpace::Host || Space == ExecutionSpace::HostSerial;

struct HostChunks {
    std::uint64_t workers, width, extra;

    template <ExecutionSpace Space>
    static HostChunks split(std::uint64_t count, [[maybe_unused]] std::uint64_t active_bytes) {
        static_assert(is_host_space<Space>);
#ifdef KOKKOS_ENABLE_OPENMP
        if constexpr (Space == ExecutionSpace::Host) {
            if (count > 1 && active_bytes >= get_host_parallel_threshold_bytes()) {
                const auto workers =
                    std::min<std::uint64_t>(count, SpaceType<Space>().concurrency());
                return {workers, count / workers, count % workers};
            }
        }
#endif
        return {1, count, 0};
    }

    template <class Fn>
    void run(std::uint64_t w, const Fn& fn) const {
        const auto begin = w * width + std::min(w, extra);
        fn(begin, begin + width + (w < extra));
    }
};

// Share one loop between the caller and the OpenMP workers.
template <class Op>
[[gnu::noinline]] void host_range(std::uint64_t begin, std::uint64_t end, const Op& op) {
    // A private copy lets GCC hoist invariant captures past stores in the loop.
    const Op local = op;
    for (auto i = begin; i < end; ++i) local(i);
}

template <ExecutionSpace Space, class Op>
void parallel_for(const char* label,
                  std::uint64_t count,
                  std::uint64_t active_bytes,
                  const Op& op) {
    if constexpr (is_host_space<Space>) {
        const HostChunks chunks = HostChunks::split<Space>(count, active_bytes);
        if (chunks.workers == 1) {
            host_range(0, count, op);
            return;
        }
        Kokkos::parallel_for(
            label, Kokkos::RangePolicy<SpaceType<Space>>(0, chunks.workers), [=](std::uint64_t w) {
                chunks.run(w, [&](auto begin, auto end) { host_range(begin, end, op); });
            });
    } else {
        Kokkos::parallel_for(label, Kokkos::RangePolicy<SpaceType<Space>>(0, count), op);
    }
}

}  // namespace scaluq::internal
