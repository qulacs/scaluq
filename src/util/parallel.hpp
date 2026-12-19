#pragma once

#include <algorithm>
#include <scaluq/types.hpp>
#include <type_traits>

namespace scaluq::internal {

template <ExecutionSpace Space>
inline constexpr bool is_host_space =
    Space == ExecutionSpace::Host || Space == ExecutionSpace::HostSerial;

struct HostChunks {
    std::uint64_t workers = 1, width, extra = 0;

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
    auto run(std::uint64_t w, const Fn& fn) const {
        const auto begin = w * width + std::min(w, extra);
        return fn(begin, begin + width + (w < extra));
    }
};

template <ExecutionSpace Space, class Fn>
void parallel_for_host_chunks(const char* label,
                              std::uint64_t count,
                              std::uint64_t active_bytes,
                              const Fn& fn) {
    const auto chunks = HostChunks::split<Space>(count, active_bytes);
    if (chunks.workers == 1) return fn(std::uint64_t{0}, count);
    using Policy = Kokkos::RangePolicy<SpaceType<Space>>;
    Kokkos::parallel_for(label, Policy(0, chunks.workers).set_chunk_size(1), [=](std::uint64_t w) {
        chunks.run(w, fn);
    });
}

template <ExecutionSpace Space>
using ExecutionSpaceTag = std::integral_constant<ExecutionSpace, Space>;

// Split large rows when the batch cannot fill the team. Otherwise the outer
// loop owns parallelism and every row runs serially.
template <ExecutionSpace Space, class Fn>
void parallel_for_host_rows(const char* label,
                            std::uint64_t rows,
                            std::uint64_t row_bytes,
                            const Fn& fn) {
    if constexpr (Space == ExecutionSpace::Host) {
        if (rows < static_cast<std::uint64_t>(SpaceType<Space>().concurrency()) &&
            row_bytes >= get_host_parallel_threshold_bytes()) {
            for (std::uint64_t r = 0; r < rows; ++r) fn(ExecutionSpaceTag<Space>{}, r);
            return;
        }
    }
    parallel_for_host_chunks<Space>(label, rows, rows * row_bytes, [=](auto begin, auto end) {
        for (auto r = begin; r < end; ++r) fn(ExecutionSpaceTag<ExecutionSpace::HostSerial>{}, r);
    });
}

template <ExecutionSpace Space, class Result, class Fn>
Result parallel_reduce_host_chunks(const char* label,
                                   std::uint64_t count,
                                   std::uint64_t active_bytes,
                                   const Fn& fn) {
    const auto chunks = HostChunks::split<Space>(count, active_bytes);
    if (chunks.workers == 1) return fn(std::uint64_t{0}, count);
    using Policy = Kokkos::RangePolicy<SpaceType<Space>>;
    Result result{};
    Kokkos::parallel_reduce(
        label,
        Policy(0, chunks.workers).set_chunk_size(1),
        [=](std::uint64_t w, Result& sum) { sum += chunks.run(w, fn); },
        result);
    return result;
}

// Share one loop between the caller and the OpenMP workers.
template <class Op>
[[gnu::noinline]] void host_range(std::uint64_t begin, std::uint64_t end, const Op& op) {
    // A private copy lets GCC hoist invariant captures past stores in the loop.
    const Op local = op;
    for (auto i = begin; i < end; ++i) local(i);
}

template <ExecutionSpace Space, std::uint64_t BytesPerItem, class Op>
void parallel_for(const char* label, std::uint64_t count, const Op& op) {
    if constexpr (is_host_space<Space>) {
        parallel_for_host_chunks<Space>(
            label, count, count * BytesPerItem, [=](auto begin, auto end) {
                host_range(begin, end, op);
            });
    } else {
        Kokkos::parallel_for(label, Kokkos::RangePolicy<SpaceType<Space>>(0, count), op);
    }
}

}  // namespace scaluq::internal
