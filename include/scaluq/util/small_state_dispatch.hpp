#pragma once

#include <Kokkos_Core.hpp>
#include <charconv>
#include <cstdlib>
#include <string_view>

#include "../types.hpp"

namespace scaluq::internal {

#ifdef KOKKOS_ENABLE_OPENMP
inline std::uint64_t small_state_serial_threshold() {
    static const auto threshold = [] {
        const char* setting = std::getenv("SCALUQ_SMALL_STATE_SERIAL_THRESHOLD");
        if (!setting) return std::uint64_t{0};
        const std::string_view value(setting);
        std::uint64_t limit = 0;
        const auto end = value.data() + value.size();
        const auto result = std::from_chars(value.data(), end, limit);
        return result.ec == std::errc{} && result.ptr == end ? limit : std::uint64_t{0};
    }();
    return threshold;
}
#endif

template <typename State, typename Policy, typename Functor>
void parallel_for_small_state(const State& state,
                              const char* label,
                              const Policy& policy,
                              const Functor& functor) {
#ifdef KOKKOS_ENABLE_OPENMP
    if constexpr (State::space == ExecutionSpace::Host) {
        const auto limit = small_state_serial_threshold();
        if (limit != 0 && state.flat_dim() <= limit) {
            for (auto i = policy.begin(); i < policy.end(); ++i) {
                functor(i);
            }
            return;
        }
    }
#else
    (void)state;
#endif
    Kokkos::parallel_for(label, policy, functor);
}
}  // namespace scaluq::internal
