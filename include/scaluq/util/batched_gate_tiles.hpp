#pragma once

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <bit>
#include <cstdint>

namespace scaluq::internal {

struct BatchedGateTiles {
    struct Tile {
        std::uint64_t batch_id;
        std::uint64_t begin;
        std::uint64_t end;
    };

    std::uint64_t width;
    std::uint64_t count;

    BatchedGateTiles(std::uint64_t batch_size, std::uint64_t basis_count) {
        constexpr std::uint64_t target_teams = 128;
        const auto desired_count = 1 + (target_teams - 1) / std::max(batch_size, std::uint64_t{1});
        const auto desired_width = basis_count / desired_count + (basis_count % desired_count != 0);

        // A gate operates over a power-of-two basis range, so every tile has the same width.
        width = std::min(std::max(basis_count, std::uint64_t{1}),
                         std::bit_ceil(std::clamp<std::uint64_t>(desired_width, 1024, 16384)));
        count = basis_count / width;
    }

    KOKKOS_INLINE_FUNCTION Tile tile_for_rank(std::uint64_t league_rank) const {
        const auto begin = league_rank % count * width;
        return {league_rank / count, begin, begin + width};
    }
};

}  // namespace scaluq::internal
