#pragma once

#include <Kokkos_Core.hpp>
#include <Kokkos_Random.hpp>
#include <cmath>
#include <limits>
#include <scaluq/util/device_random.hpp>
#include <scaluq/util/random.hpp>
#include <scaluq/util/utility.hpp>

namespace scaluq::internal {
// A positive finite total permits unnormalized states. Clamp the draw below
// that total in the precision supported by the execution space.
template <ExecutionSpace Space, typename Probability>
std::vector<std::vector<std::uint64_t>> sample_probabilities(std::uint64_t batch_size,
                                                             std::uint64_t dim,
                                                             std::uint64_t count,
                                                             std::optional<std::uint64_t> seed,
                                                             Probability probability) {
    using Sp = SpaceType<Space>;
    using Accum = DeviceReductionFloat<Space>;
    std::vector result(batch_size, std::vector<std::uint64_t>(count));
    if (!count || !batch_size) return result;
    Kokkos::View<Accum**, Sp> cumulative("sampling_cumulative", batch_size, dim + 1);
    Kokkos::View<Accum*, Sp> totals("sampling_totals", batch_size);
    const auto checked_probability = KOKKOS_LAMBDA(std::uint64_t batch, std::uint64_t i) {
        const Accum p = probability(batch, i);
        return p >= Accum{0} && p <= std::numeric_limits<Accum>::max()
                   ? p
                   : std::numeric_limits<Accum>::quiet_NaN();
    };
    if constexpr (std::is_same_v<Accum, float>) {
        // The AdaptiveCpp path supports the range scan used by the original sampler.
        for (std::uint64_t batch = 0; batch < batch_size; ++batch) {
            Kokkos::parallel_scan(
                "sampling_cumulative",
                Kokkos::RangePolicy<Sp>(0, dim),
                KOKKOS_LAMBDA(std::uint64_t i, Accum& update, bool final) {
                    update += checked_probability(batch, i);
                    if (final) cumulative(batch, i + 1) = update;
                });
        }
        Kokkos::parallel_for(
            "sampling_totals",
            Kokkos::RangePolicy<Sp>(0, batch_size),
            KOKKOS_LAMBDA(std::uint64_t batch) { totals(batch) = cumulative(batch, dim); });
    } else {
        Kokkos::parallel_for(
            "sampling_cumulative",
            Kokkos::TeamPolicy<Sp>(batch_size, Kokkos::AUTO),
            KOKKOS_LAMBDA(const typename Kokkos::TeamPolicy<Sp>::member_type& team) {
                const auto batch = team.league_rank();
                Kokkos::parallel_scan(Kokkos::TeamThreadRange(team, dim),
                                      [&](std::uint64_t i, Accum& update, bool final) {
                                          update += checked_probability(batch, i);
                                          if (final) cumulative(batch, i + 1) = update;
                                      });
                team.team_barrier();
                Kokkos::single(Kokkos::PerTeam(team),
                               [&] { totals(batch) = cumulative(batch, dim); });
            });
    }
    auto upper = convert_view_to_vector<Accum, Space>(totals);
    for (Accum& total : upper) {
        if (!std::isfinite(total) || total <= Accum{0}) {
            throw std::invalid_argument(
                "Sampling requires finite nonnegative probabilities with a positive total.");
        }
        total = std::nextafter(total, Accum{0});
    }
    const auto limits = convert_vector_to_view<Accum, Space>(upper);
    Kokkos::View<std::uint64_t*, Sp> samples("samples", batch_size * count);
    RandomSource<Sp> random(resolve_seed(seed));
    Kokkos::parallel_for(
        "sampling_choose",
        Kokkos::RangePolicy<Sp>(0, batch_size * count),
        KOKKOS_LAMBDA(std::uint64_t idx) {
            const auto batch = idx / count;
            auto generator = random.get(idx, random_stream_sampling(0));
            const Accum limit = limits(batch);
            Accum r;
            if constexpr (std::is_same_v<Accum, float>)
                r = uniform01<Accum>(generator) * limit;
            else
                r = generator.drand(0., limit);
            std::uint64_t lo = 0, hi = dim + 1;
            while (hi - lo > 1) {
                const auto mid = (lo + hi) / 2;
                if (cumulative(batch, mid) > r)
                    hi = mid;
                else
                    lo = mid;
            }
            samples(idx) = lo;
            random.release(generator);
        });
    const auto host_samples = convert_view_to_vector<std::uint64_t, Space>(samples);
    for (std::uint64_t b = 0; b < batch_size; ++b) {
        std::copy_n(host_samples.begin() + b * count, count, result[b].begin());
    }
    return result;
}
}  // namespace scaluq::internal
