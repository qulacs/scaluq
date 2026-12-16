#pragma once

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <scaluq/util/device_random.hpp>
#include <scaluq/util/random.hpp>
#include <scaluq/util/utility.hpp>

namespace scaluq::internal {
// SplitMix64 finalizer used to derive a uniform draw for each shot.
KOKKOS_INLINE_FUNCTION std::uint64_t mix_sampling_bits(std::uint64_t bits) {
    bits = (bits ^ (bits >> 30)) * 0xbf58476d1ce4e5b9ULL;
    bits = (bits ^ (bits >> 27)) * 0x94d049bb133111ebULL;
    return bits ^ (bits >> 31);
}

template <typename Table>
KOKKOS_INLINE_FUNCTION std::uint64_t sampling_interval(const Table& tables,
                                                       std::uint64_t batch,
                                                       std::uint64_t begin,
                                                       std::uint64_t end,
                                                       double target) {
    // The initial lower bound may be implicit. Only read entries inside the interval.
    while (end - begin > 1) {
        const auto mid = begin + (end - begin) / 2;
        if (tables(batch, mid) > target)
            end = mid;
        else
            begin = mid;
    }
    return begin;
}

// AdaptiveCpp Metal uses a range scan and a single-precision cumulative table.
template <ExecutionSpace Space, typename Probability>
std::vector<std::vector<std::uint64_t>> sample_probabilities_range(
    std::uint64_t batch_size,
    std::uint64_t dim,
    std::uint64_t count,
    std::optional<std::uint64_t> seed,
    Probability probability) {
    using Sp = SpaceType<Space>;
    using Accum = float;
    std::vector result(batch_size, std::vector<std::uint64_t>(count));
    Kokkos::View<Accum**, Sp> cumulative("sampling_cumulative", batch_size, dim + 1);
    Kokkos::View<Accum*, Sp> totals("sampling_totals", batch_size);
    const auto checked_probability = KOKKOS_LAMBDA(std::uint64_t batch, std::uint64_t i) {
        const Accum p = probability(batch, i);
        return p >= Accum{0} && p <= std::numeric_limits<Accum>::max()
                   ? p
                   : std::numeric_limits<Accum>::quiet_NaN();
    };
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
            const Accum r = uniform01<Accum>(generator) * limit;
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

// Accumulate and sample in double so low-precision rounding cannot produce an
// out-of-range sample. A positive finite total also permits unnormalized states.
template <ExecutionSpace Space, typename Probability>
std::vector<std::vector<std::uint64_t>> sample_probabilities_blocked(
    std::uint64_t batch_size,
    std::uint64_t dim,
    std::uint64_t count,
    std::optional<std::uint64_t> seed,
    Probability probability) {
    using Sp = SpaceType<Space>;
    using Policy = Kokkos::TeamPolicy<Sp>;
    // Target 128 teams to keep large states parallel even for small batches.
    constexpr std::uint64_t target_teams = 128;
    const auto blocks_per_state = 1 + (target_teams - 1) / batch_size;
    const auto desired_width = 1 + (dim - 1) / blocks_per_state;
    // Bound block width to amortize team and offset-table overhead and cap work per team.
    const auto amplitudes_per_block =
        std::min(dim, std::bit_ceil(std::clamp<std::uint64_t>(desired_width, 1024, 16384)));
    // Use wider bins to shrink the prefix table, up to 16 amplitudes to bound per-shot work.
    const auto amplitudes_per_bin = std::clamp<std::uint64_t>(std::bit_floor(dim / count), 1, 16);
    const auto bin_count = 1 + (dim - 1) / amplitudes_per_bin;
    const auto bins_per_block = 1 + (amplitudes_per_block - 1) / amplitudes_per_bin;
    const auto block_count = 1 + (bin_count - 1) / bins_per_block;

    const auto offsets_begin = bin_count + 1;
    const auto limit_index = offsets_begin + block_count;
    Kokkos::View<double**, Kokkos::LayoutRight, Sp> tables(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "sampling_tables"),
        batch_size,
        limit_index + 1);
    Kokkos::parallel_for(
        "sampling_cumulative",
        Policy(batch_size * block_count, Kokkos::AUTO),
        KOKKOS_LAMBDA(const typename Policy::member_type& team) {
            const auto batch = team.league_rank() / block_count;
            const auto block = team.league_rank() % block_count;
            const auto begin = block * bins_per_block;
            const auto end = Kokkos::min(begin + bins_per_block, bin_count);
            Kokkos::parallel_scan(
                Kokkos::TeamThreadRange(team, begin, end),
                [&](std::uint64_t bin, double& update, bool final) {
                    const auto first_basis = bin * amplitudes_per_bin;
                    const auto end_basis = Kokkos::min(first_basis + amplitudes_per_bin, dim);
                    // Both scan passes must add the same mass regardless of the incoming prefix.
                    double bin_mass = 0.;
                    for (auto i = first_basis; i < end_basis; ++i) {
                        const double p = probability(batch, i);
                        bin_mass += p < 0. ? std::numeric_limits<double>::quiet_NaN() : p;
                    }
                    update += bin_mass;
                    if (final) tables(batch, bin + 1) = update;
                });
        });
    const auto total_shots = batch_size * count;
    Kokkos::View<std::uint64_t*, Sp> samples(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "samples"), total_shots + batch_size);
    Kokkos::parallel_for(
        "sampling_block_offsets",
        Policy(batch_size, Kokkos::AUTO),
        KOKKOS_LAMBDA(const typename Policy::member_type& team) {
            const auto batch = team.league_rank();
            Kokkos::parallel_scan(
                Kokkos::TeamThreadRange(team, block_count),
                [&](std::uint64_t block, double& update, bool final) {
                    const auto offset = update;
                    const auto end = Kokkos::min((block + 1) * bins_per_block, bin_count);
                    update += tables(batch, end);
                    if (final) {
                        tables(batch, offsets_begin + block) = offset;
                        if (block + 1 == block_count) {
                            const bool valid =
                                update > 0. && update <= std::numeric_limits<double>::max();
                            samples(total_shots + batch) = valid;
                            tables(batch, limit_index) = valid ? Kokkos::nextafter(update, 0.) : 0.;
                        }
                    }
                });
        });
    constexpr std::uint64_t rng_stride = 0x9e3779b97f4a7c15ULL;
    const auto key = mix_sampling_bits(resolve_seed(seed) + rng_stride);
    Kokkos::parallel_for(
        "sampling_choose",
        Kokkos::RangePolicy<Sp>(0, total_shots),
        KOKKOS_LAMBDA(std::uint64_t idx) {
            const auto batch = idx / count;
            const auto random = mix_sampling_bits(key + rng_stride * (idx + 1));
            double r = static_cast<double>(random >> 11) * 0x1p-53 * tables(batch, limit_index);

            for (int attempt = 0; attempt < 2; ++attempt) {
                const auto offset_index =
                    sampling_interval(tables, batch, offsets_begin, limit_index, r);
                const double block_target = r - tables(batch, offset_index);
                const auto block_begin = (offset_index - offsets_begin) * bins_per_block;
                const auto block_end = Kokkos::min(block_begin + bins_per_block, bin_count);
                const auto bin =
                    sampling_interval(tables, batch, block_begin, block_end, block_target);
                const auto first_basis = bin * amplitudes_per_bin;
                const auto last_basis = Kokkos::min(first_basis + amplitudes_per_bin, dim) - 1;
                const double bin_base = bin == block_begin ? 0. : tables(batch, bin);
                const double local_target = block_target - bin_base;
                double local_prefix = 0.;
                auto basis = first_basis;
                for (; basis < last_basis; ++basis) {
                    local_prefix += probability(batch, basis);
                    // As in the bin search, equality advances past the prefix, including zeros.
                    if (local_prefix > local_target) break;
                }
                // Roundoff between bin prefixes and the local scan can leave a zero-weight tail.
                if (basis == last_basis) {
                    while (basis > first_basis && probability(batch, basis) == 0.) --basis;
                    if (basis == first_basis && r > 0. && probability(batch, basis) == 0.) {
                        // Scan passes can round differently and make an empty bin or block appear
                        // to carry mass. At zero, the first positive mass always advances the
                        // prefix, so this retry selects the first supported basis.
                        r = 0.;
                        continue;
                    }
                }
                samples(idx) = basis;
                break;
            }
        });
    const auto host_samples = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, samples);
    for (std::uint64_t b = 0; b < batch_size; ++b) {
        if (!host_samples(total_shots + b)) {
            throw std::invalid_argument(
                "Sampling requires finite nonnegative probabilities with a positive total.");
        }
    }
    std::vector<std::vector<std::uint64_t>> result;
    result.reserve(batch_size);
    for (std::uint64_t b = 0; b < batch_size; ++b) {
        const auto begin = host_samples.data() + b * count;
        result.emplace_back(begin, begin + count);
    }
    return result;
}

template <ExecutionSpace Space, typename Probability>
std::vector<std::vector<std::uint64_t>> sample_probabilities(
    std::uint64_t batch_size,
    std::uint64_t dim,
    std::uint64_t count,
    std::optional<std::uint64_t> seed,
    Probability probability) {
    if (!count || !batch_size) return std::vector<std::vector<std::uint64_t>>(batch_size);
    if (dim == 0) {
        throw std::invalid_argument(
            "Sampling requires finite nonnegative probabilities with a positive total.");
    }
    // The result buffer also stores one validation flag per batch.
    if (count >= std::vector<std::uint64_t>().max_size() / batch_size) {
        throw std::length_error("Too many samples requested.");
    }

    if constexpr (std::is_same_v<DeviceReductionFloat<Space>, float>) {
        return sample_probabilities_range<Space>(batch_size, dim, count, seed, probability);
    } else {
        return sample_probabilities_blocked<Space>(batch_size, dim, count, seed, probability);
    }
}
}  // namespace scaluq::internal
