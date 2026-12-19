#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory_resource>
#include <utility>

#include "update_ops.hpp"

namespace scaluq::internal {

namespace {
#ifdef SCALUQ_HAS_HOST_SIMD
template <std::size_t... Xor, typename Fn>
HWY_INLINE void for_each_xor(std::index_sequence<Xor...>, const Fn& fn) {
    (fn.template operator()<Xor>(), ...);
}

template <typename Simd, std::size_t Xor, std::uint64_t LaneMask>
HWY_INLINE auto dense_coef(const auto& matrix, std::uint64_t r, std::uint64_t c) {
    if constexpr (LaneMask == 0) {
        return Simd::template coefficient<CoefKind::General, 0>(matrix(r, c));
    } else {
        return [&]<std::size_t... I>(std::index_sequence<I...>) {
            return Simd::template coefficient<CoefKind::General, LaneMask>(
                matrix(r + I, c + (I ^ Xor))...);
        }(std::make_index_sequence<1ULL << std::popcount(LaneMask)>{});
    }
}

// Each coefficient feeds both state blocks. Two rows by two blocks keep eight
// independent real/imaginary accumulators live on AVX2, with room for shuffles.
template <std::uint64_t LaneMask, typename Simd, std::size_t Rows, std::size_t Blocks>
HWY_INLINE void dense_dot(typename Simd::DotAcc (&sums)[Rows][Blocks],
                          const Simd* input,
                          const auto& matrix,
                          std::uint64_t r,
                          std::uint64_t outer_dim) {
    constexpr std::size_t K = 1ULL << std::popcount(LaneMask);
    for (std::uint64_t c = 0; c < outer_dim; ++c) {
        for_each_xor(std::make_index_sequence<K>{}, [&]<std::size_t Xor>() {
            for (std::size_t row = 0; row < Rows; ++row) {
                const auto coef = dense_coef<Simd, Xor, LaneMask>(matrix, (r + row) * K, c * K);
                for (std::size_t b = 0; b < Blocks; ++b) {
                    constexpr auto mask = lane_xor_mask(Xor, LaneMask);
                    const auto value =
                        input[c * Blocks + b].template permute_complex_lanes_xor<mask>();
                    sums[row][b].fma(coef, value);
                }
            }
        });
    }
}

template <std::size_t RowBlock, std::uint64_t LaneMask, UpdatableStateVector State>
void multi_dense_matrix_gate_simd(std::uint64_t outer_targets,
                                  std::uint64_t control_mask,
                                  std::uint64_t control_value_mask,
                                  const Matrix<State::prec, State::space>& matrix,
                                  State& state) {
    using Policy = Kokkos::RangePolicy<SpaceType<State::space>>;
    using Simd = SimdComplex<State::prec>;
    constexpr auto lanes = Simd::complex_lanes;
    const auto outer_dim = 1ULL << std::popcount(outer_targets);
    const auto skip_mask = outer_targets | control_mask;
    const auto blocks = (state.flat_dim() >> std::popcount(skip_mask)) / lanes;
    if (blocks == 0) return;

    const auto outer_mask = ~outer_targets & (state.dim() - 1);
    const auto pairs = (blocks + 1) / 2;
    const auto rows = outer_dim / RowBlock;

    auto apply = [&]<std::size_t B>(std::uint64_t first) {
        // Gather once in compute precision. The first 256 columns fit on the stack.
        constexpr auto column_bytes = B * sizeof(Simd);
        alignas(64) std::byte local[256 * column_bytes];
        std::pmr::monotonic_buffer_resource buffer(
            local, sizeof(local), std::pmr::new_delete_resource());
        auto* input = static_cast<Simd*>(buffer.allocate(outer_dim * column_bytes, 64));

        std::uint64_t basis[B];
        for (std::size_t b = 0; b < B; ++b) {
            basis[b] =
                insert_zero_at_mask_positions((first + b) * lanes, skip_mask) | control_value_mask;
        }
        for (std::uint64_t c = 0; c < outer_dim; ++c) {
            const auto offset = insert_zero_at_mask_positions(c, outer_mask);
            for (std::size_t b = 0; b < B; ++b) {
                input[c * B + b] = Simd::load_aligned(&state.at_unsafe(basis[b] | offset));
            }
        }

        // Inlining into the block loop makes GCC 13 spill the single-block accumulators.
        auto update = [&](std::uint64_t row_block) HWY_NOINLINE {
            const auto r = row_block * RowBlock;
            typename Simd::DotAcc sums[RowBlock][B];
            dense_dot<LaneMask>(sums, input, matrix, r, outer_dim);

            for (std::size_t row = 0; row < RowBlock; ++row) {
                const auto offset = insert_zero_at_mask_positions(r + row, outer_mask);
                for (std::size_t b = 0; b < B; ++b) {
                    sums[row][b].finish().store_aligned(&state.at_unsafe(basis[b] | offset));
                }
            }
        };

        if (pairs == 1) {
            Kokkos::parallel_for("multi_dense_matrix_gate_simd_rows", Policy(0, rows), update);
        } else {
            for (std::uint64_t i = 0; i < rows; ++i) update(i);
        }
    };

    auto run = [&](std::uint64_t pair) {
        const auto first = 2 * pair;
        if (first + 1 < blocks)
            apply.template operator()<2>(first);
        else
            apply.template operator()<1>(first);
    };
    if (pairs == 1) return run(0);
    Kokkos::parallel_for("multi_dense_matrix_gate_simd", Policy(0, pairs), run);
}
#endif

template <UpdatableStateVector State>
void multi_dense_matrix_gate_scalar(std::uint64_t target_mask,
                                    std::uint64_t control_mask,
                                    std::uint64_t control_value_mask,
                                    const Matrix<State::prec, State::space>& matrix,
                                    State& state) {
    using ExecSpace = SpaceType<State::space>;
    using ComplexType = Complex<State::prec>;
    const std::uint64_t matrix_dim = 1ULL << std::popcount(target_mask);
    using Policy = Kokkos::TeamPolicy<ExecSpace>;
    using Scratch = Kokkos::View<ComplexType*,
                                 typename ExecSpace::scratch_memory_space,
                                 Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    const std::uint64_t skip_mask = target_mask | control_mask;
    const std::uint64_t blocks = state.flat_dim() >> std::popcount(skip_mask);
    const std::uint64_t outer_mask = ~target_mask & (state.dim() - 1);
    if (blocks == 0) return;
    const auto scratch_bytes = Scratch::shmem_size(matrix_dim);
    const int scratch_level =
        scratch_bytes <= static_cast<std::size_t>(Policy::scratch_size_max(0)) ? 0 : 1;
    auto policy = Policy(blocks, Kokkos::AUTO)
                      .set_scratch_size(scratch_level, Kokkos::PerTeam(scratch_bytes));
    const auto kernel = KOKKOS_LAMBDA(const typename Policy::member_type& team) {
        const std::uint64_t basis =
            insert_zero_at_mask_positions(team.league_rank(), skip_mask) | control_value_mask;
        const Scratch input(team.team_scratch(scratch_level), matrix_dim);
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, matrix_dim), [&](std::uint64_t c) {
            input(c) = state.at_unsafe(basis | insert_zero_at_mask_positions(c, outer_mask));
        });
        team.team_barrier();
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, matrix_dim), [&](std::uint64_t r) {
            // Independent accumulators shorten the dependency chain and
            // let the compiler vectorize the contiguous complex products.
            Float<State::prec> real[4]{}, imag[4]{};
            std::uint64_t c = 0;
            for (; c + 3 < matrix_dim; c += 4) {
                for (int k = 0; k < 4; ++k) {
                    const auto& a = matrix(r, c + k);
                    const auto& b = input(c + k);
                    real[k] += a.real() * b.real() - a.imag() * b.imag();
                    imag[k] += a.real() * b.imag() + a.imag() * b.real();
                }
            }
            ComplexType sum((real[0] + real[1]) + (real[2] + real[3]),
                            (imag[0] + imag[1]) + (imag[2] + imag[3]));
            for (; c < matrix_dim; ++c) sum += matrix(r, c) * input(c);
            state.at_unsafe(basis | insert_zero_at_mask_positions(r, outer_mask)) = sum;
        });
        // Protect scratch reuse when a team proceeds to its next block.
        team.team_barrier();
    };
    // Respect backend occupancy recommendations while distributing workers
    // across independent blocks and capping the team at the number of rows.
    const auto workers = std::max<std::uint64_t>(1, ExecSpace().concurrency() / blocks);
    const auto recommended = policy.team_size_recommended(kernel, Kokkos::ParallelForTag{});
    const auto capacity = policy.team_size_max(kernel, Kokkos::ParallelForTag{});
    const int team_size = std::min({matrix_dim,
                                    static_cast<std::uint64_t>(capacity),
                                    std::max<std::uint64_t>(workers, recommended)});
    policy =
        Policy(blocks, team_size).set_scratch_size(scratch_level, Kokkos::PerTeam(scratch_bytes));
    Kokkos::parallel_for("multi_dense_matrix_gate_scalar", policy, kernel);
}

}  // namespace

template <UpdatableStateVector State>
void multi_dense_matrix_gate(std::uint64_t target_mask,
                             std::uint64_t control_mask,
                             std::uint64_t control_value_mask,
                             const Matrix<State::prec, State::space>& matrix,
                             State& state) {
#ifdef SCALUQ_HAS_HOST_SIMD
    if constexpr (supports_gate_simd<State>) {
        constexpr auto lanes = SimdComplex<State::prec>::complex_lanes;
        if (can_use_gate_simd(control_mask, state)) {
            const auto outer_targets = target_mask & ~(lanes - 1);
            auto apply = [&]<std::uint64_t LaneMask>() {
                if constexpr (std::popcount(LaneMask) < 2) {
                    if (outer_targets != 0)
                        return multi_dense_matrix_gate_simd<2, LaneMask>(
                            outer_targets, control_mask, control_value_mask, matrix, state);
                }
                multi_dense_matrix_gate_simd<1, LaneMask>(
                    outer_targets, control_mask, control_value_mask, matrix, state);
            };
            dispatch_inlane_targets<std::countr_zero(lanes), lanes>(target_mask, apply);
            return;
        }
    }
#endif
    multi_dense_matrix_gate_scalar(target_mask, control_mask, control_value_mask, matrix, state);
}

template <UpdatableStateVector State>
void sparse_matrix_gate(std::uint64_t target_mask,
                        std::uint64_t control_mask,
                        std::uint64_t control_value_mask,
                        const SparseMatrix<State::prec, State::space>& mat,
                        State& state) {
    using ExecSpace = SpaceType<State::space>;
    using ComplexType = Complex<State::prec>;
    State update;
    if constexpr (std::same_as<State, StateVector<State::prec, State::space>>) {
        update = State::uninitialized_state(state.n_qubits());
    } else {
        update = State::uninitialized_state(state.batch_size(), state.n_qubits());
    }

    Kokkos::parallel_for(
        "sparse_matrix_gate (initialize)",
        Kokkos::RangePolicy<ExecSpace>(0, state.flat_dim()),
        KOKKOS_LAMBDA(std::uint64_t i) {
            if ((i & control_mask) == control_value_mask) {
                update.at_unsafe(i) = 0;
            } else {
                update.at_unsafe(i) = state.at_unsafe(i);
            }
        });

    const std::uint64_t outer_mask = ~target_mask & ((1ULL << state.n_qubits()) - 1);
    Kokkos::parallel_for(
        "sparse_matrix_gate (update)",
        Kokkos::TeamPolicy<ExecSpace>(ExecSpace(),
                                      state.flat_dim() >> std::popcount(target_mask | control_mask),
                                      Kokkos::AUTO),
        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
            std::uint64_t basis = team.league_rank();
            basis = insert_zero_at_mask_positions(basis, target_mask | control_mask) |
                    control_value_mask;
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, mat._rows), [&](std::uint64_t r) {
                const std::uint64_t dst_index =
                    insert_zero_at_mask_positions(r, outer_mask) | basis;
                ComplexType sum = Float<State::prec>{0};
                Kokkos::parallel_reduce(
                    Kokkos::ThreadVectorRange(team, mat._row_ptr[r], mat._row_ptr[r + 1]),
                    [&](std::uint64_t idx, ComplexType& inner_sum) {
                        const std::uint64_t c = mat._col_idx[idx];
                        const std::uint64_t src_index =
                            insert_zero_at_mask_positions(c, outer_mask) | basis;
                        inner_sum += mat._vals[idx] * state.at_unsafe(src_index);
                    },
                    sum);
                update.at_unsafe(dst_index) = sum;
            });
            team.team_barrier();
        });

    std::swap(state._raw, update._raw);
}

#define INSTANTIATE_FLAT_STATE_OVERLOADS(Func, ...)                                       \
    template void Func<StateVector<Prec, Space>>(__VA_ARGS__, StateVector<Prec, Space>&); \
    template void Func<StateVectorBatched<Prec, Space>>(__VA_ARGS__,                      \
                                                        StateVectorBatched<Prec, Space>&)
// clang-format off
INSTANTIATE_FLAT_STATE_OVERLOADS(multi_dense_matrix_gate,       std::uint64_t, std::uint64_t, std::uint64_t, const Matrix<Prec, Space>&);
INSTANTIATE_FLAT_STATE_OVERLOADS(sparse_matrix_gate,            std::uint64_t, std::uint64_t, std::uint64_t, const SparseMatrix<Prec, Space>&);

#undef INSTANTIATE_FLAT_STATE_OVERLOADS
// clang-format on

}  // namespace scaluq::internal
