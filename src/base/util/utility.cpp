#include <ranges>
#include <scaluq/util/utility.hpp>

namespace scaluq::internal {
ComplexMatrix get_expanded_matrix(const ComplexMatrix& from_matrix,
                                  const std::vector<std::uint64_t>& from_targets,
                                  std::uint64_t from_control_mask,
                                  std::uint64_t from_control_value_mask,
                                  std::vector<std::uint64_t>& to_operands) {
    if (from_control_mask == 0 && from_targets == to_operands) return from_matrix;

    std::vector<std::uint64_t> targets_map(from_targets.size());
    std::ranges::transform(from_targets, targets_map.begin(), [&](std::uint64_t x) {
        return std::ranges::lower_bound(to_operands, x) - to_operands.begin();
    });
    std::vector<std::uint64_t> idx_map(1ULL << from_targets.size());
    for (std::uint64_t i : std::views::iota(0ULL, 1ULL << from_targets.size())) {
        for (std::uint64_t j : std::views::iota(0ULL, from_targets.size())) {
            idx_map[i] |= (i >> j & 1) << targets_map[j];
        }
    }
    std::uint64_t to_control_mask = 0;
    std::uint64_t to_control_value_mask = 0;
    for (std::uint64_t sub_mask = from_control_mask; sub_mask; sub_mask &= (sub_mask - 1)) {
        std::uint32_t ctrz = std::countr_zero(sub_mask);
        std::uint32_t sll = std::ranges::lower_bound(to_operands, ctrz) - to_operands.begin();
        to_control_mask |= 1ULL << sll;
        to_control_value_mask |= (from_control_value_mask >> ctrz & 1ULL) << sll;
    }

    const auto dimension = 1ULL << to_operands.size();
    const auto to_target_mask = idx_map.back();
    const auto skip_mask = to_target_mask | to_control_mask;
    const auto blocks = dimension >> std::popcount(skip_mask);
    ComplexMatrix to_matrix = ComplexMatrix::Zero(dimension, dimension);
    // Each block has fixed controls and spectator bits. Enumerate those bits once.
    for (std::uint64_t block = 0; block < blocks; ++block) {
        const auto basis = insert_zero_at_mask_positions(block, skip_mask) | to_control_value_mask;
        for (std::size_t i = 0; i < idx_map.size(); ++i) {
            for (std::size_t j = 0; j < idx_map.size(); ++j) {
                to_matrix(basis | idx_map[i], basis | idx_map[j]) = from_matrix(i, j);
            }
        }
    }
    if (to_control_mask != 0) {
        for (std::uint64_t i = 0; i < dimension; ++i) {
            if ((i & to_control_mask) != to_control_value_mask) to_matrix(i, i) = 1;
        }
    }
    return to_matrix;
}
}  // namespace scaluq::internal
