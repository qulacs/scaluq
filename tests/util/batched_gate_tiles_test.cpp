#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <scaluq/util/batched_gate_tiles.hpp>
#include <vector>

TEST(BatchedGateTilesTest, CoversEachBatchExactlyOnce) {
    constexpr std::uint64_t batch_size = 2;
    for (const std::uint64_t basis_count : {1, 1024, 2048}) {
        SCOPED_TRACE(basis_count);
        const scaluq::internal::BatchedGateTiles tiles(batch_size, basis_count);
        std::array<std::vector<unsigned>, batch_size> visits;
        for (auto& row : visits) row.resize(basis_count);

        for (std::uint64_t rank = 0; rank < batch_size * tiles.count; ++rank) {
            SCOPED_TRACE(rank);
            const auto [batch_id, begin, end] = tiles.tile_for_rank(rank);
            ASSERT_LT(batch_id, batch_size);
            ASSERT_LT(begin, end);
            ASSERT_LE(end, basis_count);
            for (std::uint64_t index = begin; index < end; ++index) {
                ++visits[batch_id][index];
            }
        }

        for (std::uint64_t batch_id = 0; batch_id < batch_size; ++batch_id) {
            for (std::uint64_t index = 0; index < basis_count; ++index) {
                EXPECT_EQ(visits[batch_id][index], 1U)
                    << "batch " << batch_id << ", basis " << index;
            }
        }
    }
}
