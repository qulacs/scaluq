#include "../../src/util/packet_runs.hpp"

#include <gtest/gtest.h>

namespace scaluq::internal {
namespace {

template <std::uint64_t Lanes, bool Unroll>
void check_packet_groups(std::uint64_t skip,
                         const std::vector<std::uint64_t>& expected,
                         std::uint64_t workers) {
    const auto width = Unroll && expected.size() % 4 == 0 ? 4 : 1;
    const PacketGrouping<Unroll> grouping(expected.size());
    const auto count = grouping.count;
    ASSERT_EQ(count * width, expected.size());
    std::vector<char> storage(expected.empty() ? 1 : expected.back() + 1);
    for (std::uint64_t w = 0; w < workers; ++w) {
        const auto begin = count * w / workers;
        const auto end = count * (w + 1) / workers;
        auto i = begin * width;
        for_each_packet<Lanes, Unroll>(begin, end, storage.data(), skip, grouping, [&](char* p) {
            ASSERT_LT(i, end * width);
            EXPECT_EQ(p, storage.data() + expected[i++]);
        });
        ASSERT_EQ(i, end * width);
    }
}

template <std::uint64_t lanes>
void check_padded_rows() {
    for (std::uint64_t dim = lanes; dim <= 256; dim *= 2) {
        for (std::uint64_t mask = 0; mask < dim; mask += lanes) {
            for (std::uint64_t alignment : {1, 4, 8, 16}) {
                const auto stride = std::max(dim, alignment);
                const auto skip = mask | (stride - dim);
                for (std::uint64_t rows : {0, 1, 2, 3, 4, 5}) {
                    // Enumerate physical row/column pairs independently of bit deposition.
                    std::vector<std::uint64_t> expected;
                    for (std::uint64_t b = 0; b < rows; ++b)
                        for (std::uint64_t i = 0; i < dim; i += lanes)
                            if (!(i & mask)) expected.push_back(b * stride + i);
                    for (std::uint64_t workers : {1, 2, 3, 7}) {
                        check_packet_groups<lanes, true>(skip, expected, workers);
                        check_packet_groups<lanes, false>(skip, expected, workers);
                        for (std::uint64_t w = 0; w < workers; ++w) {
                            auto g = expected.size() * w / workers;
                            const auto end = expected.size() * (w + 1) / workers;
                            for (const auto run : PacketRuns(g, end, skip, lanes)) {
                                ASSERT_GT(run.count, 0);
                                ASSERT_LE(g + run.count, end);
                                for (std::uint64_t k = 0; k < run.count; ++k)
                                    ASSERT_EQ(run.offset + k * run.stride, expected[g++]);
                                if (g < end) {
                                    EXPECT_NE(expected[g] - expected[g - 1], run.stride);
                                }
                            }
                            ASSERT_EQ(g, end);
                        }
                    }
                }
            }
        }
    }
}

TEST(PacketRuns, ExhaustivePaddedRowsAndWorkerSplits) {
    check_padded_rows<1>();
    check_padded_rows<2>();
    check_padded_rows<4>();
    check_padded_rows<8>();
    check_padded_rows<16>();
}

TEST(PacketRuns, FullWidthAndLongRuns) {
    const auto only = *PacketRuns(0, 1, ~0ULL, 1);
    EXPECT_EQ(only.offset, 0);
    EXPECT_EQ(only.count, 1);
    EXPECT_EQ(only.stride, 0);
    const auto top = *PacketRuns(0, 2, ~(1ULL << 63), 1);
    EXPECT_EQ(top.count, 2);
    EXPECT_EQ(top.stride, 1ULL << 63);
    for (std::uint64_t length : {2, 4, 512}) {
        std::vector<std::uint64_t> counts;
        for (auto run : PacketRuns(1, 2 * length + 1, length, 1)) counts.push_back(run.count);
        EXPECT_EQ(counts, (std::vector<std::uint64_t>{length - 1, length, 1}));
    }
}
}  // namespace
}  // namespace scaluq::internal
