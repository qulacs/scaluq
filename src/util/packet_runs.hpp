#pragma once

#include <algorithm>
#include <bit>
#include <scaluq/util/utility.hpp>

namespace scaluq::internal {

struct PacketRun {
    std::uint64_t offset, count, stride;
};

// Enumerate compressed packet indices in physical order. The lowest contiguous
// field of free bits is a strided run, possibly clipped at either worker boundary.
class PacketRuns {
    std::uint64_t _index, _end, _offset, _stride, _upper, _length;

public:
    PacketRuns(std::uint64_t begin,
               std::uint64_t end,
               std::uint64_t physical_skip,
               std::uint64_t lanes)
        : _index(begin), _end(end) {
        const auto free = ~(physical_skip | (lanes - 1));
        _stride = free & -free;
        const auto carry = free + _stride;
        const auto hole = carry & -carry;
        _upper = free & carry;
        _length = hole ? hole >> std::countr_zero(_stride) : 0;
        _offset = begin < end ? insert_zero_at_mask_positions(begin, ~free) : 0;
    }

    PacketRuns begin() const { return *this; }
    std::uint64_t end() const { return _end; }
    bool operator!=(std::uint64_t end) const { return _index < end; }
    PacketRun operator*() const {
        const auto left = _end - _index;
        return {
            _offset, _length ? std::min(left, _length - (_index & (_length - 1))) : left, _stride};
    }
    PacketRuns& operator++() {
        _index += operator*().count;
        // Carry across skipped bits and clear the completed field.
        _offset = (_offset - _upper) & _upper;
        return *this;
    }
};

// Split a measurement into whole-packet addressing and in-packet lane selection.
template <std::uint64_t Lanes>
struct PacketSelection {
    std::uint64_t mask, bits;
    std::uint64_t outer() const { return mask & ~(Lanes - 1); }
    std::uint64_t base() const { return bits & outer(); }
    std::uint64_t low() const { return mask & (Lanes - 1); }
    std::uint64_t lane_bits() const { return bits & low(); }
    std::uint64_t count(std::uint64_t dim) const {
        return dim >> (std::popcount(outer()) + std::countr_zero(Lanes));
    }
};

KOKKOS_INLINE_FUNCTION std::uint64_t selected_basis(std::uint64_t index,
                                                    std::uint64_t mask,
                                                    std::uint64_t bits) {
    return insert_zero_at_mask_positions(index, mask) | bits;
}

template <bool Unroll>
struct PacketGrouping {
    bool grouped;
    std::uint64_t count;
    explicit constexpr PacketGrouping(std::uint64_t total)
        : grouped(Unroll && total % 4 == 0), count(grouped ? total / 4 : total) {}
};

template <std::uint64_t Lanes, bool Unroll, class Op>
[[gnu::always_inline]] inline void for_each_packet_index(std::uint64_t begin,
                                                         std::uint64_t end,
                                                         std::uint64_t physical_skip,
                                                         PacketGrouping<Unroll> grouping,
                                                         const Op& op) {
    // The two lowest free bits select four independent packets, even when a
    // target or a control separates them. Enumerate only the remaining bits.
    if constexpr (Unroll) {
        if (grouping.grouped) {
            auto free = ~(physical_skip | (Lanes - 1));
            const auto a = free & -free;
            free ^= a;
            const auto b = free & -free;
            for (const auto [offset, count, stride] :
                 PacketRuns(begin, end, physical_skip | a | b, Lanes)) {
                for (std::uint64_t i = 0; i < count; ++i) {
                    const auto p = offset + i * stride;
                    op(p, 0);
                    op(p + a, 1);
                    op(p + b, 2);
                    op(p + a + b, 3);
                }
            }
            return;
        }
    }
    for (const auto [offset, count, stride] : PacketRuns(begin, end, physical_skip, Lanes)) {
        for (std::uint64_t i = 0; i < count; ++i) op(offset + i * stride, 0);
    }
}

template <std::uint64_t Lanes, bool Unroll, class T, class Op>
[[gnu::always_inline]] inline void for_each_packet(std::uint64_t begin,
                                                   std::uint64_t end,
                                                   T* first,
                                                   std::uint64_t physical_skip,
                                                   PacketGrouping<Unroll> grouping,
                                                   const Op& op) {
    for_each_packet_index<Lanes>(
        begin, end, physical_skip, grouping, [&](auto i, auto) { op(first + i); });
}

template <class State>
std::uint64_t row_stride(const State& state) {
    if constexpr (requires { state.batch_size(); }) return state._raw.stride(0);
    return state.dim();
}

}  // namespace scaluq::internal
