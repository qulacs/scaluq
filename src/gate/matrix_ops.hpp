#pragma once

#include "../util/complex_packet.hpp"

namespace scaluq::internal {
constexpr CoefKind common_coef_kind(CoefKind first, auto... rest) {
    using enum CoefKind;
    const std::array kinds{first, rest...};
    bool zero = true, one = true, real = true, imag = true;
    for (auto k : kinds) {
        zero &= k == Zero;
        one &= k == One;
        real &= k == Real || k == Zero || k == One;
        imag &= k == Imag || k == Zero;
    }
    return zero ? Zero : one ? One : real ? Real : imag ? Imag : General;
}

template <class Packet>
struct MatrixDot;

template <Precision P>
struct MatrixDot<ScalarPacket<P>> {
    using Value = Complex<P>;
    using Packet = ScalarPacket<P>;

    template <CoefKind Kind>
    KOKKOS_FORCEINLINE_FUNCTION static Value product(const Coefficient<Kind, Float<P>>& c,
                                                     const Value& v) {
        using enum CoefKind;
        if constexpr (Kind == Zero)
            return {};
        else if constexpr (Kind == One)
            return v;
        else if constexpr (Kind == Real)
            return Value(c.real * v.real(), c.real * v.imag());
        else if constexpr (Kind == Imag)
            return Value(-c.imag * v.imag(), c.imag * v.real());
        else {
            // Separate expressions let GCC keep the F16 products in registers.
            const auto re = c.real * v.real() - c.imag * v.imag();
            const auto im = c.real * v.imag() + c.imag * v.real();
            return Value(re, im);
        }
    }

    // Preserve the pairwise rounding order and omit zero terms, including whole subtrees.
    template <std::size_t Begin, std::size_t Count, CoefKind... Kinds>
    KOKKOS_FORCEINLINE_FUNCTION static Value sum(const auto& term) {
        if constexpr (Count == 1) {
            return term(std::integral_constant<std::size_t, Begin>{});
        } else {
            constexpr auto nonzero = [](std::size_t start) {
                constexpr std::array kinds{Kinds...};
                for (auto i = start; i < start + Count / 2; ++i)
                    if (kinds[i] != CoefKind::Zero) return true;
                return false;
            };
            constexpr auto mid = Begin + Count / 2;
            if constexpr (!nonzero(Begin)) return sum<mid, Count / 2, Kinds...>(term);
            if constexpr (!nonzero(mid)) return sum<Begin, Count / 2, Kinds...>(term);
            const auto lhs = sum<Begin, Count / 2, Kinds...>(term);
            const auto rhs = sum<mid, Count / 2, Kinds...>(term);
            return lhs + rhs;
        }
    }

    template <std::size_t First, std::uint64_t LaneMask, CoefKind... Kinds, std::size_t N>
    KOKKOS_FORCEINLINE_FUNCTION static Packet dot_row(const Kokkos::Array<Packet, N>& values,
                                                      const auto& matrix) {
        static_assert(LaneMask == 0);
        return Packet(sum<0, N, Kinds...>([&](auto index) {
            constexpr auto I = decltype(index)::value;
            return product(matrix.template get<First + I>(), values[I].value());
        }));
    }
};

#ifdef SCALUQ_HAS_HOST_SIMD
template <Precision P>
struct MatrixDot<SimdPacket<P>> {
    using Packet = SimdPacket<P>;
    template <std::size_t First, std::size_t I, std::size_t N>
    static HWY_INLINE Packet reduce(const Kokkos::Array<Packet, N>& v,
                                    const auto& matrix,
                                    const auto& acc) {
        const auto next = acc.add(matrix.template get<First + I>(), v[I].native());
        if constexpr (I + 1 == N)
            return next.finish();
        else
            return reduce<First, I + 1>(v, matrix, next);
    }
    template <std::size_t First, std::uint64_t LaneMask, CoefKind... Kinds, std::size_t N>
    static HWY_INLINE Packet dot_row(const Kokkos::Array<Packet, N>& v, const auto& matrix) {
        return reduce<First, 0>(v, matrix, typename Packet::template Dot<false, false>{});
    }
};
#endif
template <std::size_t N, CoefKind... Kinds>
struct MatrixRows {
    static constexpr std::size_t dimension = N;
    static_assert(sizeof...(Kinds) == 0 || sizeof...(Kinds) == N * N);
    static constexpr auto kinds = [] {
        std::array<CoefKind, N * N> result{Kinds...};
        if constexpr (sizeof...(Kinds) == 0) result.fill(CoefKind::General);
        return result;
    }();

    template <std::size_t Step, std::size_t I>
    static constexpr auto kind = []<std::size_t... L>(std::index_sequence<L...>) {
        return common_coef_kind(kinds[((I / N * Step) ^ L) * N + ((I % N) ^ L)]...);
    }(std::make_index_sequence<Step>{});

    // Each lane XORs its target bits into both row and column.
    template <typename Packet,
              std::uint64_t LaneMask,
              std::size_t I,
              CoefKind Kind = kind<(1ULL << std::popcount(LaneMask)), I>>
    struct Entry {
        Coefficient<Kind, typename Packet::Component> coef;

        template <std::size_t... L>
        explicit Entry(const auto& m, std::index_sequence<L...>)
            : coef(Packet::template coefficient<Kind, LaneMask>(
                  m[(I / N * sizeof...(L)) ^ L][(I % N) ^ L]...)) {}
    };

    // Empty indexed bases keep zero and unit coefficients out of the device capture.
    template <typename Packet, std::uint64_t LaneMask, std::size_t I, CoefKind Kind>
        requires(Kind == CoefKind::Zero || Kind == CoefKind::One)
    struct Entry<Packet, LaneMask, I, Kind> {
        explicit Entry(const auto&, auto) {}
    };

    template <typename Packet, std::uint64_t LaneMask, std::size_t... I>
    struct Prepared : Entry<Packet, LaneMask, I>... {
        static constexpr std::size_t step = 1ULL << std::popcount(LaneMask);
        explicit Prepared(const auto& m)
            : Entry<Packet, LaneMask, I>(m, std::make_index_sequence<step>{})... {}

        template <std::size_t J>
        KOKKOS_FORCEINLINE_FUNCTION decltype(auto) get() const {
            constexpr auto k = kind<step, J>;
            if constexpr (k == CoefKind::Zero || k == CoefKind::One)
                return Coefficient<k, typename Packet::Component>{};
            else
                return (Entry<Packet, LaneMask, J>::coef);
        }

        template <std::size_t Row, std::size_t... Col>
        KOKKOS_FORCEINLINE_FUNCTION Packet dot(const Kokkos::Array<Packet, N>& values,
                                               std::index_sequence<Col...>) const {
            constexpr auto first = Row / step * N;
            return MatrixDot<Packet>::template dot_row<first, LaneMask, kind<step, first + Col>...>(
                values, *this);
        }
    };

    template <typename Packet, std::uint64_t LaneMask = 0>
    static auto prepare(const auto& m) {
        constexpr auto count = N * N >> std::popcount(LaneMask);
        return [&]<std::size_t... I>(std::index_sequence<I...>) {
            return Prepared<Packet, LaneMask, I...>(m);
        }(std::make_index_sequence<count>{});
    }
};

}  // namespace scaluq::internal
