#pragma once

#include "../util/complex_packet.hpp"

namespace scaluq::internal {
struct ZeroTerm {};
KOKKOS_FORCEINLINE_FUNCTION constexpr ZeroTerm operator+(ZeroTerm, ZeroTerm) { return {}; }
template <Precision P>
KOKKOS_FORCEINLINE_FUNCTION Complex<P> operator+(ZeroTerm, const Complex<P>& x) {
    return x;
}
template <Precision P>
KOKKOS_FORCEINLINE_FUNCTION Complex<P> operator+(const Complex<P>& x, ZeroTerm) {
    return x;
}

template <Precision P, CoefKind Kind>
KOKKOS_FORCEINLINE_FUNCTION auto scalar_product(const Coefficient<Kind, Float<P>>& c,
                                                const Complex<P>& v) {
    using enum CoefKind;
    if constexpr (Kind == Zero)
        return ZeroTerm{};
    else if constexpr (Kind == One)
        return v;
    else if constexpr (Kind == Real)
        return Complex<P>(c.real * v.real(), c.real * v.imag());
    else if constexpr (Kind == Imag)
        return Complex<P>(-c.imag * v.imag(), c.imag * v.real());
    else {
        // Separate expressions let GCC keep the F16 products in registers.
        const auto re = c.real * v.real() - c.imag * v.imag();
        const auto im = c.real * v.imag() + c.imag * v.real();
        return Complex<P>(re, im);
    }
}

// Preserve the pairwise rounding order; ZeroTerm omits zero terms and whole zero subtrees.
template <std::size_t Begin, std::size_t Count>
KOKKOS_FORCEINLINE_FUNCTION auto pairwise_sum(const auto& term) {
    if constexpr (Count == 1)
        return term(std::integral_constant<std::size_t, Begin>{});
    else
        return pairwise_sum<Begin, Count / 2>(term) +
               pairwise_sum<Begin + Count / 2, Count / 2>(term);
}

template <std::size_t First, Precision P, std::size_t N>
KOKKOS_FORCEINLINE_FUNCTION ScalarPacket<P> dot_row(const Kokkos::Array<ScalarPacket<P>, N>& values,
                                                    const auto& matrix) {
    const auto sum = pairwise_sum<0, N>([&](auto index) {
        constexpr auto I = decltype(index)::value;
        return scalar_product<P>(matrix.template get<First + I>(), values[I].value());
    });
    if constexpr (std::is_same_v<std::remove_cv_t<decltype(sum)>, ZeroTerm>)
        return ScalarPacket<P>({});
    else
        return ScalarPacket<P>(sum);
}

#ifdef SCALUQ_HAS_HOST_SIMD
template <std::size_t First, Precision P, std::size_t N>
HWY_INLINE SimdPacket<P> dot_row(const Kokkos::Array<SimdPacket<P>, N>& v, const auto& matrix) {
    auto step = [&]<std::size_t I>(auto& self, const auto& acc) {
        const auto next = acc.add(matrix.template get<First + I>(), v[I].native());
        if constexpr (I + 1 == N)
            return next.finish();
        else
            return self.template operator()<I + 1>(self, next);
    };
    return step.template operator()<0>(step, typename SimdPacket<P>::template Dot<false, false>{});
}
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
        return (kinds[((I / N * Step) ^ L) * N + ((I % N) ^ L)] | ...);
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

        KOKKOS_FORCEINLINE_FUNCTION const auto& get() const { return coef; }
    };

    // Empty indexed bases keep zero and unit coefficients out of the device capture.
    template <typename Packet, std::uint64_t LaneMask, std::size_t I, CoefKind Kind>
        requires(Kind == CoefKind::Zero || Kind == CoefKind::One)
    struct Entry<Packet, LaneMask, I, Kind> {
        explicit Entry(const auto&, auto) {}

        KOKKOS_FORCEINLINE_FUNCTION static constexpr Coefficient<Kind, typename Packet::Component>
        get() {
            return {};
        }
    };

    template <typename Packet, std::uint64_t LaneMask, std::size_t... I>
    struct Prepared : Entry<Packet, LaneMask, I>... {
        static constexpr std::size_t step = 1ULL << std::popcount(LaneMask);
        explicit Prepared(const auto& m)
            : Entry<Packet, LaneMask, I>(m, std::make_index_sequence<step>{})... {}

        template <std::size_t J>
        KOKKOS_FORCEINLINE_FUNCTION decltype(auto) get() const {
            return Entry<Packet, LaneMask, J>::get();
        }

        template <std::size_t PacketRow>
        KOKKOS_FORCEINLINE_FUNCTION Packet dot(const Kokkos::Array<Packet, N>& values) const {
            return dot_row<PacketRow * N>(values, *this);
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
