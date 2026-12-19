#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <scaluq/type/complex.hpp>
#include <utility>

namespace scaluq::internal {
enum class CoefKind { General, Real, Imag, Zero, One };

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

template <CoefKind Kind, typename T>
struct Coefficient {};

template <typename T>
struct Coefficient<CoefKind::General, T> {
    T real, imag;
};
template <typename T>
struct Coefficient<CoefKind::Real, T> {
    T real;
};
template <typename T>
struct Coefficient<CoefKind::Imag, T> {
    T imag;
};

template <CoefKind Kind, typename T>
KOKKOS_INLINE_FUNCTION Coefficient<Kind, T> make_coefficient(T real, T imag) {
    using enum CoefKind;
    if constexpr (Kind == General)
        return {real, imag};
    else if constexpr (Kind == Real)
        return {real};
    else if constexpr (Kind == Imag)
        return {imag};
    else
        return {};
}

// BF16 stores the high 16 bits of float. Avoid out-of-line GCC conversions.
template <typename T>
inline float bf16_to_float(T value) {
    return std::bit_cast<float>(std::uint32_t{std::bit_cast<std::uint16_t>(value)} << 16);
}

template <Precision P>
class ScalarPacket {
    using Value = Complex<P>;
    Value _value;

    // GCC 13 emits an out-of-line conversion for each native BF16 operand on x86.
    KOKKOS_INLINE_FUNCTION static auto widen(Float<P> x) {
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && !defined(SCALUQ_USE_DEVICE)
        if constexpr (P == Precision::BF16)
            return bf16_to_float(x);
        else
#endif
            return x;
    }

    template <CoefKind Kind>
    KOKKOS_FORCEINLINE_FUNCTION static Value product(const Coefficient<Kind, Float<P>>& c,
                                                     const Value& v) {
        using enum CoefKind;
        if constexpr (Kind == Zero)
            return {};
        else if constexpr (Kind == One)
            return v;
        else if constexpr (Kind == Real)
            return Value(widen(c.real) * widen(v.real()), widen(c.real) * widen(v.imag()));
        else if constexpr (Kind == Imag)
            return Value(-widen(c.imag) * widen(v.imag()), widen(c.imag) * widen(v.real()));
        else {
            // Separate expressions let GCC keep the F16 products in registers.
            const auto re = widen(c.real) * widen(v.real()) - widen(c.imag) * widen(v.imag());
            const auto im = widen(c.real) * widen(v.imag()) + widen(c.imag) * widen(v.real());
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
            if constexpr (P == Precision::BF16) {
                return Value(widen(lhs.real()) + widen(rhs.real()),
                             widen(lhs.imag()) + widen(rhs.imag()));
            } else
                return lhs + rhs;
        }
    }

public:
    using Component = Float<P>;
    static constexpr std::size_t complex_lanes = 1;
    KOKKOS_INLINE_FUNCTION explicit ScalarPacket(Value value) : _value(value) {}
    KOKKOS_INLINE_FUNCTION static ScalarPacket load_aligned(const Value* ptr) {
        return ScalarPacket(*ptr);
    }
    KOKKOS_INLINE_FUNCTION void store_aligned(Value* ptr) const { *ptr = _value; }

    KOKKOS_INLINE_FUNCTION static void swap_aligned(Value* a, Value* b) {
        // Copy storage directly. Passing a BF16 component through a value
        // constructor can quiet a signaling NaN on Clang.
        const auto left = *a;
        const auto right = *b;
        *a = right;
        *b = left;
    }

    template <CoefKind Kind, std::uint64_t LaneMask>
    static Coefficient<Kind, Component> coefficient(const Value& value) {
        static_assert(LaneMask == 0);
        return make_coefficient<Kind>(value.real(), value.imag());
    }

    template <std::size_t First, std::uint64_t LaneMask, CoefKind... Kinds, std::size_t N>
    KOKKOS_FORCEINLINE_FUNCTION static ScalarPacket dot_row(
        const Kokkos::Array<ScalarPacket, N>& values, const auto& matrix) {
        static_assert(LaneMask == 0);
        // Split general 8x8 rows to vectorize adjacent real/imaginary pairs on GCC.
        if constexpr (N == 8 && (P == Precision::F64 || P == Precision::F32) &&
                      ((Kinds == CoefKind::General) && ...)) {
            const auto re = sum<0, N, Kinds...>([&](auto index) {
                constexpr auto I = decltype(index)::value;
                return matrix.template get<First + I>().real * values[I]._value;
            });
            const auto im = sum<0, N, Kinds...>([&](auto index) {
                constexpr auto I = decltype(index)::value;
                return matrix.template get<First + I>().imag * values[I]._value;
            });
            return ScalarPacket(Value(re.real() - im.imag(), re.imag() + im.real()));
        } else {
            return ScalarPacket(sum<0, N, Kinds...>([&](auto index) {
                constexpr auto I = decltype(index)::value;
                return product(matrix.template get<First + I>(), values[I]._value);
            }));
        }
    }
};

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
            return Packet::template dot_row<first, LaneMask, kind<step, first + Col>...>(values,
                                                                                         *this);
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
