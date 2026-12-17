#pragma once

#include <array>
#include <cstddef>
#include <scaluq/type/complex.hpp>
#include <type_traits>
#include <utility>

#include "simd.hpp"

namespace scaluq::internal {

// Declared in every pass so that uninstantiated SIMD kernels still parse in device code.
template <Precision P>
class SimdComplex;

template <Precision P, CoefKind Kind>
using SimdCoef = CoefFor<SimdComplex<P>, Kind>;

#ifdef SCALUQ_HAS_HOST_SIMD

namespace simd_complex_detail {

template <std::size_t Mask, std::size_t... Lanes>
auto make_xor_permutation(std::index_sequence<Lanes...>) -> std::index_sequence<(Lanes ^ Mask)...>;

template <std::size_t Mask, std::size_t LaneCount>
using XorPermutation = decltype(make_xor_permutation<Mask>(std::make_index_sequence<LaneCount>{}));

template <std::size_t... Lanes>
auto make_even_lane_selection(std::index_sequence<Lanes...>)
    -> std::index_sequence<static_cast<std::size_t>((Lanes & 1ULL) == 0)...>;

template <std::size_t LaneCount>
using EvenLaneSelection = decltype(make_even_lane_selection(std::make_index_sequence<LaneCount>{}));

}  // namespace simd_complex_detail

// A native vector of interleaved complex numbers: [re0, im0, re1, im1, ...].
template <Precision P>
class SimdComplex {
    static_assert(P == Precision::F32 || P == Precision::F64);

    using Scalar = std::conditional_t<P == Precision::F64, double, float>;
    using Tag = simd_ops::Tag<Scalar>;
    using Simd = simd_ops::Simd<Scalar>;
    Simd _data;

    static Simd broadcast(Scalar value) { return hn::Set(Tag{}, value); }

    // Takes `one` in the complex lanes whose index has Bit set, and `zero` in the others.
    template <std::size_t Bit>
    static Simd blend(const Simd& zero, const Simd& one) {
        static_assert((1ULL << Bit) < complex_lanes);
        using Mask = hwy::MakeUnsigned<Scalar>;
        constexpr auto mask = [] {
            std::array<Mask, scalar_lanes> result{};
            for (std::size_t lane = 0; lane < scalar_lanes; ++lane) {
                if ((lane >> (Bit + 1)) & 1) result[lane] = static_cast<Mask>(-1);
            }
            return result;
        }();
        const hn::RebindToUnsigned<Tag> mask_tag;
        return hn::IfVecThenElse(hn::BitCast(Tag{}, hn::LoadU(mask_tag, mask.data())), one, zero);
    }

    // Selects an argument per complex lane. Bits of the lane index, in the given order, form the
    // argument index from its least significant bit.
    template <std::size_t Bit>
    static Simd select(Scalar v0, Scalar v1) {
        return blend<Bit>(broadcast(v0), broadcast(v1));
    }
    template <std::size_t Bit0, std::size_t Bit1>
    static Simd select(Scalar v0, Scalar v1, Scalar v2, Scalar v3) {
        return blend<Bit1>(select<Bit0>(v0, v1), select<Bit0>(v2, v3));
    }
    template <std::size_t Bit0, std::size_t Bit1, std::size_t Bit2>
    static Simd select(
        Scalar v0, Scalar v1, Scalar v2, Scalar v3, Scalar v4, Scalar v5, Scalar v6, Scalar v7) {
        return blend<Bit2>(select<Bit0, Bit1>(v0, v1, v2, v3), select<Bit0, Bit1>(v4, v5, v6, v7));
    }

public:
    static constexpr std::size_t scalar_lanes = simd_ops::lanes<Scalar>;
    static constexpr std::size_t complex_lanes = scalar_lanes / 2;

    class ZeroExpression;

    class Coef {
        friend class SimdComplex;
        Simd _real, _imag;
        Coef(const Simd& real, const Simd& imag) : _real(real), _imag(imag) {}

    public:
        static Coef splat(const Complex<P>& coef) {
            return Coef(broadcast(static_cast<Scalar>(coef.real())),
                        broadcast(static_cast<Scalar>(coef.imag())));
        }
        template <std::size_t Bit>
        static Coef select_complex_lane_bit(const Complex<P>& zero, const Complex<P>& one) {
            return select_complex_lane_bits<Bit>(zero, one);
        }
        template <std::size_t... Bits, typename... Coefs>
        static Coef select_complex_lane_bits(const Coefs&... coefs) {
            return Coef(select<Bits...>(static_cast<Scalar>(coefs.real())...),
                        select<Bits...>(static_cast<Scalar>(coefs.imag())...));
        }

        SimdComplex operator*(const SimdComplex& value) const {
            const auto real_part = hn::Mul(_real, value._data);
            return SimdComplex(hn::MulAdd(_imag, value.multiply_by_i()._data, real_part));
        }
        SimdComplex fma(const SimdComplex& value, const SimdComplex& accumulator) const {
            const auto real_part = hn::MulAdd(_real, value._data, accumulator._data);
            return SimdComplex(hn::MulAdd(_imag, value.multiply_by_i()._data, real_part));
        }
        SimdComplex fma(const SimdComplex& value, ZeroExpression) const { return *this * value; }
    };

    class RCoef {
        friend class SimdComplex;
        Simd _value;
        explicit RCoef(const Simd& value) : _value(value) {}

    public:
        static RCoef splat(const Complex<P>& coef) {
            return RCoef(broadcast(static_cast<Scalar>(coef.real())));
        }
        template <std::size_t Bit>
        static RCoef select_complex_lane_bit(const Complex<P>& zero, const Complex<P>& one) {
            return select_complex_lane_bits<Bit>(zero, one);
        }
        template <std::size_t... Bits, typename... Coefs>
        static RCoef select_complex_lane_bits(const Coefs&... coefs) {
            return RCoef(select<Bits...>(static_cast<Scalar>(coefs.real())...));
        }

        SimdComplex operator*(const SimdComplex& value) const {
            return SimdComplex(hn::Mul(_value, value._data));
        }
        SimdComplex fma(const SimdComplex& value, const SimdComplex& accumulator) const {
            return SimdComplex(hn::MulAdd(_value, value._data, accumulator._data));
        }
        SimdComplex fma(const SimdComplex& value, ZeroExpression) const { return *this * value; }
    };

    class ICoef {
        friend class SimdComplex;
        Simd _value;
        explicit ICoef(const Simd& value) : _value(value) {}

    public:
        static ICoef splat(const Complex<P>& coef) {
            return ICoef(broadcast(static_cast<Scalar>(coef.imag())));
        }
        template <std::size_t Bit>
        static ICoef select_complex_lane_bit(const Complex<P>& zero, const Complex<P>& one) {
            return select_complex_lane_bits<Bit>(zero, one);
        }
        template <std::size_t... Bits, typename... Coefs>
        static ICoef select_complex_lane_bits(const Coefs&... coefs) {
            return ICoef(select<Bits...>(static_cast<Scalar>(coefs.imag())...));
        }

        SimdComplex operator*(const SimdComplex& value) const {
            return SimdComplex(hn::Mul(_value, value.multiply_by_i()._data));
        }
        SimdComplex fma(const SimdComplex& value, const SimdComplex& accumulator) const {
            return SimdComplex(hn::MulAdd(_value, value.multiply_by_i()._data, accumulator._data));
        }
        SimdComplex fma(const SimdComplex& value, ZeroExpression) const { return *this * value; }
    };

    class ZeroExpression {
    public:
        // 項がすべて ZeroExpression のときに呼ばれうる
        void store_aligned(Complex<P>* ptr) const { zero().store_aligned(ptr); }
    };

    class ZeroCoef {
    public:
        static ZeroCoef splat(const Complex<P>&) { return {}; }
        template <std::size_t Bit>
        static ZeroCoef select_complex_lane_bit(const Complex<P>&, const Complex<P>&) {
            return {};
        }
        template <std::size_t... Bits, typename... Coefs>
        static ZeroCoef select_complex_lane_bits(const Coefs&...) {
            return {};
        }

        ZeroExpression operator*(const SimdComplex&) const { return {}; }
        SimdComplex fma(const SimdComplex&, const SimdComplex& accumulator) const {
            return accumulator;
        }
        ZeroExpression fma(const SimdComplex&, ZeroExpression) const { return {}; }
    };

    class OneCoef {
    public:
        static OneCoef splat(const Complex<P>&) { return {}; }
        template <std::size_t Bit>
        static OneCoef select_complex_lane_bit(const Complex<P>&, const Complex<P>&) {
            return {};
        }
        template <std::size_t... Bits, typename... Coefs>
        static OneCoef select_complex_lane_bits(const Coefs&...) {
            return {};
        }

        SimdComplex operator*(const SimdComplex& value) const { return value; }
        SimdComplex fma(const SimdComplex& value, const SimdComplex& accumulator) const {
            return value + accumulator;
        }
        SimdComplex fma(const SimdComplex& value, ZeroExpression) const { return value; }
    };

private:
    // Accumulate both components against the original lanes. Multiplying the imaginary
    // sum by i once per row saves a shuffle and sign change on each input.
    template <bool HasRe, bool HasIm>
    struct Dot {
        Simd re, im;

        template <bool HasSum>
        static Simd accumulate(Simd coefficient, Simd value, Simd sum) {
            if constexpr (HasSum) return hn::MulAdd(coefficient, value, sum);
            return hn::Mul(coefficient, value);
        }

        template <typename C>
        auto add(const C& c, Simd v) const {
            if constexpr (std::is_same_v<C, ZeroCoef>) {
                return *this;
            } else if constexpr (std::is_same_v<C, OneCoef>) {
                return Dot<true, HasIm>{HasRe ? hn::Add(re, v) : v, im};
            } else if constexpr (std::is_same_v<C, RCoef>) {
                return Dot<true, HasIm>{accumulate<HasRe>(c._value, v, re), im};
            } else if constexpr (std::is_same_v<C, ICoef>) {
                return Dot<HasRe, true>{re, accumulate<HasIm>(c._value, v, im)};
            } else {
                return Dot<true, true>{accumulate<HasRe>(c._real, v, re),
                                       accumulate<HasIm>(c._imag, v, im)};
            }
        }

        auto finish() const {
            if constexpr (HasRe && HasIm) {
                return SimdComplex(hn::AddSub(re, hn::Reverse2(Tag{}, im)));
            } else if constexpr (HasRe) {
                return SimdComplex(re);
            } else if constexpr (HasIm) {
                return SimdComplex(im).multiply_by_i();
            } else {
                return ZeroExpression{};
            }
        }

        template <typename C, typename... Rest>
        auto reduce(const SimdComplex* v, const C& c, const Rest&... rest) const {
            const auto next = add(c, v->_data);
            if constexpr (sizeof...(Rest) == 0)
                return next.finish();
            else
                return next.reduce(v + 1, rest...);
        }
    };

public:
    // For Y, swapping before the multiply lets the compiler combine both lane permutations.
    static auto dot_row(const Kokkos::Array<SimdComplex, 2>& v, const ZeroCoef&, const auto& b) {
        return b * v[1];
    }

    template <typename... Coefs>
    static auto dot_row(const Kokkos::Array<SimdComplex, sizeof...(Coefs)>& v,
                        const Coefs&... coefs) {
        return Dot<false, false>{}.reduce(v.data(), coefs...);
    }

    explicit SimdComplex(const Simd& data) : _data(data) {}

    static SimdComplex zero() { return SimdComplex(hn::Zero(Tag{})); }

    static SimdComplex load_aligned(const Complex<P>* ptr) {
        return SimdComplex(hn::Load(Tag{}, reinterpret_cast<const Scalar*>(ptr)));
    }

    void store_aligned(Complex<P>* ptr) const {
        hn::Store(_data, Tag{}, reinterpret_cast<Scalar*>(ptr));
    }

    // (re, im) -> (-im, re). Kept as a separate step so that the compiler can share it between all
    // matrix rows that multiply the same vector.
    SimdComplex multiply_by_i() const {
        using NegatedLanes = simd_complex_detail::EvenLaneSelection<scalar_lanes>;
        return SimdComplex(simd_ops::negate<Scalar>(hn::Reverse2(Tag{}, _data), NegatedLanes{}));
    }

    // Uses an immediate-operand shuffle when the swap stays within or between adjacent 128-bit
    // blocks, and a table lookup for the wider swaps of 256-bit and 512-bit vectors.
    template <std::size_t ComplexLaneMask>
    SimdComplex permute_complex_lanes_xor() const {
        static_assert(ComplexLaneMask != 0);
        static_assert(ComplexLaneMask < complex_lanes);
        constexpr std::size_t swap_distance_bytes = ComplexLaneMask * 2 * sizeof(Scalar);
        if constexpr (swap_distance_bytes == 8) {
            return SimdComplex(hn::Shuffle1032(_data));
        } else if constexpr (swap_distance_bytes == 16) {
            return SimdComplex(hn::SwapAdjacentBlocks(_data));
        } else {
            using Permutation =
                simd_complex_detail::XorPermutation<(ComplexLaneMask << 1), scalar_lanes>;
            return SimdComplex(simd_ops::permute<Scalar>(_data, Permutation{}));
        }
    }

    friend SimdComplex operator+(const SimdComplex& lhs, const SimdComplex& rhs) {
        return SimdComplex(hn::Add(lhs._data, rhs._data));
    }

    // ゼロの項に対する加算を削減
    friend SimdComplex operator+(ZeroExpression, const SimdComplex& rhs) { return rhs; }
    friend SimdComplex operator+(const SimdComplex& lhs, ZeroExpression) { return lhs; }
    friend ZeroExpression operator+(ZeroExpression, ZeroExpression) { return {}; }
};

#endif

// A heterogeneous row of precomputed coefficients. Index each field so repeated
// coefficient types stay distinct without relying on std::tuple in device code.
template <std::size_t Column, typename C>
struct MatrixEntry {
    C coef;
};

template <typename Indices, typename... Coefs>
struct MatrixRow;

template <std::size_t... I, typename... Coefs>
struct MatrixRow<std::index_sequence<I...>, Coefs...> : MatrixEntry<I, Coefs>... {
    template <typename Packet>
    KOKKOS_FORCEINLINE_FUNCTION auto dot(const Kokkos::Array<Packet, sizeof...(I)>& values) const {
        return Packet::dot_row(values, MatrixEntry<I, Coefs>::coef...);
    }
};

template <std::size_t N, CoefKind... Kinds>
struct MatrixRows {
    static_assert(sizeof...(Kinds) == N * N);
    static constexpr std::array<CoefKind, N * N> kinds{Kinds...};

    // Each lane XORs its in-register target bits into both the row and column.
    // Separate RowMaker from operator() so the Bits... pack is not followed by a deduced type.
    template <typename Packet, std::size_t Row, std::size_t... Bits>
    struct RowMaker {
        template <std::size_t Col, typename Matrix, std::size_t... Lanes>
        static auto entry(const Matrix& m, std::index_sequence<Lanes...>) {
            if constexpr (sizeof...(Bits) == 0) {
                constexpr CoefKind kind = kinds[Row * N + Col];
                return CoefFor<Packet, kind>::splat(m[Row][Col]);
            } else {
                constexpr CoefKind kind =
                    common_coef_kind(kinds[(Row ^ Lanes) * N + (Col ^ Lanes)]...);
                return CoefFor<Packet, kind>::template select_complex_lane_bits<Bits...>(
                    m[Row ^ Lanes][Col ^ Lanes]...);
            }
        }

        template <typename Matrix, std::size_t... I>
        static auto make_cols(const Matrix& m, std::index_sequence<I...> columns) {
            using Lanes = std::make_index_sequence<1ULL << sizeof...(Bits)>;
            return MatrixRow<decltype(columns),
                             decltype(RowMaker::template entry<I>(m, Lanes{}))...>{
                {RowMaker::template entry<I>(m, Lanes{})}...};
        }

        template <typename Matrix>
        auto operator()(const Matrix& m) const {
            return make_cols(m, std::make_index_sequence<N>{});
        }
    };

    template <typename Packet, std::size_t Row, std::size_t... Bits>
    static constexpr RowMaker<Packet, Row, Bits...> make{};
};

}  // namespace scaluq::internal
