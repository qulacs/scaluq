#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <scaluq/type/complex.hpp>
#include <type_traits>
#include <utility>

#include "simd.hpp"

namespace scaluq::internal {

// Declared in every pass so that uninstantiated SIMD kernels still parse in device code.
template <Precision P>
class SimdComplex;

// Visit set bits from low to high. Stop at the gate arity so impossible
// target combinations never instantiate a kernel.
template <std::size_t MaxBits,
          std::size_t Lanes,
          std::size_t Bit = 0,
          typename Fn,
          std::size_t... Bits>
void dispatch_inlane_targets(std::uint64_t targets,
                             const Fn& fn,
                             std::index_sequence<Bits...> bits = {}) {
    static_assert(std::has_single_bit(Lanes));
    if constexpr (sizeof...(Bits) == MaxBits || (1ULL << Bit) == Lanes) {
        fn(bits);
    } else if (targets & (1ULL << Bit)) {
        dispatch_inlane_targets<MaxBits, Lanes, Bit + 1>(
            targets, fn, std::index_sequence<Bits..., Bit>{});
    } else {
        dispatch_inlane_targets<MaxBits, Lanes, Bit + 1>(targets, fn, bits);
    }
}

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
    using Traits = SimdTraits<P>;
    using Scalar = typename Traits::ComputeScalar;
    using Storage = typename Traits::StorageScalar;
    using Tag = typename Traits::ComputeTag;
    using StorageTag = typename Traits::StorageTag;
    using Simd = hn::Vec<Tag>;
    static_assert(sizeof(Complex<P>) == 2 * sizeof(Storage));
    static_assert(hn::MaxLanes(StorageTag{}) == hn::MaxLanes(Tag{}));
    Simd _data;

    static Scalar convert(Float<P> value) {
        if constexpr (std::is_same_v<Scalar, hwy::float16_t>)
            return hwy::float16_t::FromBits(std::bit_cast<std::uint16_t>(value));
        else if constexpr (P == Precision::BF16) {
            // BF16 stores the high 16 bits of float. Widen inline so conversion calls
            // do not spill the live SIMD accumulators on GCC.
            const auto bits = static_cast<std::uint32_t>(std::bit_cast<std::uint16_t>(value));
            return std::bit_cast<float>(bits << 16);
        } else
            return static_cast<Scalar>(value);
    }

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
    template <std::size_t... Bits>
    using LaneCoefs = std::array<Complex<P>, 1ULL << sizeof...(Bits)>;

    template <bool Imag, std::size_t... Bits>
    static Simd select(const LaneCoefs<Bits...>& values) {
        constexpr std::array<std::size_t, sizeof...(Bits)> bits{Bits...};
        return select_range<Imag, bits, sizeof...(Bits)>(values.data());
    }

    template <bool Imag, auto Bits, std::size_t Count>
    static Simd select_range(const Complex<P>* values) {
        if constexpr (Count == 0) {
            return broadcast(convert(Imag ? values->imag() : values->real()));
        } else {
            return blend<Bits[Count - 1]>(
                select_range<Imag, Bits, Count - 1>(values),
                select_range<Imag, Bits, Count - 1>(values + (1ULL << (Count - 1))));
        }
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
        // A full packet of distinct coefficients can be loaded as complex pairs.
        // Widen once before duplicating the components to avoid spilling scalar
        // conversions and broadcast temporaries on AVX2.
        static Coef from_lanes(const auto&... values)
            requires(std::is_same_v<Scalar, float> && sizeof...(values) == complex_lanes)
        {
            using Pair = std::conditional_t<sizeof(Storage) == 2, std::uint32_t, std::uint64_t>;
            const hn::Repartition<Pair, StorageTag> d;
            const std::array pairs{std::bit_cast<Pair>(values)...};
            const auto raw = hn::BitCast(StorageTag{}, hn::LoadU(d, pairs.data()));
            const auto v = [&] {
                if constexpr (std::is_same_v<Scalar, Storage>)
                    return raw;
                else
                    return hn::PromoteTo(Tag{}, raw);
            }();
            return Coef(hn::DupEven(v), hn::DupOdd(v));
        }
        static Coef splat(const Complex<P>& coef) {
            return Coef(broadcast(convert(coef.real())), broadcast(convert(coef.imag())));
        }
        template <std::size_t... Bits>
        static Coef select_complex_lane_bits(const LaneCoefs<Bits...>& coefs) {
            return Coef(select<false, Bits...>(coefs), select<true, Bits...>(coefs));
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
            return RCoef(broadcast(convert(coef.real())));
        }
        template <std::size_t... Bits>
        static RCoef select_complex_lane_bits(const LaneCoefs<Bits...>& coefs) {
            return RCoef(select<false, Bits...>(coefs));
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
            return ICoef(broadcast(convert(coef.imag())));
        }
        template <std::size_t... Bits>
        static ICoef select_complex_lane_bits(const LaneCoefs<Bits...>& coefs) {
            return ICoef(select<true, Bits...>(coefs));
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
        void store_aligned(Complex<P>* ptr) const { zero().store_aligned(ptr); }
    };

    class ZeroCoef {
    public:
        static ZeroCoef splat(const Complex<P>&) { return {}; }
        template <std::size_t... Bits>
        static ZeroCoef select_complex_lane_bits(const LaneCoefs<Bits...>&) {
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
        template <std::size_t... Bits>
        static OneCoef select_complex_lane_bits(const LaneCoefs<Bits...>&) {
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

        // Keep all inputs in registers across rows of the 8x8 kernel.
        template <typename C, typename... Rest>
        HWY_INLINE auto reduce(const SimdComplex* v, const C& c, const Rest&... rest) const {
            const auto next = add(c, v->_data);
            if constexpr (sizeof...(Rest) == 0)
                return next.finish();
            else
                return next.reduce(v + 1, rest...);
        }
    };

public:
    class DotAcc {
        Dot<true, true> _sum;

    public:
        DotAcc() : _sum{hn::Zero(Tag{}), hn::Zero(Tag{})} {}

        void fma(const Coef& coef, const SimdComplex& value) { _sum = _sum.add(coef, value._data); }
        SimdComplex finish() const { return _sum.finish(); }
    };

    // Explicit operands avoid a redundant AVX2 stack store for in-lane pairs.
    static auto dot_row(const Kokkos::Array<SimdComplex, 2>& v, const Coef& a, const Coef& b) {
        return Dot<false, false>{}.add(a, v[0]._data).add(b, v[1]._data).finish();
    }

    // For Y, swapping before the multiply lets the compiler combine both lane permutations.
    static auto dot_row(const Kokkos::Array<SimdComplex, 2>& v, const ZeroCoef&, const auto& b) {
        return b * v[1];
    }

    template <typename... Coefs>
    static HWY_INLINE auto dot_row(const Kokkos::Array<SimdComplex, sizeof...(Coefs)>& v,
                                   const Coefs&... coefs) {
        return Dot<false, false>{}.reduce(v.data(), coefs...);
    }

    explicit SimdComplex(const Simd& data) : _data(data) {}

    static SimdComplex zero() { return SimdComplex(hn::Zero(Tag{})); }

private:
    static SimdComplex from_storage(hn::Vec<StorageTag> data) {
        if constexpr (std::is_same_v<Scalar, Storage>)
            return SimdComplex(data);
        else
            return SimdComplex(hn::PromoteTo(Tag{}, data));
    }

    hn::Vec<StorageTag> to_storage() const {
        if constexpr (std::is_same_v<Scalar, Storage>)
            return _data;
        else
            return hn::DemoteTo(StorageTag{}, _data);
    }

public:
    static SimdComplex load_aligned(const Complex<P>* ptr) {
        return from_storage(hn::Load(StorageTag{}, reinterpret_cast<const Storage*>(ptr)));
    }

    void store_aligned(Complex<P>* ptr) const {
        hn::Store(to_storage(), StorageTag{}, reinterpret_cast<Storage*>(ptr));
    }

    // Split at each free qubit until each memory access covers exactly one
    // complex pair. Intervening amplitudes may belong to another worker.
    class Packed {
        std::array<std::uint64_t, std::countr_zero(complex_lanes)> _bits;

        template <typename D>
        HWY_INLINE hn::Vec<D> pack(D d, const Complex<P>* p) const {
            constexpr auto count = hn::MaxLanes(D{}) / 2;
            if constexpr (count == 1) {
                return hn::LoadU(d, reinterpret_cast<const Storage*>(p));
            } else {
                const hn::Half<D> half;
                const auto offset = _bits[std::countr_zero(count) - 1];
                return hn::Combine(d, pack(half, p + offset), pack(half, p));
            }
        }

        template <typename D>
        HWY_INLINE void unpack(D d, hn::Vec<D> v, Complex<P>* p) const {
            constexpr auto count = hn::MaxLanes(D{}) / 2;
            if constexpr (count == 1) {
                hn::StoreU(v, d, reinterpret_cast<Storage*>(p));
            } else {
                const hn::Half<D> half;
                const auto offset = _bits[std::countr_zero(count) - 1];
                unpack(half, hn::LowerHalf(half, v), p);
                unpack(half, hn::UpperHalf(half, v), p + offset);
            }
        }

    public:
        explicit Packed(std::uint64_t skip_mask) {
            auto free = ~skip_mask;
            for (auto& bit : _bits) {
                bit = free & -free;
                free &= free - 1;
            }
        }
        HWY_INLINE SimdComplex load(const Complex<P>* p) const {
            return from_storage(pack(StorageTag{}, p));
        }
        HWY_INLINE void store(Complex<P>* p, SimdComplex value) const {
            unpack(StorageTag{}, value.to_storage(), p);
        }
        HWY_INLINE void store(Complex<P>* p, ZeroExpression) const { store(p, zero()); }
    };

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
        if constexpr (sizeof(Scalar) == 2) {
            // Repartition preserves vector width: each uint32_t holds one complex pair.
            const hn::Repartition<std::uint32_t, Tag> pairs;
            const auto v = hn::BitCast(pairs, _data);
            const auto shuffled = [&] {
                if constexpr (ComplexLaneMask == 1)
                    return hn::Reverse2(pairs, v);
                else if constexpr (ComplexLaneMask == 2)
                    return hn::Shuffle1032(v);
                else if constexpr (ComplexLaneMask == 3)
                    return hn::Reverse4(pairs, v);
                else if constexpr (ComplexLaneMask == 4)
                    return hn::SwapAdjacentBlocks(v);
                else {
                    using Permutation =
                        simd_complex_detail::XorPermutation<ComplexLaneMask, complex_lanes>;
                    return simd_ops::permute<std::uint32_t>(v, Permutation{});
                }
            }();
            return SimdComplex(hn::BitCast(Tag{}, shuffled));
        } else if constexpr (swap_distance_bytes == 8) {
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
    template <bool AllTargetsOuter, typename Packet>
    KOKKOS_FORCEINLINE_FUNCTION auto dot(const Kokkos::Array<Packet, sizeof...(I)>& values) const {
        // Direct FMA shares both input shuffles across the two general F32 rows.
        // Promoted halves also compute in float but keep the split dot product's rounding order.
        if constexpr (AllTargetsOuter && sizeof...(I) == 2 &&
                      std::is_same_v<Packet, SimdComplex<Precision::F32>> &&
                      (std::is_same_v<Coefs, typename Packet::Coef> && ...)) {
            using C = typename Packet::Coef;
            return MatrixEntry<1, C>::coef.fma(values[1], MatrixEntry<0, C>::coef * values[0]);
        } else {
            return Packet::dot_row(values, MatrixEntry<I, Coefs>::coef...);
        }
    }
};

template <typename Indices, typename... Rows>
struct PreparedMatrix;

template <std::size_t... I, typename... Rows>
struct PreparedMatrix<std::index_sequence<I...>, Rows...> : MatrixEntry<I, Rows>... {
    template <std::size_t Row, typename T>
    KOKKOS_FORCEINLINE_FUNCTION static const T& get(const MatrixEntry<Row, T>& entry) {
        return entry.coef;
    }

    template <std::size_t Row, typename Packet, std::size_t N>
    KOKKOS_FORCEINLINE_FUNCTION auto dot(const Kokkos::Array<Packet, N>& values) const {
        return get<Row>(*this).template dot<sizeof...(Rows) == N>(values);
    }
};

template <std::size_t N, CoefKind... Kinds>
struct MatrixRows {
    static constexpr std::size_t dimension = N;
    // An unannotated matrix has general complex coefficients everywhere.
    static_assert(sizeof...(Kinds) == 0 || sizeof...(Kinds) == N * N);
    static constexpr auto kinds = [] {
        std::array<CoefKind, N * N> result{Kinds...};
        if constexpr (sizeof...(Kinds) == 0) result.fill(CoefKind::General);
        return result;
    }();

    // Each lane XORs its in-register target bits into both the row and column.
    template <typename Packet, std::size_t... Bits>
    struct Preparation {
        static constexpr std::size_t step = 1ULL << sizeof...(Bits);
        static_assert(N % step == 0);

        template <std::size_t Row, std::size_t Col, typename Matrix, std::size_t... Lanes>
        static auto entry(const Matrix& m, std::index_sequence<Lanes...>) {
            if constexpr (sizeof...(Bits) == 0) {
                constexpr auto kind = kinds[Row * N + Col];
                return CoefFor<Packet, kind>::splat(m[Row][Col]);
            } else {
                constexpr auto kind = common_coef_kind(kinds[(Row ^ Lanes) * N + (Col ^ Lanes)]...);
                return CoefFor<Packet, kind>::template select_complex_lane_bits<Bits...>(
                    {m[Row ^ Lanes][Col ^ Lanes]...});
            }
        }

        using Lanes = std::make_index_sequence<step>;

        template <std::size_t R, typename Matrix, std::size_t... Cols>
        using RowBase =
            MatrixRow<std::index_sequence<Cols...>,
                      decltype(entry<R, Cols>(std::declval<const Matrix&>(), Lanes{}))...>;

        // Construct rows in place. Clang 18 can lose a half-precision coefficient
        // when returning a small row of mixed coefficient types by value.
        template <std::size_t R, typename Matrix, std::size_t... Cols>
        struct Row : RowBase<R, Matrix, Cols...> {
            explicit Row(const Matrix& m)
                : RowBase<R, Matrix, Cols...>{{entry<R, Cols>(m, Lanes{})}...} {}
        };

        template <typename Matrix, std::size_t... I, std::size_t... Cols>
        static auto make(const Matrix& m, std::index_sequence<I...>, std::index_sequence<Cols...>) {
            return PreparedMatrix<std::index_sequence<(I * step)...>,
                                  Row<I * step, Matrix, Cols...>...>{
                {Row<I * step, Matrix, Cols...>(m)}...};
        }

        template <typename Matrix>
        auto operator()(const Matrix& m) const {
            return make(m, std::make_index_sequence<N / step>{}, std::make_index_sequence<N>{});
        }
    };

    template <typename Packet, std::size_t... Bits>
    static constexpr Preparation<Packet, Bits...> prepare{};
};

}  // namespace scaluq::internal
