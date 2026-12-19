#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <scaluq/type/complex.hpp>
#include <scaluq/types.hpp>
#include <type_traits>
#include <utility>

#include "scalar_packet.hpp"
#include "simd.hpp"

namespace scaluq::internal {

// Declared in every pass so that uninstantiated SIMD kernels still parse in device code.
template <Precision P>
class SimdComplex;

template <typename State>
#ifdef SCALUQ_HAS_HOST_SIMD
inline constexpr bool supports_gate_simd =
    (State::space == ExecutionSpace::Host || State::space == ExecutionSpace::HostSerial) &&
    SimdTraits<State::prec>::supported;
#else
inline constexpr bool supports_gate_simd = false;
#endif

template <std::size_t MaxBits, std::size_t Lanes, typename Fn>
void dispatch_inlane_targets(std::uint64_t targets, const Fn& fn) {
    static_assert(std::has_single_bit(Lanes));
    const auto mask = targets & (Lanes - 1);
    auto visit = [&]<std::uint64_t M>() {
        if constexpr (std::popcount(M) <= MaxBits) {
            if (mask == M) fn.template operator()<M>();
        }
    };
    [&]<std::size_t... M>(std::index_sequence<M...>) {
        (visit.template operator()<M>(), ...);
    }(std::make_index_sequence<Lanes>{});
}

// Expand the low matrix-index bits into the selected lane positions.
constexpr std::uint64_t lane_xor_mask(std::size_t column, std::uint64_t mask) {
    std::uint64_t result = 0;
    for (; mask; mask &= mask - 1, column >>= 1)
        if (column & 1) result |= mask & -mask;
    return result;
}

#ifdef SCALUQ_HAS_HOST_SIMD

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
            return bf16_to_float(value);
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

public:
    static constexpr std::size_t scalar_lanes = simd_ops::lanes<Scalar>;
    static constexpr std::size_t complex_lanes = scalar_lanes / 2;
    using Component = Simd;
    using Coef = Coefficient<CoefKind::General, Simd>;

    template <CoefKind Kind, std::uint64_t LaneMask>
    static HWY_INLINE Coefficient<Kind, Simd> coefficient(const auto&... entries) {
        static_assert(sizeof...(entries) == 1ULL << std::popcount(LaneMask));
        static_assert(LaneMask < complex_lanes);
        if constexpr (LaneMask == complex_lanes - 1 && std::is_same_v<Scalar, float>) {
            // Widen a full packet once before duplicating real and imaginary components.
            using Pair = std::conditional_t<sizeof(Storage) == 2, std::uint32_t, std::uint64_t>;
            const hn::Repartition<Pair, StorageTag> d;
            const std::array pairs{std::bit_cast<Pair>(entries)...};
            const auto raw = hn::BitCast(StorageTag{}, hn::LoadU(d, pairs.data()));
            const auto v = [&] {
                if constexpr (std::is_same_v<Scalar, Storage>)
                    return raw;
                else
                    return hn::PromoteTo(Tag{}, raw);
            }();
            return make_coefficient<Kind>(hn::DupEven(v), hn::DupOdd(v));
        } else {
            const std::array values{entries...};
            auto select = [&](bool imag) {
                auto get = [&](std::size_t i) {
                    return convert(imag ? values[i].imag() : values[i].real());
                };
                if constexpr (LaneMask == 0) return broadcast(get(0));
                // A single blend avoids building and reloading a temporary lane array on AVX2.
                else if constexpr (std::has_single_bit(LaneMask))
                    return blend<std::countr_zero(LaneMask)>(broadcast(get(0)), broadcast(get(1)));
                else {
                    constexpr auto indices = [] {
                        std::array<std::size_t, scalar_lanes> result{};
                        for (std::size_t i = 0; i < scalar_lanes; ++i) {
                            std::size_t bit = 1;
                            for (auto m = LaneMask; m; m &= m - 1, bit <<= 1)
                                if ((i / 2) & (m & -m)) result[i] |= bit;
                        }
                        return result;
                    }();
                    std::array<Scalar, scalar_lanes> lanes{};
                    for (std::size_t i = 0; i < scalar_lanes; ++i) lanes[i] = get(indices[i]);
                    return hn::LoadU(Tag{}, lanes.data());
                }
            };
            return make_coefficient<Kind>(select(false), select(true));
        }
    }

private:
    // Accumulate both components against the original lanes. Multiplying the imaginary
    // sum by i once per row saves a shuffle and sign change on each input.
    template <bool HasRe, bool HasIm>
    struct Dot {
        Simd re, im;

        template <bool HasSum>
        static HWY_INLINE Simd accumulate(Simd coefficient, Simd value, Simd sum) {
            if constexpr (HasSum) return hn::MulAdd(coefficient, value, sum);
            return hn::Mul(coefficient, value);
        }

        template <CoefKind Kind>
        HWY_INLINE auto add(const Coefficient<Kind, Simd>& c, Simd v) const {
            using enum CoefKind;
            if constexpr (Kind == Zero)
                return *this;
            else if constexpr (Kind == One)
                return Dot<true, HasIm>{HasRe ? hn::Add(re, v) : v, im};
            else if constexpr (Kind == Real)
                return Dot<true, HasIm>{accumulate<HasRe>(c.real, v, re), im};
            else if constexpr (Kind == Imag)
                return Dot<HasRe, true>{re, accumulate<HasIm>(c.imag, v, im)};
            else
                return Dot<true, true>{accumulate<HasRe>(c.real, v, re),
                                       accumulate<HasIm>(c.imag, v, im)};
        }

        HWY_INLINE auto finish() const {
            if constexpr (HasRe && HasIm) {
                return SimdComplex(hn::AddSub(re, hn::Reverse2(Tag{}, im)));
            } else if constexpr (HasRe) {
                return SimdComplex(re);
            } else if constexpr (HasIm) {
                return SimdComplex(im).multiply_by_i();
            } else {
                return zero();
            }
        }

        // Keep all inputs in registers across rows of the 8x8 kernel.
        template <std::size_t First, std::size_t I, std::size_t N>
        HWY_INLINE SimdComplex reduce(const Kokkos::Array<SimdComplex, N>& v,
                                      const auto& matrix) const {
            const auto next = add(matrix.template get<First + I>(), v[I]._data);
            if constexpr (I + 1 == N)
                return next.finish();
            else
                return next.template reduce<First, I + 1>(v, matrix);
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

    template <std::size_t First, std::uint64_t LaneMask, CoefKind... Kinds, std::size_t N>
    static HWY_INLINE SimdComplex dot_row(const Kokkos::Array<SimdComplex, N>& v,
                                          const auto& matrix) {
        using enum CoefKind;
        constexpr std::array kinds{Kinds...};
        // Direct FMA preserves 1x1 rounding and shares both shuffles across the F32 rows.
        if constexpr ((N == 1 || (N == 2 && P == Precision::F32 && LaneMask == 0)) &&
                      ((Kinds == General) && ...)) {
            const auto& a = matrix.template get<First>();
            const auto first =
                hn::MulAdd(a.imag, v[0].multiply_by_i()._data, hn::Mul(a.real, v[0]._data));
            if constexpr (N == 1)
                return SimdComplex(first);
            else {
                const auto& b = matrix.template get<First + 1>();
                return SimdComplex(hn::MulAdd(
                    b.imag, v[1].multiply_by_i()._data, hn::MulAdd(b.real, v[1]._data, first)));
            }
        } else if constexpr (N == 2 && kinds[0] == Zero && kinds[1] == Imag) {
            // Swap before multiplying so Y can combine both lane permutations.
            return SimdComplex(
                hn::Mul(matrix.template get<First + 1>().imag, v[1].multiply_by_i()._data));
        } else {
            return Dot<false, false>{}.template reduce<First, 0>(v, matrix);
        }
    }

    explicit SimdComplex(const Simd& data) : _data(data) {}

    static SimdComplex zero() { return SimdComplex(hn::Zero(Tag{})); }

    static HWY_INLINE SimdComplex load_aligned(const Complex<P>* ptr) {
        const auto data = hn::Load(StorageTag{}, reinterpret_cast<const Storage*>(ptr));
        if constexpr (std::is_same_v<Scalar, Storage>)
            return SimdComplex(data);
        else
            return SimdComplex(hn::PromoteTo(Tag{}, data));
    }

    HWY_INLINE void store_aligned(Complex<P>* ptr) const {
        auto* dest = reinterpret_cast<Storage*>(ptr);
        if constexpr (std::is_same_v<Scalar, Storage>)
            hn::Store(_data, StorageTag{}, dest);
        else
            hn::Store(hn::DemoteTo(StorageTag{}, _data), StorageTag{}, dest);
    }

    // Exchange storage directly so half-precision NaN payloads survive a permutation.
    static void swap_aligned(Complex<P>* a, Complex<P>* b) {
        auto* x = reinterpret_cast<Storage*>(a);
        auto* y = reinterpret_cast<Storage*>(b);
        const auto left = hn::Load(StorageTag{}, x);
        const auto right = hn::Load(StorageTag{}, y);
        hn::Store(right, StorageTag{}, x);
        hn::Store(left, StorageTag{}, y);
    }

    // (re, im) -> (-im, re). Kept as a separate step so that the compiler can share it between all
    // matrix rows that multiply the same vector.
    SimdComplex multiply_by_i() const {
        return SimdComplex(simd_ops::negate_even_lanes<Scalar>(hn::Reverse2(Tag{}, _data)));
    }

    template <std::size_t Mask>
    SimdComplex permute_complex_lanes_xor() const {
        static_assert(Mask < complex_lanes);
        if constexpr (Mask == 0)
            return *this;
        else {
            // A double pair spans a 128-bit block, represented by two adjacent words.
            using Pair = std::conditional_t<sizeof(Scalar) == 2, std::uint32_t, std::uint64_t>;
            const hn::Repartition<Pair, Tag> pairs;
            static constexpr auto mask = Mask * (2 * sizeof(Scalar) / sizeof(Pair));
            const auto v = hn::BitCast(pairs, _data);
            const auto shuffled = [&] {
                if constexpr (mask == 1 && sizeof(Scalar) == 4)
                    // Keep floating-point shuffles adjacent so GCC folds the Y rotation.
                    return hn::BitCast(pairs, hn::Shuffle1032(_data));
                else if constexpr (mask == 1)
                    return hn::Reverse2(pairs, v);
                else if constexpr (mask == 2 && sizeof(Pair) == 4)
                    return hn::Shuffle1032(v);
                else if constexpr (mask == 3) {
#if HWY_TARGET == HWY_AVX2
                    // Highway 1.4 Reverse4 emits two shuffles for uint64_t on GCC 13.
                    if constexpr (sizeof(Pair) == 8)
                        return hn::Vec<decltype(pairs)>{_mm256_permute4x64_epi64(v.raw, 0x1b)};
                    else
#endif
                        return hn::Reverse4(pairs, v);
                } else if constexpr (mask == 16 / sizeof(Pair))
                    return hn::SwapAdjacentBlocks(v);
                else {
                    constexpr auto indices = [] {
                        std::array<hwy::MakeSigned<Pair>, simd_ops::lanes<Pair>> result{};
                        for (std::size_t i = 0; i < result.size(); ++i) result[i] = i ^ mask;
                        return result;
                    }();
                    return hn::TableLookupLanes(v, hn::SetTableIndices(pairs, indices.data()));
                }
            }();
            return SimdComplex(hn::BitCast(Tag{}, shuffled));
        }
    }

    friend SimdComplex operator+(const SimdComplex& lhs, const SimdComplex& rhs) {
        return SimdComplex(hn::Add(lhs._data, rhs._data));
    }
};
#endif
}  // namespace scaluq::internal
