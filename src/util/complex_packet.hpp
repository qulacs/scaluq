#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <scaluq/type/complex.hpp>
#include <scaluq/types.hpp>
#include <type_traits>
#include <utility>

// Highway is host-only, so offload toolchains (CUDA/HIP/SYCL) disable it across both host and
// device passes to avoid cross-execution-space calls and pass divergence. SCALUQ_HAS_HOST_SIMD
// marks CPU builds that have a native vector unit; everywhere else the gate kernels use their
// scalar implementations.
#if !defined(SCALUQ_STATIC_ANALYSIS) && !defined(SCALUQ_USE_DEVICE) && !defined(__CUDACC__) && \
    !defined(__HIP__) && !defined(SYCL_LANGUAGE_VERSION)

// Static dispatch from headers alone: no libhwy symbols are referenced, even by debug assertions.
#define HWY_HEADER_ONLY
#define HWY_COMPILE_ONLY_STATIC
// SimdPacket stores vectors as members, which sizeless SVE/RVV types forbid. SVE CPUs use NEON.
#define HWY_DISABLED_TARGETS (HWY_ALL_SVE | HWY_RVV)
// -march=haswell does not enable AES, which Highway otherwise requires for SSE4 and above: without
// this opt-out an AVX2 build would silently drop to 128-bit SSSE3.
#define HWY_DISABLE_PCLMUL_AES
#include <hwy/highway.h>

#if HWY_TARGET != HWY_SCALAR && HWY_TARGET != HWY_EMU128 && HWY_HAVE_FLOAT64
#define SCALUQ_HAS_HOST_SIMD
#endif
#endif

#ifdef SCALUQ_HAS_HOST_SIMD
namespace scaluq::internal {

namespace hn = hwy::HWY_NAMESPACE;

template <Precision P>
struct SimdTraits {
    static constexpr bool supported = false;
};

template <>
struct SimdTraits<Precision::F64> {
    static constexpr bool supported = true;
    using Scalar = double;
};
template <>
struct SimdTraits<Precision::F32> {
    static constexpr bool supported = true;
    using Scalar = float;
};

namespace simd_ops {

template <typename Scalar>
using Tag = hn::ScalableTag<Scalar>;

template <typename Scalar>
using Simd = hn::Vec<Tag<Scalar>>;

template <typename Scalar>
inline constexpr std::size_t lanes = hn::MaxLanes(Tag<Scalar>{});

// Flip only the sign bits, preserving signed zero and NaN payloads.
template <typename Scalar>
HWY_INLINE Simd<Scalar> negate_even_lanes(const Simd<Scalar>& value) {
    using U = hwy::MakeUnsigned<Scalar>;
    static constexpr auto mask = [] {
        std::array<U, lanes<Scalar>> bits{};
        for (std::size_t i = 0; i < bits.size(); i += 2) bits[i] = U{1} << (sizeof(U) * 8 - 1);
        return bits;
    }();
    return hn::Xor(value, hn::BitCast(Tag<Scalar>{}, hn::LoadU(Tag<U>{}, mask.data())));
}

}  // namespace simd_ops

}  // namespace scaluq::internal
#endif

namespace scaluq::internal {
// Join-semilattice under `|`:
// bit 0: may be zero / non-unit, bit 1: may have nonzero real part, bit 2: may have nonzero imag.
enum class CoefKind : unsigned {
    Zero = 0b001,
    One = 0b010,
    Real = 0b011,
    Imag = 0b101,
    General = 0b111,
};

constexpr CoefKind operator|(CoefKind a, CoefKind b) {
    return static_cast<CoefKind>(static_cast<unsigned>(a) | static_cast<unsigned>(b));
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

template <Precision P>
class ScalarPacket {
    using Value = Complex<P>;
    Value _value;

public:
    using Component = Float<P>;
    static constexpr std::size_t complex_lanes = 1;

    KOKKOS_INLINE_FUNCTION const Value& value() const { return _value; }
    KOKKOS_INLINE_FUNCTION explicit ScalarPacket(Value value) : _value(value) {}
    KOKKOS_INLINE_FUNCTION static ScalarPacket load_aligned(const Value* ptr) {
        return ScalarPacket(*ptr);
    }
    KOKKOS_INLINE_FUNCTION void store_aligned(Value* ptr) const { *ptr = _value; }

    KOKKOS_INLINE_FUNCTION static void swap_aligned(Value* a, Value* b) {
        // Copy storage directly so non-finite values and signed zeros are preserved.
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
};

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

// Declared in every pass so that uninstantiated SIMD kernels still parse in device code.
template <Precision P>
class SimdPacket;

template <typename State>
#ifdef SCALUQ_HAS_HOST_SIMD
inline constexpr bool supports_host_simd =
    (State::space == ExecutionSpace::Host || State::space == ExecutionSpace::HostSerial) &&
    SimdTraits<State::prec>::supported;
#else
inline constexpr bool supports_host_simd = false;
#endif

#ifdef SCALUQ_HAS_HOST_SIMD

// A native vector of interleaved complex numbers: [re0, im0, re1, im1, ...].
template <Precision P>
class SimdPacket {
    using Scalar = typename SimdTraits<P>::Scalar;
    using Tag = simd_ops::Tag<Scalar>;
    using Simd = simd_ops::Simd<Scalar>;
    static_assert(sizeof(Complex<P>) == 2 * sizeof(Scalar));
    Simd _data;

    static Simd broadcast(Scalar value) { return hn::Set(Tag{}, value); }

    // Takes `one` in the complex lanes whose index has Bit set, and `zero` in the others.
    template <std::size_t Bit>
    static HWY_INLINE Simd blend(const Simd& zero, const Simd& one) {
        static_assert((1ULL << Bit) < complex_lanes);
        using Mask = hwy::MakeUnsigned<Scalar>;
        static constexpr auto mask = [] {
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
    const Simd& native() const { return _data; }
    static constexpr std::size_t scalar_lanes = simd_ops::lanes<Scalar>;
    static constexpr std::size_t complex_lanes = scalar_lanes / 2;
    using Component = Simd;
    using Coef = Coefficient<CoefKind::General, Simd>;

    template <CoefKind Kind, std::uint64_t LaneMask>
    static HWY_INLINE Coefficient<Kind, Simd> coefficient(const auto&... entries) {
        static_assert(sizeof...(entries) == 1ULL << std::popcount(LaneMask));
        static_assert(LaneMask < complex_lanes);
        if constexpr (LaneMask == complex_lanes - 1 && std::is_same_v<Scalar, float>) {
            using Pair = std::uint64_t;
            const hn::Repartition<Pair, Tag> d;
            const std::array pairs{std::bit_cast<Pair>(entries)...};
            const auto v = hn::BitCast(Tag{}, hn::LoadU(d, pairs.data()));
            return make_coefficient<Kind>(hn::DupEven(v), hn::DupOdd(v));
        } else {
            const std::array values{entries...};
            auto select = [&](bool imag) {
                auto get = [&](std::size_t i) {
                    return imag ? values[i].imag() : values[i].real();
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

    // Accumulate real- and imaginary-coefficient products separately, then combine once per row.
    // This eliminates per-term shuffles/additions (1.30-1.39x faster on AVX2 8x8) and keeps error
    // at O(eps) for unitary/O(1) gates, though extreme non-unitary in-term cancellation can lose
    // precision earlier than forming each complex product first.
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
                return SimdPacket(hn::AddSub(re, hn::Reverse2(Tag{}, im)));
            } else if constexpr (HasRe) {
                return SimdPacket(re);
            } else if constexpr (HasIm) {
                return SimdPacket(im).multiply_by_i();
            } else {
                return zero();
            }
        }
    };

    class DotAcc {
        Dot<true, true> _sum;

    public:
        DotAcc() : _sum{hn::Zero(Tag{}), hn::Zero(Tag{})} {}

        HWY_INLINE void fma(const Coef& coef, const SimdPacket& value) {
            _sum = _sum.add(coef, value._data);
        }
        HWY_INLINE SimdPacket finish() const { return _sum.finish(); }
    };

    explicit SimdPacket(const Simd& data) : _data(data) {}

    static SimdPacket zero() { return SimdPacket(hn::Zero(Tag{})); }

    static HWY_INLINE SimdPacket load_aligned(const Complex<P>* ptr) {
        return SimdPacket(hn::Load(Tag{}, reinterpret_cast<const Scalar*>(ptr)));
    }

    HWY_INLINE void store_aligned(Complex<P>* ptr) const {
        hn::Store(_data, Tag{}, reinterpret_cast<Scalar*>(ptr));
    }

    static HWY_INLINE void swap_aligned(Complex<P>* a, Complex<P>* b) {
        const auto left = load_aligned(a);
        const auto right = load_aligned(b);
        right.store_aligned(a);
        left.store_aligned(b);
    }

    // (re, im) -> (-im, re), preserving signed zero and NaN payloads.
    HWY_INLINE SimdPacket multiply_by_i() const {
        return SimdPacket(simd_ops::negate_even_lanes<Scalar>(hn::Reverse2(Tag{}, _data)));
    }

    template <std::size_t Mask>
    HWY_INLINE SimdPacket permute_complex_lanes_xor() const {
        static_assert(Mask < complex_lanes);
        if constexpr (Mask == 0)
            return *this;
        else {
            // A double pair spans a 128-bit block, represented by two adjacent words.
            using Pair = std::uint64_t;
            const hn::Repartition<Pair, Tag> pairs;
            static constexpr auto mask = Mask * (2 * sizeof(Scalar) / sizeof(Pair));
            const auto v = hn::BitCast(pairs, _data);
            const auto shuffled = [&] {
                if constexpr (mask == 1 && sizeof(Scalar) == 4)
                    // Keep floating-point shuffles adjacent so GCC folds the Y rotation.
                    return hn::BitCast(pairs, hn::Shuffle1032(_data));
                else if constexpr (mask == 3) {
#if HWY_TARGET == HWY_AVX2
                    // Highway 1.4 Reverse4 emits two shuffles for uint64_t on GCC 13.
                    return hn::Vec<decltype(pairs)>{_mm256_permute4x64_epi64(v.raw, 0x1b)};
#else
                    return hn::Reverse4(pairs, v);
#endif
                } else if constexpr (mask == 16 / sizeof(Pair))
                    return hn::SwapAdjacentBlocks(v);
                else {
                    static constexpr auto indices = [] {
                        std::array<hwy::MakeSigned<Pair>, simd_ops::lanes<Pair>> result{};
                        for (std::size_t i = 0; i < result.size(); ++i) result[i] = i ^ mask;
                        return result;
                    }();
                    return hn::TableLookupLanes(v, hn::SetTableIndices(pairs, indices.data()));
                }
            }();
            return SimdPacket(hn::BitCast(Tag{}, shuffled));
        }
    }

    friend SimdPacket operator+(const SimdPacket& lhs, const SimdPacket& rhs) {
        return SimdPacket(hn::Add(lhs._data, rhs._data));
    }
};

#endif
}  // namespace scaluq::internal
