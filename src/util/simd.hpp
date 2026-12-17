#pragma once

#include <array>
#include <cstddef>
#include <scaluq/type/floating_point.hpp>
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
// SimdComplex stores vectors as members, which sizeless SVE/RVV types forbid. SVE CPUs use NEON.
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

template <typename Storage, typename Compute = Storage>
struct SimdTypes {
    static constexpr bool supported = true;
    using StorageScalar = Storage;
    using ComputeScalar = Compute;
    using ComputeTag = hn::ScalableTag<Compute>;
    using StorageTag = hn::Rebind<Storage, ComputeTag>;
};

template <>
struct SimdTraits<Precision::F64> : SimdTypes<double> {};
template <>
struct SimdTraits<Precision::F32> : SimdTypes<float> {};
#ifdef SCALUQ_FLOAT16
template <>
struct SimdTraits<Precision::F16>
    : SimdTypes<hwy::float16_t, std::conditional_t<HWY_HAVE_FLOAT16, hwy::float16_t, float>> {};
#endif
#ifdef SCALUQ_BFLOAT16
template <>
struct SimdTraits<Precision::BF16> : SimdTypes<hwy::bfloat16_t, float> {};
#endif

namespace simd_ops {

template <typename Scalar>
using Tag = hn::ScalableTag<Scalar>;

template <typename Scalar>
using Simd = hn::Vec<Tag<Scalar>>;

template <typename Scalar>
inline constexpr std::size_t lanes = hn::MaxLanes(Tag<Scalar>{});

// Reorders SIMD lanes according to the source index of each output lane.
template <typename Scalar, std::size_t... Indices>
inline Simd<Scalar> permute(const Simd<Scalar>& value, std::index_sequence<Indices...>) {
    static_assert(sizeof...(Indices) == lanes<Scalar>);
    static_assert(((Indices < lanes<Scalar>) && ...));
    using Index = hwy::MakeSigned<Scalar>;
    constexpr std::array<Index, lanes<Scalar>> indices{static_cast<Index>(Indices)...};
    return hn::TableLookupLanes(value, hn::SetTableIndices(Tag<Scalar>{}, indices.data()));
}

// Negates each SIMD lane whose selector is one.
// Flips only the sign bits, preserving signed zero and NaN payloads.
template <typename Scalar, std::size_t... Selectors>
inline Simd<Scalar> negate(const Simd<Scalar>& value, std::index_sequence<Selectors...>) {
    static_assert(sizeof...(Selectors) == lanes<Scalar>);
    static_assert(((Selectors < 2) && ...));
    using U = hwy::MakeUnsigned<Scalar>;
    constexpr U sign = U{1} << (sizeof(U) * 8 - 1);
    constexpr std::array<U, lanes<Scalar>> mask{(Selectors ? sign : U{0})...};
    return hn::Xor(value, hn::BitCast(Tag<Scalar>{}, hn::LoadU(Tag<U>{}, mask.data())));
}

}  // namespace simd_ops

}  // namespace scaluq::internal
#endif
