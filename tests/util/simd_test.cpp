#include <gtest/gtest.h>

#include "../../src/gate/matrix_ops.hpp"

namespace {
using scaluq::internal::CoefKind;
using scaluq::internal::common_coef_kind;

using enum CoefKind;
static_assert(common_coef_kind(Zero, Zero) == Zero);
static_assert(common_coef_kind(One, One, One, One) == One);
static_assert(common_coef_kind(Zero, One, Real, Zero) == Real);
static_assert(common_coef_kind(Zero, Imag, Zero, Imag, Imag, Zero, Zero, Zero) == Imag);
// clang-format off
static_assert(common_coef_kind(Zero, Zero, Zero, Imag, Zero, Zero, Zero, Zero,
                               Zero, Zero, Zero, Zero, Zero, Zero, Zero, One) == General);
// clang-format on
static_assert(common_coef_kind(General, Zero) == General);

template <scaluq::Precision P>
void check_scalar_packet() {
    using namespace scaluq::internal;
    using C = Complex<P>;
    using Packet = ScalarPacket<P>;
    using Rows = MatrixRows<2, One, Zero, Imag, Real>;
    C x(2, -3), y(1, 4);
    Packet::swap_aligned(&x, &y);
    const Kokkos::Array<Packet, 2> v{Packet::load_aligned(&x), Packet::load_aligned(&y)};
    const Kokkos::Array<Kokkos::Array<C, 2>, 2> m{{{C(1, 0), C(0, 0)}, {C(0, 2), C(-1, 0)}}};
    const auto rows = Rows::template prepare<Packet>(m);
    rows.template dot<0>(v, std::make_index_sequence<2>{}).store_aligned(&x);
    rows.template dot<1>(v, std::make_index_sequence<2>{}).store_aligned(&y);
    EXPECT_EQ(double(x.real()), 1);
    EXPECT_EQ(double(x.imag()), 4);
    EXPECT_EQ(double(y.real()), -10);
    EXPECT_EQ(double(y.imag()), 5);
}

TEST(ScalarPacket, MixedCoefficients) {
#ifdef SCALUQ_FLOAT64
    check_scalar_packet<scaluq::Precision::F64>();
#endif
#ifdef SCALUQ_FLOAT32
    check_scalar_packet<scaluq::Precision::F32>();
#endif
#ifdef SCALUQ_FLOAT16
    check_scalar_packet<scaluq::Precision::F16>();
#endif
#ifdef SCALUQ_BFLOAT16
    check_scalar_packet<scaluq::Precision::BF16>();
#endif
}
}  // namespace

// Highway silently falls back to a narrower target when a CPU feature it expects is missing.
// Check outside SCALUQ_HAS_HOST_SIMD so an unexpected scalar fallback fails the build on CI.
#if !defined(SCALUQ_STATIC_ANALYSIS) && !defined(SCALUQ_USE_DEVICE) && !defined(__CUDACC__) && \
    !defined(__HIP__) && !defined(SYCL_LANGUAGE_VERSION)
#if defined(KOKKOS_ARCH_AVX512XEON)
#ifndef SCALUQ_HAS_HOST_SIMD
#error "Expected SCALUQ_HAS_HOST_SIMD on AVX-512 host builds"
#endif
static_assert(HWY_MAX_BYTES >= 64);
#elif defined(KOKKOS_ARCH_AVX2)
#ifndef SCALUQ_HAS_HOST_SIMD
#error "Expected SCALUQ_HAS_HOST_SIMD on AVX2 host builds"
#endif
static_assert(HWY_MAX_BYTES >= 32);
#endif
#endif

#ifdef SCALUQ_HAS_HOST_SIMD

#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>

namespace {
using scaluq::Precision;
using scaluq::internal::Complex;
using scaluq::internal::SimdPacket;
namespace hn = scaluq::internal::hn;
namespace simd_ops = scaluq::internal::simd_ops;

template <typename Scalar>
using Bits = std::conditional_t<sizeof(Scalar) == 4, std::uint32_t, std::uint64_t>;

template <typename Scalar>
auto special_values() {
    const auto nan = std::bit_cast<Scalar>(
        std::bit_cast<Bits<Scalar>>(std::numeric_limits<Scalar>::quiet_NaN()) |
        Bits<Scalar>{0x123});
    return std::array<Scalar, 8>{Scalar{0},
                                 -Scalar{0},
                                 Scalar{1.25},
                                 Scalar{-2.5},
                                 std::numeric_limits<Scalar>::infinity(),
                                 -std::numeric_limits<Scalar>::infinity(),
                                 nan,
                                 -nan};
}

template <typename Scalar>
class SimdOpsTest : public ::testing::Test {};
using Scalars = ::testing::Types<float, double>;
TYPED_TEST_SUITE(SimdOpsTest, Scalars);

TYPED_TEST(SimdOpsTest, NegatingEvenLanesPreservesSignedZeroAndNaNPayloads) {
    using Scalar = TypeParam;
    constexpr std::size_t lanes = simd_ops::lanes<Scalar>;
    constexpr auto sign_bit = Bits<Scalar>{1} << (sizeof(Scalar) * 8 - 1);
    const simd_ops::Tag<Scalar> tag;
    const auto values = special_values<Scalar>();
    for (std::size_t offset = 0; offset < values.size(); ++offset) {
        std::array<Scalar, lanes> input, output;
        for (std::size_t i = 0; i < lanes; ++i) input[i] = values[(i + offset) % values.size()];
        const auto result = simd_ops::negate_even_lanes<Scalar>(hn::LoadU(tag, input.data()));
        hn::StoreU(result, tag, output.data());
        for (std::size_t i = 0; i < lanes; ++i) {
            EXPECT_EQ(std::bit_cast<Bits<Scalar>>(output[i]),
                      std::bit_cast<Bits<Scalar>>(input[i]) ^ (i % 2 == 0 ? sign_bit : 0));
        }
    }
}

template <Precision P>
using Values = std::array<Complex<P>, SimdPacket<P>::complex_lanes>;

template <Precision P>
Complex<P> make_complex(std::size_t index) {
    // Distinguish all lanes and keep eight-term dot products exact in the
    // scalar reference.
    constexpr std::size_t period = 16;
    constexpr double bound = period / 8.;
    return Complex<P>(0.25 * (index % period) - bound, bound - 0.25 * ((3 * index + 1) % period));
}

template <Precision P>
Values<P> make_values(std::size_t first) {
    Values<P> values;
    for (std::size_t lane = 0; lane < values.size(); ++lane) {
        values[lane] = make_complex<P>(first + lane);
    }
    return values;
}

template <Precision P>
SimdPacket<P> load(const Values<P>& values) {
    alignas(HWY_MAX_BYTES) const Values<P> aligned = values;
    return SimdPacket<P>::load_aligned(aligned.data());
}

template <Precision P, typename Value>
Values<P> store(const Value& value) {
    alignas(HWY_MAX_BYTES) Values<P> aligned;
    value.store_aligned(aligned.data());
    return aligned;
}

template <Precision P>
void expect_equal(const Values<P>& actual, const Values<P>& expected) {
    for (std::size_t lane = 0; lane < actual.size(); ++lane) {
        EXPECT_EQ(static_cast<double>(actual[lane].real()),
                  static_cast<double>(expected[lane].real()))
            << "lane=" << lane;
        EXPECT_EQ(static_cast<double>(actual[lane].imag()),
                  static_cast<double>(expected[lane].imag()))
            << "lane=" << lane;
    }
}

template <typename Check>
void for_each_precision([[maybe_unused]] Check check) {
#ifdef SCALUQ_FLOAT32
    check.template operator()<Precision::F32>();
#endif
#ifdef SCALUQ_FLOAT64
    check.template operator()<Precision::F64>();
#endif
}

template <typename Check>
void for_each_precision_and_kind(Check check) {
    for_each_precision([&]<Precision P>() {
        check.template operator()<P, CoefKind::General>();
        check.template operator()<P, CoefKind::Real>();
        check.template operator()<P, CoefKind::Imag>();
        check.template operator()<P, CoefKind::Zero>();
        check.template operator()<P, CoefKind::One>();
    });
}

// The value by which a coefficient of the given kind multiplies.
template <Precision P, CoefKind Kind>
Complex<P> effective_coef(const Complex<P>& coef) {
    if constexpr (Kind == CoefKind::General) return coef;
    if constexpr (Kind == CoefKind::Real) return Complex<P>(coef.real(), 0);
    if constexpr (Kind == CoefKind::Imag) return Complex<P>(0, coef.imag());
    if constexpr (Kind == CoefKind::Zero) return Complex<P>(0, 0);
    if constexpr (Kind == CoefKind::One) return Complex<P>(1, 0);
}

template <typename Tuple>
struct TestRow {
    Tuple entries;
    template <std::size_t I>
    const auto& get() const {
        return std::get<I>(entries);
    }
};

template <Precision P, std::uint64_t Mask, CoefKind... Kinds>
auto dot_row(
    const Kokkos::Array<SimdPacket<P>, sizeof...(Kinds)>& values,
    const scaluq::internal::Coefficient<Kinds, typename SimdPacket<P>::Component>&... coefs) {
    return scaluq::internal::MatrixDot<SimdPacket<P>>::template dot_row<0, Mask, Kinds...>(
        values, TestRow{std::tie(coefs...)});
}

template <Precision P, CoefKind... Kinds>
void check_dot_row() {
    constexpr auto n = sizeof...(Kinds);
    []<std::size_t... I>(std::index_sequence<I...>) {
        const Kokkos::Array<SimdPacket<P>, n> values{load<P>(make_values<P>(2 * I + 1))...};
        const auto result = dot_row<P, 0>(
            values, SimdPacket<P>::template coefficient<Kinds, 0>(make_complex<P>(I + 4))...);
        const std::array coefs{effective_coef<P, Kinds>(make_complex<P>(I + 4))...};
        Values<P> expected{};
        for (std::size_t lane = 0; lane < expected.size(); ++lane) {
            for (std::size_t i = 0; i < n; ++i) {
                expected[lane] += coefs[i] * make_complex<P>(2 * i + 1 + lane);
            }
        }
        expect_equal<P>(store<P>(result), expected);
    }(std::make_index_sequence<n>{});
}

TEST(SimdPacketTest, SwapAndAccumulate) {
    for_each_precision([]<Precision P>() {
        using Packet = SimdPacket<P>;
        const auto a = make_values<P>(1);
        const auto b = make_values<P>(5);
        alignas(HWY_MAX_BYTES) auto left = a;
        alignas(HWY_MAX_BYTES) auto right = b;
        Packet::swap_aligned(left.data(), right.data());
        expect_equal<P>(left, b);
        expect_equal<P>(right, a);

        const auto c = make_complex<P>(3);
        const auto coef = Packet::template coefficient<General, 0>(c);
        typename Packet::DotAcc acc;
        acc.fma(coef, load<P>(a));
        acc.fma(coef, load<P>(b));
        Values<P> expected;
        for (std::size_t i = 0; i < a.size(); ++i) {
            expected[i] = c * a[i] + c * b[i] + a[i];
        }
        expect_equal<P>(store<P>(acc.finish() + load<P>(a)), expected);
    });
}

TEST(SimdPacketTest, DotRow) {
    for_each_precision([]<Precision P>() {
        check_dot_row<P, Zero, Zero>();
        check_dot_row<P, Zero, One>();
        check_dot_row<P, One, Zero>();
        check_dot_row<P, Zero, Imag>();
        check_dot_row<P, Imag, Zero>();
        check_dot_row<P, Real, Real>();
        check_dot_row<P, Real, Imag>();
        check_dot_row<P, Imag, Real>();
        check_dot_row<P, One, General>();
        check_dot_row<P, General, General>();
        check_dot_row<P, Zero, Zero, Zero, Zero>();
        check_dot_row<P, Zero, One, Real, One>();
        check_dot_row<P, Imag, Zero, Imag, Zero>();
        check_dot_row<P, Zero, Imag, One, Real>();
        check_dot_row<P, General, General, General, General>();
        check_dot_row<P, Zero, One, Imag, General, Real, Zero, General, One>();
        check_dot_row<P, General, General, General, General, General, General, General, General>();
    });
}

template <Precision P, CoefKind Kind, std::uint64_t Mask>
void check_lane_selection() {
    using Packet = SimdPacket<P>;
    constexpr auto count = 1ULL << std::popcount(Mask);
    std::array<Complex<P>, count> entries;
    for (std::size_t i = 0; i < count; ++i) entries[i] = make_complex<P>(i + 7);
    const auto coef = [&]<std::size_t... I>(std::index_sequence<I...>) {
        return Packet::template coefficient<Kind, Mask>(entries[I]...);
    }(std::make_index_sequence<count>{});
    const auto values = make_values<P>(1);
    const auto accumulators = make_values<P>(5);
    Values<P> products, sums;
    for (std::size_t lane = 0; lane < values.size(); ++lane) {
        std::size_t index = 0;
        for (std::size_t bit = values.size() / 2; bit; bit >>= 1)
            if (Mask & bit) index = 2 * index + ((lane & bit) != 0);
        products[lane] = effective_coef<P, Kind>(entries[index]) * values[lane];
        sums[lane] = products[lane] + accumulators[lane];
    }
    const auto v = load<P>(values);
    const auto one = Packet::template coefficient<One, 0>(Complex<P>(1));
    expect_equal<P>(store<P>(dot_row<P, Mask>({v}, coef)), products);
    expect_equal<P>(store<P>(dot_row<P, Mask>({v, load<P>(accumulators)}, coef, one)), sums);
}

TEST(SimdPacketTest, MultiplyByIPreservesBits) {
    for_each_precision([]<Precision P>() {
        using Scalar = scaluq::internal::Float<P>;
        constexpr auto sign_bit = Bits<Scalar>{1} << (sizeof(Scalar) * 8 - 1);
        const auto special =
            special_values<std::conditional_t<P == Precision::F64, double, float>>();
        for (std::size_t offset = 0; offset < special.size(); ++offset) {
            Values<P> values;
            for (std::size_t lane = 0; lane < values.size(); ++lane) {
                values[lane] = Complex<P>(special[(2 * lane + offset) % special.size()],
                                          special[(2 * lane + 1 + offset) % special.size()]);
            }
            const auto actual = store<P>(load<P>(values).multiply_by_i());
            for (std::size_t lane = 0; lane < values.size(); ++lane) {
                EXPECT_EQ(std::bit_cast<Bits<Scalar>>(actual[lane].real()),
                          std::bit_cast<Bits<Scalar>>(values[lane].imag()) ^ sign_bit);
                EXPECT_EQ(std::bit_cast<Bits<Scalar>>(actual[lane].imag()),
                          std::bit_cast<Bits<Scalar>>(values[lane].real()));
            }
        }
    });
}

TEST(SimdPacketTest, SplatCoefficients) {
    for_each_precision_and_kind(
        []<Precision P, CoefKind Kind>() { check_lane_selection<P, Kind, 0>(); });
}

TEST(SimdPacketTest, LaneSelectedCoefficients) {
    for_each_precision_and_kind([]<Precision P, CoefKind Kind>() {
        constexpr auto lanes = SimdPacket<P>::complex_lanes;
        for (std::size_t mask = 1; mask < lanes; ++mask) {
            scaluq::internal::dispatch_inlane_targets<std::countr_zero(lanes), lanes>(
                mask, [&]<std::uint64_t M>() {
                    EXPECT_EQ(mask, M);
                    check_lane_selection<P, Kind, M>();
                });
        }
    });
}

TEST(SimdPacketTest, TwoPacketCancellation) {
    // F32 cancels the large terms within the first complex product.
    // F64 cancels across columns before the final shuffle.
    // In F32, adding 1 to scale^2 first would lose it.
    for_each_precision([]<Precision P>() {
        using Packet = SimdPacket<P>;
        using C = Complex<P>;
        constexpr double scale = 4096;
        const C coef(scale, scale);
        const C matrix[2][2]{{coef, coef}, {coef, coef}};
        const auto prepared = scaluq::internal::MatrixRows<2>::prepare<Packet>(matrix);
        Values<P> a, b, expected;
        if constexpr (P == Precision::F32) {
            a.fill(C(scale, scale));
            b.fill(C(1 / scale, 0));
            expected.fill(C(1, 2 * scale * scale));
        } else {
            a.fill(C(1 / scale, -scale));
            b.fill(C(0, scale));
            expected.fill(C(1, 1));
        }
        const Kokkos::Array<Packet, 2> v{load<P>(a), load<P>(b)};
        expect_equal<P>(store<P>(prepared.template dot<0>(v, std::index_sequence<0, 1>{})),
                        expected);
    });
}

TEST(SimdPacketTest, GeneralTwoPacketMatrix) {
    using Rows = scaluq::internal::MatrixRows<2>;
    for_each_precision([]<Precision P>() {
        using Packet = SimdPacket<P>;
        using C = Complex<P>;
        const C matrix[2][2]{{C(1, -0.5), C(-0.25, 0.5)}, {C(-0.5, 1), C(0.5, 0.25)}};
        const auto a = make_values<P>(1);
        const auto b = make_values<P>(3);
        const Kokkos::Array<Packet, 2> v{load<P>(a), load<P>(b)};
        const auto prepared = Rows::template prepare<Packet>(matrix);
        Values<P> first, second;
        for (std::size_t i = 0; i < a.size(); ++i) {
            first[i] = matrix[0][0] * a[i] + matrix[0][1] * b[i];
            second[i] = matrix[1][0] * a[i] + matrix[1][1] * b[i];
        }
        expect_equal<P>(store<P>(prepared.template dot<0>(v, std::index_sequence<0, 1>{})), first);
        expect_equal<P>(store<P>(prepared.template dot<1>(v, std::index_sequence<0, 1>{})), second);
    });
}

TEST(SimdPacketTest, PreparedMatrix) {
    using Rows = scaluq::internal::MatrixRows<2, One, Imag, Real, Zero>;
    for_each_precision([]<Precision P>() {
        using Packet = SimdPacket<P>;
        using C = Complex<P>;
        const C matrix[2][2]{{C(1), C(0, 0.5)}, {C(-2), C(0)}};
        const auto a = make_values<P>(1);
        const auto b = make_values<P>(3);
        const Kokkos::Array<Packet, 2> v{load<P>(a), load<P>(b)};
        const auto prepared = Rows::template prepare<Packet>(matrix);
        Values<P> first, second;
        for (std::size_t i = 0; i < a.size(); ++i) {
            first[i] = a[i] + matrix[0][1] * b[i];
            second[i] = matrix[1][0] * a[i];
        }
        expect_equal<P>(store<P>(prepared.template dot<0>(v, std::index_sequence<0, 1>{})), first);
        expect_equal<P>(store<P>(prepared.template dot<1>(v, std::index_sequence<0, 1>{})), second);
        if constexpr (Packet::complex_lanes >= 2) {
            const auto packed = Rows::template prepare<Packet, 1>(matrix);
            Values<P> expected;
            for (std::size_t i = 0; i < a.size(); ++i) {
                expected[i] = (i & 1) ? matrix[1][0] * b[i] : first[i];
            }
            expect_equal<P>(store<P>(packed.template dot<0>(v, std::index_sequence<0, 1>{})),
                            expected);
        }
    });
}

TEST(SimdPacketTest, XorPermutations) {
    for_each_precision([]<Precision P>() {
        Values<P> values;
        for (std::size_t i = 0; i < values.size(); ++i) values[i] = Complex<P>(i, i + 1);
        const auto check = [&]<std::size_t Mask>() {
            Values<P> expected;
            for (std::size_t lane = 0; lane < values.size(); ++lane) {
                expected[lane] = values[lane ^ Mask];
            }
            expect_equal<P>(store<P>(load<P>(values).template permute_complex_lanes_xor<Mask>()),
                            expected);
        };
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            (check.template operator()<I>(), ...);
        }(std::make_index_sequence<SimdPacket<P>::complex_lanes>{});
    });
}
}  // namespace
#endif
