#include <gtest/gtest.h>

#include "../../src/util/simd_complex.hpp"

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
}  // namespace

#ifdef SCALUQ_HAS_HOST_SIMD

#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

// Highway silently falls back to a narrower target when a CPU feature it expects is missing.
#if defined(KOKKOS_ARCH_AVX512XEON)
static_assert(HWY_MAX_BYTES >= 64);
#elif defined(KOKKOS_ARCH_AVX2)
static_assert(HWY_MAX_BYTES >= 32);
#endif

namespace {
using scaluq::Precision;
using scaluq::internal::Complex;
using scaluq::internal::SimdComplex;
template <Precision P, CoefKind Kind>
using SimdCoef = scaluq::internal::CoefFor<SimdComplex<P>, Kind>;

namespace hn = scaluq::internal::hn;
namespace simd_ops = scaluq::internal::simd_ops;

template <typename Scalar>
using Bits =
    std::conditional_t<sizeof(Scalar) == 2,
                       std::uint16_t,
                       std::conditional_t<sizeof(Scalar) == 4, std::uint32_t, std::uint64_t>>;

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

template <typename Scalar, std::size_t... Indices>
void check_permutation(std::index_sequence<Indices...> permutation) {
    constexpr std::size_t lanes = simd_ops::lanes<Scalar>;
    constexpr std::array<std::size_t, lanes> indices{Indices...};
    const simd_ops::Tag<Scalar> tag;
    const auto values = special_values<Scalar>();
    // Rotate special values for narrow vectors, then use distinct values across all lanes.
    for (std::size_t offset = 0; offset <= values.size(); ++offset) {
        std::array<Scalar, lanes> input, output;
        for (std::size_t i = 0; i < lanes; ++i) {
            input[i] = offset < values.size() ? values[(i + offset) % values.size()]
                                              : static_cast<Scalar>(i) + Scalar{0.25};
        }
        const auto result = simd_ops::permute<Scalar>(hn::LoadU(tag, input.data()), permutation);
        hn::StoreU(result, tag, output.data());
        for (std::size_t i = 0; i < lanes; ++i) {
            EXPECT_EQ(std::bit_cast<Bits<Scalar>>(output[i]),
                      std::bit_cast<Bits<Scalar>>(input[indices[i]]));
        }
    }
}

template <typename Scalar, std::size_t... Selectors>
void check_negation(std::index_sequence<Selectors...> selection) {
    constexpr std::size_t lanes = simd_ops::lanes<Scalar>;
    constexpr std::array<std::size_t, lanes> selectors{Selectors...};
    constexpr auto sign_bit = Bits<Scalar>{1} << (sizeof(Scalar) * 8 - 1);
    const simd_ops::Tag<Scalar> tag;
    const auto values = special_values<Scalar>();
    for (std::size_t offset = 0; offset < values.size(); ++offset) {
        std::array<Scalar, lanes> input, output;
        for (std::size_t i = 0; i < lanes; ++i) input[i] = values[(i + offset) % values.size()];
        const auto result = simd_ops::negate<Scalar>(hn::LoadU(tag, input.data()), selection);
        hn::StoreU(result, tag, output.data());
        for (std::size_t i = 0; i < lanes; ++i) {
            EXPECT_EQ(std::bit_cast<Bits<Scalar>>(output[i]),
                      std::bit_cast<Bits<Scalar>>(input[i]) ^ (selectors[i] ? sign_bit : 0));
        }
    }
}

template <typename Scalar>
class SimdOpsTest : public ::testing::Test {};
using Scalars = ::testing::Types<float, double>;
TYPED_TEST_SUITE(SimdOpsTest, Scalars);

TYPED_TEST(SimdOpsTest, PermutationPreservesBits) {
    constexpr std::size_t lanes = simd_ops::lanes<TypeParam>;
    []<std::size_t... I>(std::index_sequence<I...>) {
        check_permutation<TypeParam>(std::index_sequence<I...>{});
        check_permutation<TypeParam>(std::index_sequence<(lanes - 1 - I)...>{});
        check_permutation<TypeParam>(std::index_sequence<((I + 1) % lanes)...>{});
        check_permutation<TypeParam>(std::index_sequence<(I % 2 % lanes)...>{});
    }(std::make_index_sequence<lanes>{});
}

TYPED_TEST(SimdOpsTest, NegationPreservesSignedZeroAndNaNPayloads) {
    constexpr std::size_t lanes = simd_ops::lanes<TypeParam>;
    []<std::size_t... I>(std::index_sequence<I...>) {
        check_negation<TypeParam>(std::index_sequence<(I * 0)...>{});
        check_negation<TypeParam>(std::index_sequence<(I * 0 + 1)...>{});
        check_negation<TypeParam>(std::index_sequence<(I % 2)...>{});
        check_negation<TypeParam>(std::index_sequence<((I / 2) % 2)...>{});
    }(std::make_index_sequence<lanes>{});
}

template <Precision P>
using Values = std::array<Complex<P>, SimdComplex<P>::complex_lanes>;

template <Precision P>
Complex<P> make_complex(std::size_t index) {
    // Distinguish all lanes and keep eight-term dot products exact in the
    // scalar reference. BF16 sums are bounded by 256 multiples of 1/16.
    constexpr std::size_t period = P == Precision::BF16 ? 8 : 16;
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
SimdComplex<P> load(const Values<P>& values) {
    alignas(HWY_MAX_BYTES) const Values<P> aligned = values;
    return SimdComplex<P>::load_aligned(aligned.data());
}

// Accepts SimdComplex<P> and its ZeroExpression.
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
#ifdef SCALUQ_FLOAT16
    check.template operator()<Precision::F16>();
#endif
#ifdef SCALUQ_BFLOAT16
    check.template operator()<Precision::BF16>();
#endif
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

template <Precision P, CoefKind... Kinds>
void check_dot_row() {
    constexpr auto n = sizeof...(Kinds);
    []<std::size_t... I>(std::index_sequence<I...>) {
        const Kokkos::Array<SimdComplex<P>, n> values{load<P>(make_values<P>(2 * I + 1))...};
        const auto result =
            SimdComplex<P>::dot_row(values, SimdCoef<P, Kinds>::splat(make_complex<P>(I + 4))...);
        if constexpr (((Kinds == CoefKind::Zero) && ...)) {
            static_assert(
                std::is_same_v<decltype(result), const typename SimdComplex<P>::ZeroExpression>);
        }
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

TEST(SimdComplexTest, DotRow) {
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

// Checks operator* and fma for a coefficient that holds lane_coefs[lane] in each complex lane.
template <Precision P, CoefKind Kind>
void check_coef(const SimdCoef<P, Kind>& coef, const Values<P>& lane_coefs) {
    const auto values = make_values<P>(1);
    const auto accumulators = make_values<P>(5);
    Values<P> products, sums;
    for (std::size_t lane = 0; lane < values.size(); ++lane) {
        products[lane] = effective_coef<P, Kind>(lane_coefs[lane]) * values[lane];
        sums[lane] = products[lane] + accumulators[lane];
    }
    const auto value = load<P>(values);
    expect_equal<P>(store<P>(coef * value), products);
    expect_equal<P>(store<P>(coef.fma(value, load<P>(accumulators))), sums);
    expect_equal<P>(store<P>(coef.fma(value, typename SimdComplex<P>::ZeroExpression{})), products);
}

template <Precision P, CoefKind Kind, std::size_t... Bits>
void check_lane_selection() {
    if constexpr ((((std::size_t{1} << Bits) < SimdComplex<P>::complex_lanes) && ...)) {
        Values<P> lane_coefs;
        for (std::size_t lane = 0; lane < lane_coefs.size(); ++lane) {
            std::size_t index = 0, position = 0;
            ((index |= ((lane >> Bits) & 1) << position++), ...);
            lane_coefs[lane] = make_complex<P>(index);
        }
        using Coef = SimdCoef<P, Kind>;
        const auto coef = []<std::size_t... I>(std::index_sequence<I...>) {
            return Coef::template select_complex_lane_bits<Bits...>({make_complex<P>(I)...});
        }(std::make_index_sequence<(std::size_t{1} << sizeof...(Bits))>{});
        check_coef<P, Kind>(coef, lane_coefs);
    }
}

TEST(SimdComplexTest, MultiplyByIPreservesBits) {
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

TEST(SimdComplexTest, SplatCoefficients) {
    for_each_precision_and_kind([]<Precision P, CoefKind Kind>() {
        const auto coef = make_complex<P>(7);
        Values<P> lane_coefs;
        lane_coefs.fill(coef);
        check_coef<P, Kind>(SimdCoef<P, Kind>::splat(coef), lane_coefs);
    });
}

TEST(SimdComplexTest, LaneSelectedCoefficients) {
    for_each_precision_and_kind([]<Precision P, CoefKind Kind>() {
        constexpr auto lanes = SimdComplex<P>::complex_lanes;
        for (std::size_t mask = 1; mask < lanes; ++mask) {
            scaluq::internal::dispatch_inlane_targets<std::countr_zero(lanes), lanes>(
                mask, [&]<std::size_t... I>(std::index_sequence<I...>) {
                    EXPECT_EQ(mask, (0ULL | ... | (1ULL << I)));
                    if constexpr (sizeof...(I) != 0) check_lane_selection<P, Kind, I...>();
                });
        }
    });
}

#ifdef SCALUQ_FLOAT16
static_assert(SimdComplex<Precision::F16>::complex_lanes ==
              HWY_MAX_BYTES / (HWY_HAVE_FLOAT16 ? 4 : 8));
#endif
#ifdef SCALUQ_BFLOAT16
static_assert(SimdComplex<Precision::BF16>::complex_lanes == HWY_MAX_BYTES / 8);

TEST(SimdComplexTest, BFloat16Conversion) {
    constexpr auto p = Precision::BF16;
    using Packet = SimdComplex<p>;
    // Both components lie halfway between BF16 values after the addition.
    // The real part rounds toward zero and the imaginary part away from zero.
    Values<p> base, delta, expected;
    base.fill(Complex<p>(1, -1 - 1. / 128));
    delta.fill(Complex<p>(1. / 256, -1. / 256));
    expected.fill(Complex<p>(1, -1 - 2. / 128));
    expect_equal<p>(store<p>(load<p>(base) + load<p>(delta)), expected);

    // Exercise the same promotion through a scalar coefficient with an exponent
    // outside the binary16 range.
    Values<p> input;
    input.fill(Complex<p>(0x1p-32, 0x1p-32));
    const auto coef = Packet::Coef::splat(Complex<p>(0x1p32, -0x1p32));
    expected.fill(Complex<p>(2, 0));
    expect_equal<p>(store<p>(coef * load<p>(input)), expected);
}
#endif

TEST(SimdComplexTest, PromotedHalfRoundsOnlyOnStore) {
    for_each_precision([]<Precision P>() {
        if constexpr (P == Precision::BF16 || (P == Precision::F16 && !HWY_HAVE_FLOAT16)) {
            using Packet = SimdComplex<P>;
            Values<P> large, small;
            large.fill(Complex<P>(2048, -2048));
            small.fill(Complex<P>(1, -1));
            const auto sum = load<P>(large) + load<P>(small);
            const auto minus_one = Packet::RCoef::splat(Complex<P>(-1));
            expect_equal<P>(store<P>(minus_one.fma(load<P>(large), sum)), small);
        }
    });
}

TEST(SimdComplexTest, DispatchFourBits) {
    for (std::size_t mask = 0; mask < 16; ++mask) {
        std::size_t remaining = mask;
        scaluq::internal::dispatch_inlane_targets<4, 16>(
            mask, [&]<std::size_t... I>(std::index_sequence<I...>) {
                for (auto bit : std::array<std::size_t, sizeof...(I)>{I...}) {
                    EXPECT_EQ(bit, static_cast<std::size_t>(std::countr_zero(remaining)));
                    remaining &= remaining - 1;
                }
            });
        EXPECT_EQ(remaining, 0u);
    }
}

TEST(SimdComplexTest, TwoPacketCancellation) {
    // F32 cancels the large terms within the first complex product. The
    // other precisions cancel across columns before the final shuffle.
    // In F32 and both half formats, adding 1 to scale^2 first would lose it.
    for_each_precision([]<Precision P>() {
        using Packet = SimdComplex<P>;
        using C = Complex<P>;
        constexpr double scale = P == Precision::F16 && HWY_HAVE_FLOAT16 ? 64 : 4096;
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
        expect_equal<P>(store<P>(prepared.template dot<0>(v)), expected);
    });
}

TEST(SimdComplexTest, GeneralTwoPacketMatrix) {
    using Rows = scaluq::internal::MatrixRows<2>;
    for_each_precision([]<Precision P>() {
        using Packet = SimdComplex<P>;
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
        expect_equal<P>(store<P>(prepared.template dot<0>(v)), first);
        expect_equal<P>(store<P>(prepared.template dot<1>(v)), second);
    });
}

TEST(SimdComplexTest, PreparedMatrix) {
    using Rows = scaluq::internal::MatrixRows<2, One, Imag, Real, Zero>;
    for_each_precision([]<Precision P>() {
        using Packet = SimdComplex<P>;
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
        expect_equal<P>(store<P>(prepared.template dot<0>(v)), first);
        expect_equal<P>(store<P>(prepared.template dot<1>(v)), second);
        if constexpr (Packet::complex_lanes >= 2) {
            const auto packed = Rows::template prepare<Packet, 0>(matrix);
            Values<P> expected;
            for (std::size_t i = 0; i < a.size(); ++i) {
                expected[i] = (i & 1) ? matrix[1][0] * b[i] : first[i];
            }
            expect_equal<P>(store<P>(packed.template dot<0>(v)), expected);
        }
    });
}

TEST(SimdComplexTest, XorPermutations) {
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
            (check.template operator()<I + 1>(), ...);
        }(std::make_index_sequence<SimdComplex<P>::complex_lanes - 1>{});
    });
}
}  // namespace
#endif
