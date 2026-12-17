#include <gtest/gtest.h>

#include "../../src/util/simd_complex.hpp"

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
using scaluq::internal::CoefKind;
using scaluq::internal::Complex;
using scaluq::internal::SimdCoef;
using scaluq::internal::SimdComplex;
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

// The SimdComplex tests compare against Complex. All operands are small multiples of 1/4, so every
// result is exact whether or not the target fuses multiply-add.
template <Precision P>
using Values = std::array<Complex<P>, SimdComplex<P>::complex_lanes>;

template <Precision P>
Complex<P> make_complex(std::size_t index) {
    const double value = static_cast<double>(index);
    return Complex<P>(0.5 * value - 1.25, 0.75 - 0.25 * value);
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
        EXPECT_EQ(actual[lane].real(), expected[lane].real()) << "lane=" << lane;
        EXPECT_EQ(actual[lane].imag(), expected[lane].imag()) << "lane=" << lane;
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
    using enum CoefKind;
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
            return Coef::template select_complex_lane_bits<Bits...>(make_complex<P>(I)...);
        }(std::make_index_sequence<(std::size_t{1} << sizeof...(Bits))>{});
        check_coef<P, Kind>(coef, lane_coefs);
        if constexpr (sizeof...(Bits) == 1) {
            check_coef<P, Kind>(Coef::template select_complex_lane_bit<Bits...>(make_complex<P>(0),
                                                                                make_complex<P>(1)),
                                lane_coefs);
        }
    }
}

TEST(SimdComplexTest, MultiplyByIPreservesBits) {
    for_each_precision([]<Precision P>() {
        using Scalar = std::conditional_t<P == Precision::F64, double, float>;
        constexpr auto sign_bit = Bits<Scalar>{1} << (sizeof(Scalar) * 8 - 1);
        const auto special = special_values<Scalar>();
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
        check_lane_selection<P, Kind, 0>();
        check_lane_selection<P, Kind, 1>();
        check_lane_selection<P, Kind, 2>();
        check_lane_selection<P, Kind, 0, 1>();
        check_lane_selection<P, Kind, 0, 2>();
        check_lane_selection<P, Kind, 1, 2>();
        check_lane_selection<P, Kind, 0, 1, 2>();
    });
}

TEST(SimdComplexTest, XorPermutations) {
    for_each_precision([]<Precision P>() {
        const auto values = make_values<P>(0);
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
