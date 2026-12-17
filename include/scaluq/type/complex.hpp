#pragma once

#include <Kokkos_Core.hpp>
#include <complex>
#include <cstddef>
#include <type_traits>

#include "floating_point.hpp"

namespace scaluq::internal {
enum class CoefKind { General, Real, Imag, Zero, One };

template <typename... Kinds>
constexpr CoefKind common_coef_kind(Kinds... kinds) {
    static_assert(sizeof...(Kinds) > 0);
    static_assert((std::is_same_v<Kinds, CoefKind> && ...));
    using enum CoefKind;
    if (((kinds == Zero) && ...)) return Zero;
    if (((kinds == One) && ...)) return One;
    if ((((kinds == Real) || (kinds == Zero) || (kinds == One)) && ...)) return Real;
    if ((((kinds == Imag) || (kinds == Zero)) && ...)) return Imag;
    return General;
}

template <Precision Prec>
class Complex {
    using FloatType = Float<Prec>;

public:
    static constexpr std::size_t complex_lanes = 1;
    KOKKOS_INLINE_FUNCTION static Complex load_aligned(const Complex* ptr) { return *ptr; }
    KOKKOS_INLINE_FUNCTION void store_aligned(Complex* ptr) const { *ptr = *this; }

    class ZeroExpression {
    public:
        KOKKOS_INLINE_FUNCTION void store_aligned(Complex* ptr) const { *ptr = Complex{}; }
        KOKKOS_INLINE_FUNCTION operator Complex() const { return Complex{}; }
    };

    class Coef {
        friend class Complex;
        FloatType _real, _imag;

        KOKKOS_INLINE_FUNCTION Coef(FloatType real, FloatType imag) : _real(real), _imag(imag) {}

    public:
        KOKKOS_INLINE_FUNCTION static Coef splat(const Complex& coef) {
            return Coef(coef.real(), coef.imag());
        }
        KOKKOS_INLINE_FUNCTION Complex operator*(const Complex& value) const {
            return Complex(_real * value.real() - _imag * value.imag(),
                           _real * value.imag() + _imag * value.real());
        }
        KOKKOS_INLINE_FUNCTION Complex fma(const Complex& value, const Complex& accumulator) const {
            return accumulator + *this * value;
        }
        KOKKOS_INLINE_FUNCTION Complex fma(const Complex& value, ZeroExpression) const {
            return *this * value;
        }
    };

    class RCoef {
        FloatType _value;
        KOKKOS_INLINE_FUNCTION explicit RCoef(FloatType value) : _value(value) {}

    public:
        KOKKOS_INLINE_FUNCTION static RCoef splat(const Complex& coef) {
            return RCoef(coef.real());
        }
        KOKKOS_INLINE_FUNCTION Complex operator*(const Complex& value) const {
            return Complex(_value * value.real(), _value * value.imag());
        }
        KOKKOS_INLINE_FUNCTION Complex fma(const Complex& value, const Complex& accumulator) const {
            return accumulator + *this * value;
        }
        KOKKOS_INLINE_FUNCTION Complex fma(const Complex& value, ZeroExpression) const {
            return *this * value;
        }
    };

    class ICoef {
        FloatType _value;
        KOKKOS_INLINE_FUNCTION explicit ICoef(FloatType value) : _value(value) {}

    public:
        KOKKOS_INLINE_FUNCTION static ICoef splat(const Complex& coef) {
            return ICoef(coef.imag());
        }
        KOKKOS_INLINE_FUNCTION Complex operator*(const Complex& value) const {
            return Complex(-_value * value.imag(), _value * value.real());
        }
        KOKKOS_INLINE_FUNCTION Complex fma(const Complex& value, const Complex& accumulator) const {
            return accumulator + *this * value;
        }
        KOKKOS_INLINE_FUNCTION Complex fma(const Complex& value, ZeroExpression) const {
            return *this * value;
        }
    };

    class ZeroCoef {
    public:
        KOKKOS_INLINE_FUNCTION static ZeroCoef splat(const Complex&) { return {}; }
        KOKKOS_INLINE_FUNCTION ZeroExpression operator*(const Complex&) const { return {}; }
        KOKKOS_INLINE_FUNCTION Complex fma(const Complex&, const Complex& accumulator) const {
            return accumulator;
        }
        KOKKOS_INLINE_FUNCTION ZeroExpression fma(const Complex&, ZeroExpression) const {
            return {};
        }
    };

    class OneCoef {
    public:
        KOKKOS_INLINE_FUNCTION static OneCoef splat(const Complex&) { return {}; }
        KOKKOS_INLINE_FUNCTION Complex operator*(const Complex& value) const { return value; }
        KOKKOS_INLINE_FUNCTION Complex fma(const Complex& value, const Complex& accumulator) const {
            return accumulator + *this * value;
        }
        KOKKOS_INLINE_FUNCTION Complex fma(const Complex& value, ZeroExpression) const {
            return *this * value;
        }
    };

    // Keep the scalar reduction balanced, including on device backends.
    KOKKOS_FORCEINLINE_FUNCTION static auto dot_row(const Kokkos::Array<Complex, 2>& v,
                                                    const auto& a,
                                                    const auto& b) {
        return b.fma(v[1], a * v[0]);
    }
    KOKKOS_FORCEINLINE_FUNCTION static auto dot_row(const Kokkos::Array<Complex, 4>& v,
                                                    const auto& a,
                                                    const auto& b,
                                                    const auto& c,
                                                    const auto& d) {
        return b.fma(v[1], a * v[0]) + d.fma(v[3], c * v[2]);
    }
    // Split general rows as in the SIMD kernel. This keeps the real and imaginary
    // components together for vectorization and avoids out-of-line Coef::fma calls
    // in GCC's unrolled 8x8 kernel. Keep half-precision products in their original order.
    KOKKOS_FORCEINLINE_FUNCTION static Complex dot_row(const Kokkos::Array<Complex, 8>& v,
                                                       const Coef& a,
                                                       const Coef& b,
                                                       const Coef& c,
                                                       const Coef& d,
                                                       const Coef& e,
                                                       const Coef& f,
                                                       const Coef& g,
                                                       const Coef& h)
        requires(Prec == Precision::F64 || Prec == Precision::F32)
    {
        const auto re = ((a._real * v[0] + b._real * v[1]) + (c._real * v[2] + d._real * v[3])) +
                        ((e._real * v[4] + f._real * v[5]) + (g._real * v[6] + h._real * v[7]));
        const auto im = ((a._imag * v[0] + b._imag * v[1]) + (c._imag * v[2] + d._imag * v[3])) +
                        ((e._imag * v[4] + f._imag * v[5]) + (g._imag * v[6] + h._imag * v[7]));
        return Complex(re.real() - im.imag(), re.imag() + im.real());
    }

    KOKKOS_FORCEINLINE_FUNCTION static auto dot_row(const Kokkos::Array<Complex, 8>& v,
                                                    const auto& a,
                                                    const auto& b,
                                                    const auto& c,
                                                    const auto& d,
                                                    const auto& e,
                                                    const auto& f,
                                                    const auto& g,
                                                    const auto& h) {
        return (b.fma(v[1], a * v[0]) + d.fma(v[3], c * v[2])) +
               (f.fma(v[5], e * v[4]) + h.fma(v[7], g * v[6]));
    }

    KOKKOS_INLINE_FUNCTION Complex() : _real{0}, _imag{0} {}
    KOKKOS_INLINE_FUNCTION Complex(ZeroExpression) : Complex() {}
    template <typename Scalar>
    KOKKOS_INLINE_FUNCTION Complex(Scalar real) : _real(static_cast<FloatType>(real)), _imag{0} {}
    template <typename Scalar1, typename Scalar2>
    KOKKOS_INLINE_FUNCTION Complex(Scalar1 real, Scalar2 imag)
        : _real(static_cast<FloatType>(real)), _imag(static_cast<FloatType>(imag)) {}
    KOKKOS_INLINE_FUNCTION Complex(const std::complex<double>& c)
        : _real(static_cast<FloatType>(c.real())), _imag(static_cast<FloatType>(c.imag())) {}

    KOKKOS_INLINE_FUNCTION Complex& operator=(const std::complex<double>& c) {
        _real = static_cast<FloatType>(c.real());
        _imag = static_cast<FloatType>(c.imag());
        return *this;
    }
    template <typename Scalar>
    KOKKOS_INLINE_FUNCTION Complex& operator=(Scalar real) {
        _real = static_cast<FloatType>(real);
        _imag = FloatType{0.0f};
        return *this;
    }

    KOKKOS_INLINE_FUNCTION operator std::complex<double>() const {
        return std::complex(static_cast<double>(_real), static_cast<double>(_imag));
    }

    KOKKOS_INLINE_FUNCTION const FloatType& real() const { return _real; };
    KOKKOS_INLINE_FUNCTION FloatType& real() { return _real; };
    KOKKOS_INLINE_FUNCTION const FloatType& imag() const { return _imag; };
    KOKKOS_INLINE_FUNCTION FloatType& imag() { return _imag; };

    KOKKOS_INLINE_FUNCTION Complex operator+() const { return *this; }
    KOKKOS_INLINE_FUNCTION Complex operator-() const { return Complex(-_real, -_imag); }

    KOKKOS_INLINE_FUNCTION Complex& operator+=(const Complex& rhs) {
        _real += rhs._real;
        _imag += rhs._imag;
        return *this;
    }
    KOKKOS_INLINE_FUNCTION Complex operator+(const Complex& rhs) const {
        return Complex(*this) += rhs;
    }
    KOKKOS_INLINE_FUNCTION friend Complex operator+(ZeroExpression, const Complex& rhs) {
        return rhs;
    }
    KOKKOS_INLINE_FUNCTION friend Complex operator+(const Complex& lhs, ZeroExpression) {
        return lhs;
    }
    KOKKOS_INLINE_FUNCTION friend ZeroExpression operator+(ZeroExpression, ZeroExpression) {
        return {};
    }
    KOKKOS_INLINE_FUNCTION Complex& operator-=(const Complex& rhs) {
        _real -= rhs._real;
        _imag -= rhs._imag;
        return *this;
    }
    KOKKOS_INLINE_FUNCTION Complex operator-(const Complex& rhs) const {
        return Complex(*this) -= rhs;
    }
    KOKKOS_INLINE_FUNCTION Complex operator*(const Complex& rhs) const {
        return Complex(_real * rhs._real - _imag * rhs._imag,
                       _real * rhs._imag + _imag * rhs._real);
    }
    KOKKOS_INLINE_FUNCTION Complex& operator*=(const Complex& rhs) { return *this = *this * rhs; }
    KOKKOS_INLINE_FUNCTION Complex& operator*=(const std::complex<double>& rhs) {
        return *this *= Complex(rhs);
    }
    KOKKOS_INLINE_FUNCTION Complex operator*(const std::complex<double>& rhs) const {
        return *this * Complex(rhs);
    }
    KOKKOS_INLINE_FUNCTION friend Complex operator*(const std::complex<double>& lhs,
                                                    const Complex& rhs) {
        return Complex(lhs) * rhs;
    }
    template <typename Scalar>
    KOKKOS_INLINE_FUNCTION Complex& operator*=(Scalar rhs) {
        _real *= static_cast<FloatType>(rhs);
        _imag *= static_cast<FloatType>(rhs);
        return *this;
    }
    template <typename Scalar>
    KOKKOS_INLINE_FUNCTION Complex operator*(Scalar rhs) const {
        return Complex(*this) *= static_cast<FloatType>(rhs);
    }
    template <typename Scalar>
    KOKKOS_INLINE_FUNCTION friend Complex operator*(Scalar lhs, const Complex& rhs) {
        return Complex(static_cast<FloatType>(lhs) * rhs._real,
                       static_cast<FloatType>(lhs) * rhs._imag);
    }
    template <typename Scalar>
    KOKKOS_INLINE_FUNCTION Complex& operator/=(Scalar rhs) {
        _real /= static_cast<FloatType>(rhs);
        _imag /= static_cast<FloatType>(rhs);
        return *this;
    }
    template <typename Scalar>
    KOKKOS_INLINE_FUNCTION Complex operator/(Scalar rhs) const {
        return Complex(*this) /= static_cast<FloatType>(rhs);
    }
    KOKKOS_INLINE_FUNCTION Complex& operator/=(const Complex& rhs) {
        FloatType denominator = rhs._real * rhs._real + rhs._imag * rhs._imag;
        FloatType real_part = _real * rhs._real + _imag * rhs._imag;
        FloatType imag_part = _imag * rhs._real - _real * rhs._imag;
        _real = real_part / denominator;
        _imag = imag_part / denominator;
        return *this;
    }
    KOKKOS_INLINE_FUNCTION Complex operator/(const Complex& rhs) const {
        return Complex(*this) /= rhs;
    }
    KOKKOS_INLINE_FUNCTION Complex& operator/=(const std::complex<double>& rhs) {
        return *this /= Complex(rhs);
    }
    KOKKOS_INLINE_FUNCTION Complex operator/(const std::complex<double>& rhs) const {
        return *this / Complex(rhs);
    }

private:
    FloatType _real, _imag;
};

template <Precision Prec>
KOKKOS_INLINE_FUNCTION Complex<Prec> conj(const Complex<Prec>& c) {
    return Complex<Prec>(c.real(), -c.imag());
}
template <Precision Prec>
KOKKOS_INLINE_FUNCTION Float<Prec> real(const Complex<Prec>& c) {
    return c.real();
}
template <Precision Prec>
KOKKOS_INLINE_FUNCTION Float<Prec> imag(const Complex<Prec>& c) {
    return c.imag();
}

template <typename Value, CoefKind Kind>
struct CoefType;

template <typename Value>
struct CoefType<Value, CoefKind::General> {
    using type = typename Value::Coef;
};

template <typename Value>
struct CoefType<Value, CoefKind::Real> {
    using type = typename Value::RCoef;
};

template <typename Value>
struct CoefType<Value, CoefKind::Imag> {
    using type = typename Value::ICoef;
};

template <typename Value>
struct CoefType<Value, CoefKind::Zero> {
    using type = typename Value::ZeroCoef;
};

template <typename Value>
struct CoefType<Value, CoefKind::One> {
    using type = typename Value::OneCoef;
};

template <typename Packet, CoefKind Kind>
using CoefFor = typename CoefType<Packet, Kind>::type;

}  // namespace scaluq::internal
