#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <scaluq/gate/gate_factory.hpp>

#include "../../src/gate/update_ops.hpp"
#include "../test_environment.hpp"

namespace {
using namespace scaluq;
using scaluq::internal::convert_external_matrix_to_internal_matrix;
using scaluq::internal::multi_dense_matrix_gate;

template <typename T>
class GeneralDenseMatrixTest : public FixtureBase<T> {};
TYPED_TEST_SUITE(GeneralDenseMatrixTest, TestTypes, NameGenerator);

template <Precision P, ExecutionSpace S, bool Batched>
void check_general_dense() {
    using State = std::conditional_t<Batched, StateVectorBatched<P, S>, StateVector<P, S>>;
    constexpr unsigned qubits = 8;
    std::vector<std::vector<StdComplex>> input(Batched ? 3 : 1,
                                               std::vector<StdComplex>(1 << qubits));
    for (std::size_t b = 0; b < input.size(); ++b)
        for (std::size_t i = 0; i < input[b].size(); ++i)
            input[b][i] = StdComplex((static_cast<int>((i + b * 3) % 17) - 8) / 16.,
                                     (static_cast<int>((i * 3 + b) % 13) - 6) / 16.);
    auto state = [] {
        if constexpr (Batched)
            return State::uninitialized_state(3, qubits);
        else
            return State::uninitialized_state(qubits);
    }();
    // Small matrices check the generic entry point, which may also be used directly.
    // Four or more targets exercise the public gate's general-matrix dispatch.
    for (std::uint64_t targets : {0x0, 0x1, 0x5, 0x15, 0xf, 0xf0, 0x55, 0xdb, 0xff}) {
        std::vector<std::uint64_t> positions;
        for (unsigned q = 0; q < qubits; ++q)
            if (targets & (1ULL << q)) positions.push_back(q);
        const std::size_t dim = 1ULL << positions.size();
        ComplexMatrix matrix(dim, dim);
        for (std::size_t r = 0; r < dim; ++r)
            for (std::size_t c = 0; c < dim; ++c)
                matrix(r, c) = StdComplex((static_cast<int>((r * 5 + c * 3) % 17) - 8) / 64.,
                                          (static_cast<int>((r * 7 + c * 11) % 19) - 9) / 64.);
        const auto internal = convert_external_matrix_to_internal_matrix<P, S>(matrix);
        const std::uint64_t available = 0xff ^ targets;
        for (std::uint64_t controls :
             std::array<std::uint64_t, 3>{0, available & -available, available}) {
            for (std::uint64_t values :
                 std::array<std::uint64_t, 3>{0, controls, controls & 0xaaULL}) {
                std::vector<std::vector<StdComplex>> expected = input;
                for (std::size_t b = 0; b < input.size(); ++b) {
                    for (std::size_t i = 0; i < input[b].size(); ++i) {
                        if ((i & controls) != values) continue;
                        std::size_t row = 0;
                        for (std::size_t q = 0; q < positions.size(); ++q)
                            row |= ((i >> positions[q]) & 1ULL) << q;
                        expected[b][i] = 0;
                        for (std::size_t c = 0; c < dim; ++c) {
                            std::size_t index = i & ~targets;
                            for (std::size_t q = 0; q < positions.size(); ++q)
                                index |= ((c >> q) & 1ULL) << positions[q];
                            expected[b][i] += matrix(row, c) * input[b][index];
                        }
                    }
                }
                for (bool public_gate : {false, true}) {
                    if constexpr (Batched)
                        state.load(input);
                    else
                        state.load(input[0]);
                    if (public_gate) {
                        std::vector<std::uint64_t> control_positions, control_values;
                        for (unsigned q = 0; q < qubits; ++q) {
                            if (controls & (1ULL << q)) {
                                control_positions.push_back(q);
                                control_values.push_back((values >> q) & 1ULL);
                            }
                        }
                        gate::DenseMatrix<P, S>(
                            positions, matrix, control_positions, control_values)
                            ->update_quantum_state(state);
                    } else {
                        multi_dense_matrix_gate(targets, controls, values, internal, state);
                    }
                    const auto actual = [&] {
                        if constexpr (Batched)
                            return state.get_amplitudes();
                        else
                            return std::vector<std::vector<StdComplex>>{state.get_amplitudes()};
                    }();
                    constexpr double tolerance = P == Precision::F64   ? 1e-12
                                                 : P == Precision::F32 ? 2e-5
                                                                       : 0.1;
                    for (std::size_t b = 0; b < input.size(); ++b)
                        for (std::size_t i = 0; i < input[b].size(); ++i)
                            ASSERT_LE(std::abs(actual[b][i] - expected[b][i]), tolerance)
                                << "targets=" << targets << " controls=" << controls
                                << " values=" << values << " public=" << public_gate
                                << " batch=" << b << " index=" << i;
                }
            }
        }
    }
}

TYPED_TEST(GeneralDenseMatrixTest, TargetsControlsAndBatches) {
    check_general_dense<TestFixture::Prec, TestFixture::Space, false>();
    check_general_dense<TestFixture::Prec, TestFixture::Space, true>();
}

TYPED_TEST(GeneralDenseMatrixTest, LowControlsPreserveInactiveStorage) {
    constexpr auto P = TestFixture::Prec;
    constexpr auto S = TestFixture::Space;
    using Value = internal::Complex<P>;
    using Bytes = std::array<std::byte, sizeof(Value)>;
    using Indices = std::vector<std::uint64_t>;
    constexpr unsigned qubits = 8;
    auto single = StateVector<P, S>::uninitialized_state(qubits);
    auto batch = StateVectorBatched<P, S>::uninitialized_state(3, qubits);
    for (const Indices& controls : {Indices{0}, {1}, {0, 1}, {0, 1, 2}, {0, 1, 2, 3, 4}}) {
        for (const Indices& targets : {Indices{}, {7}, {6, 7}, {5, 6, 7}, {1, 2}, {2, 5}}) {
            const auto mask = [](const Indices& bits) {
                std::uint64_t result = 0;
                for (auto bit : bits) result |= 1ULL << bit;
                return result;
            };
            const auto cm = mask(controls);
            const auto tm = mask(targets);
            if (tm & cm) continue;
            // An exact complex permutation exposes lane swaps even in BF16.
            const auto n = 1U << targets.size();
            ComplexMatrix matrix = ComplexMatrix::Zero(n, n);
            for (unsigned i = 0; i < n; ++i) matrix(i, i ^ (n - 1)) = StdComplex(0, 1);
            for (unsigned value : {0, 1}) {
                auto gate = gate::DenseMatrix<P, S>(
                    targets, matrix, controls, Indices(controls.size(), value));
                const auto check = [&](auto& state) {
                    auto data = Kokkos::create_mirror(state._raw);
                    const auto at = [&](std::size_t i) -> decltype(auto) {
                        if constexpr (decltype(data)::rank() == 1)
                            return data(i);
                        else
                            return data(i >> qubits, i % state.dim());
                    };
                    std::vector<Value> input(state.flat_dim());
                    for (std::size_t i = 0; i < input.size(); ++i)
                        at(i) = input[i] = Value(i % 251, i % 7 ? i % 127 : -0.);
                    Kokkos::deep_copy(state._raw, data);
                    gate->update_quantum_state(state);
                    Kokkos::deep_copy(data, state._raw);
                    for (std::size_t i = 0; i < input.size(); ++i) {
                        if ((i & cm) == (value ? cm : 0)) {
                            const auto x = static_cast<StdComplex>(input[i ^ tm]);
                            ASSERT_EQ(static_cast<StdComplex>(at(i)),
                                      StdComplex(-x.imag(), x.real()));
                        } else {
                            ASSERT_EQ(std::bit_cast<Bytes>(at(i)), std::bit_cast<Bytes>(input[i]));
                        }
                    }
                };
                check(single);
                check(batch);
            }
        }
    }
}

TYPED_TEST(GeneralDenseMatrixTest, BatchedCancellationAcrossLaneLayouts) {
    constexpr auto P = TestFixture::Prec;
    constexpr auto S = TestFixture::Space;
    using State = StateVectorBatched<P, S>;
    constexpr std::uint64_t lanes = [] {
        if constexpr (internal::supports_gate_simd<State>)
            return internal::SimdComplex<P>::complex_lanes;
        else
            return 1;
    }();

    // The parity-weighted sum of any affine function of four bits vanishes. Only
    // the scaled bitwise complement survives this non-unitary matrix product.
    const StdComplex scale(0.5, 0.25);
    ComplexMatrix matrix(16, 16);
    for (int r = 0; r < 16; ++r) {
        for (unsigned c = 0; c < 16; ++c)
            matrix(r, c) = std::popcount(c) % 2 ? StdComplex(-1, 1) : StdComplex(1, -1);
        matrix(r, r ^ 15) += scale;
    }
    const auto mat = convert_external_matrix_to_internal_matrix<P, S>(matrix);

    // K = 1, 2, 4, including non-contiguous lane bits {0, 2} on wide vectors.
    // Fill all bits between the packet and the control to get one block per batch.
    for (std::uint64_t low : {0, 1, 3, 5}) {
        if (low >= lanes) continue;
        const auto control = lanes << (4 - std::popcount(low));
        const auto targets = (control - lanes) | low;
        const auto qubits = std::bit_width(control);
        struct Case {
            unsigned batch;
            std::uint64_t mask, value;
        };
        for (auto [batch, mask, value] : {Case{0, 0, 0},
                                          Case{1, control, 0},
                                          Case{1, control, control},
                                          Case{1, 0, 0},
                                          Case{2, control, control},
                                          Case{3, control, control}}) {
            std::vector<std::vector<StdComplex>> input(batch, std::vector<StdComplex>(2 * control));
            for (unsigned b = 0; b < batch; ++b)
                for (std::size_t i = 0; i < input[b].size(); ++i)
                    input[b][i] = StdComplex(std::popcount(i & 0x133) - 2 + static_cast<int>(b),
                                             std::popcount(i & 0xcc) - 2);
            auto state = State::uninitialized_state(batch, qubits);
            state.load(input);
            multi_dense_matrix_gate(targets, mask, value, mat, state);
            const auto actual = state.get_amplitudes();
            ASSERT_EQ(actual.size(), batch);
            for (unsigned b = 0; b < batch; ++b) {
                for (std::size_t i = 0; i < input[b].size(); ++i) {
                    const auto expected =
                        (i & mask) == value ? scale * input[b][i ^ targets] : input[b][i];
                    ASSERT_EQ(actual[b][i], expected)
                        << "targets=" << targets << " controls=" << mask << " value=" << value
                        << " batch=" << b << " index=" << i;
                }
            }
        }
    }
}
}  // namespace
