#include <gtest/gtest.h>

#include <scaluq/state/state_vector.hpp>
#include <scaluq/util/utility.hpp>
#include <set>

#include "../test_environment.hpp"
#include "../util/util.hpp"

using namespace scaluq;

template <typename T>
class StateVectorTest : public FixtureBase<T> {};
TYPED_TEST_SUITE(StateVectorTest, TestTypes, NameGenerator);

TYPED_TEST(StateVectorTest, HaarRandomStateNorm) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    const int n_tries = 10;
    for (int n = 1; n <= n_tries; n++) {
        const auto state = StateVector<Prec, Space>::Haar_random_state(n);
        ASSERT_NEAR(state.get_squared_norm(), 1., eps<Prec>);
    }
}

TYPED_TEST(StateVectorTest, RejectsInvalidStorage) {
    using State = StateVector<TestFixture::Prec, TestFixture::Space>;
    using RawView = typename State::RawView;
    const RawView odd_length("odd_length", 3);
    EXPECT_THROW(static_cast<void>(State(odd_length)), std::invalid_argument);

#ifndef KOKKOS_ENABLE_IMPL_VIEW_LEGACY
    if constexpr (std::is_same_v<typename RawView::memory_space, Kokkos::HostSpace>) {
        using Value = typename RawView::value_type;
        using UnmanagedView =
            Kokkos::View<Value*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        alignas(Kokkos::Impl::MEMORY_ALIGNMENT) Value amplitudes[3];
        const RawView misaligned(UnmanagedView(amplitudes + 1, 2));
        EXPECT_THROW(static_cast<void>(State(misaligned)), std::invalid_argument);
    }
#endif
}

TYPED_TEST(StateVectorTest, OperationAtIndex) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    auto state = StateVector<Prec, Space>::Haar_random_state(10);
    for (std::uint64_t i = 0; i < state.dim(); ++i) {
        state.set_amplitude_at(i, 1);
        ASSERT_NEAR(state.get_amplitude_at(i).real(), 1., eps<Prec>);
        ASSERT_NEAR(state.get_amplitude_at(i).imag(), 0., eps<Prec>);
    }
    EXPECT_THROW(state.set_amplitude_at(state.dim(), 0), std::out_of_range);
    EXPECT_THROW(static_cast<void>(state.get_amplitude_at(state.dim())), std::out_of_range);
}

TYPED_TEST(StateVectorTest, LoadAmplitudes) {
    using State = StateVector<TestFixture::Prec, TestFixture::Space>;
    for (const std::uint64_t n : {0, 1, 14}) {
        SCOPED_TRACE(n);
        auto state = State::uninitialized_state(n);
        // Multiples of 1/64 up to 2 are exact in every precision, including BF16.
        std::vector<StdComplex> amplitudes(state.dim());
        for (std::uint64_t i = 0; i < state.dim(); ++i) {
            amplitudes[i] = StdComplex((i % 127 + 1.) / 64., -(i % 113 + 1.) / 64.);
        }
        state.load(amplitudes);
        EXPECT_EQ(state.get_amplitudes(), amplitudes);

        if (n <= 1) {
            State from_json(1);
            Json{{"n_qubits", n}, {"amplitudes", amplitudes}}.get_to(from_json);
            EXPECT_EQ(from_json.n_qubits(), n);
            EXPECT_EQ(from_json.get_amplitudes(), amplitudes);

            amplitudes.push_back(0.);
            EXPECT_THROW(state.load(amplitudes), std::runtime_error);
        }
    }
}

TYPED_TEST(StateVectorTest, LoadUsesStateExecutionSpace) {
    constexpr ExecutionSpace Space = TestFixture::Space;
    using Exec = scaluq::internal::SpaceType<Space>;
    if constexpr (std::is_same_v<typename Exec::memory_space, Kokkos::HostSpace>) {
        namespace Tools = Kokkos::Tools::Experimental;
        const auto previous = Tools::get_callbacks().begin_parallel_for;
        if (previous != nullptr) {
            GTEST_SKIP() << "External Kokkos Tools callback is already registered.";
        }
        struct CallbackGuard {
            decltype(previous) restore;
            ~CallbackGuard() { Tools::set_begin_parallel_for_callback(restore); }
        } const guard{previous};

        static std::set<Tools::DeviceType> used;
        used.clear();
        auto state = StateVector<TestFixture::Prec, Space>::uninitialized_state(14);
        const std::vector<StdComplex> amplitudes(state.dim());
        const std::vector<std::uint64_t> same_type(state.dim());

        Tools::set_begin_parallel_for_callback(
            [](const char*, std::uint32_t device_id, std::uint64_t*) {
                used.insert(Tools::identifier_from_devid(device_id).type);
            });
        state.load(amplitudes);
        const auto used_by_load = used;
        used.clear();
        static_cast<void>(
            scaluq::internal::convert_vector_to_view<std::uint64_t, Space>(same_type));
        const auto used_by_same_type = used;

        const std::set expected{Tools::DeviceTypeTraits<Exec>::id};
        EXPECT_EQ(used_by_load, expected);
        if (Exec().concurrency() > 1) {
            EXPECT_EQ(used_by_same_type, expected);
        } else {
            EXPECT_TRUE(used_by_same_type.empty() || used_by_same_type == expected);
        }
    }
}

TYPED_TEST(StateVectorTest, CopyState) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    const int n = 5;
    const auto state = StateVector<Prec, Space>::Haar_random_state(n);
    StateVector state_cp = state.copy();
    auto vec1 = state.get_amplitudes();
    auto vec2 = state_cp.get_amplitudes();
    ASSERT_EQ(vec1, vec2);
}

TYPED_TEST(StateVectorTest, SpaceConversionCreatesIndependentCopy) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    const std::uint64_t n = 5;
    auto state = StateVector<Prec, Space>::Haar_random_state(n, 0);
    const auto original = state.get_amplitudes();

    auto state_default = state.copy_to_default_space();
    auto state_host = state.copy_to_host_space();

    auto default_amp = state_default.get_amplitudes();
    auto host_amp = state_host.get_amplitudes();
    for (std::uint64_t i = 0; i < state.dim(); ++i) {
        ASSERT_NEAR(default_amp[i].real(), original[i].real(), eps<Prec>);
        ASSERT_NEAR(default_amp[i].imag(), original[i].imag(), eps<Prec>);
        ASSERT_NEAR(host_amp[i].real(), original[i].real(), eps<Prec>);
        ASSERT_NEAR(host_amp[i].imag(), original[i].imag(), eps<Prec>);
    }

    state_default.set_amplitude_at(0, StdComplex(0.25, -0.5));
    auto unchanged = state.get_amplitude_at(0);
    ASSERT_NEAR(unchanged.real(), original[0].real(), eps<Prec>);
    ASSERT_NEAR(unchanged.imag(), original[0].imag(), eps<Prec>);

    state_host.set_amplitude_at(0, StdComplex(0.25, -0.5));
    unchanged = state.get_amplitude_at(0);
    ASSERT_NEAR(unchanged.real(), original[0].real(), eps<Prec>);
    ASSERT_NEAR(unchanged.imag(), original[0].imag(), eps<Prec>);
}

TYPED_TEST(StateVectorTest, ZeroNormState) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    const std::uint64_t n = 5;

    StateVector state(StateVector<Prec, Space>::Haar_random_state(n));
    state.set_zero_norm_state();
    auto state_cp = state.get_amplitudes();

    for (std::uint64_t i = 0; i < state.dim(); ++i) {
        ASSERT_EQ((StdComplex)state_cp[i], StdComplex(0, 0));
    }
}

TYPED_TEST(StateVectorTest, ComputationalBasisState) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    const std::uint64_t n = 5;

    StateVector state(StateVector<Prec, Space>::Haar_random_state(n));
    state.set_computational_basis(31);
    auto state_cp = state.get_amplitudes();

    for (std::uint64_t i = 0; i < state.dim(); ++i) {
        if (i == 31) {
            ASSERT_EQ((StdComplex)state_cp[i], StdComplex(1, 0));
        } else {
            ASSERT_EQ((StdComplex)state_cp[i], StdComplex(0, 0));
        }
    }
}

TYPED_TEST(StateVectorTest, HaarRandomStateSameSeed) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    const std::uint64_t n = 10, m = 5;
    for (std::uint64_t i = 0; i < m; ++i) {
        StateVector state1(StateVector<Prec, Space>::Haar_random_state(n, i)),
            state2(StateVector<Prec, Space>::Haar_random_state(n, i));
        ASSERT_TRUE(same_state(state1, state2));
    }
}

TYPED_TEST(StateVectorTest, HaarRandomStateWithoutSeed) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    const std::uint64_t n = 10, m = 5;
    for (std::uint64_t i = 0; i < m; ++i) {
        StateVector state1(StateVector<Prec, Space>::Haar_random_state(n)),
            state2(StateVector<Prec, Space>::Haar_random_state(n));
        if constexpr (Prec == Precision::F64 || Prec == Precision::F32) {
            ASSERT_FALSE(same_state(state1, state2));
        }
    }
}

TYPED_TEST(StateVectorTest, AddState) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    const std::uint64_t n = 10;
    StateVector state1(StateVector<Prec, Space>::Haar_random_state(n));
    StateVector state2(StateVector<Prec, Space>::Haar_random_state(n));
    auto vec1 = state1.get_amplitudes();
    auto vec2 = state2.get_amplitudes();
    state1.add_state_vector_with_coef(1, state2);
    auto new_vec = state1.get_amplitudes();

    for (std::uint64_t i = 0; i < state1.dim(); ++i) {
        StdComplex res = new_vec[i], val = vec1[i] + vec2[i];
        ASSERT_NEAR(res.real(), val.real(), eps<Prec>);
        ASSERT_NEAR(res.imag(), val.imag(), eps<Prec>);
    }
}

TYPED_TEST(StateVectorTest, AddStateWithCoef) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    const StdComplex coef(2.5, 1.3);
    const std::uint64_t n = 10;
    StateVector state1(StateVector<Prec, Space>::Haar_random_state(n));
    StateVector state2(StateVector<Prec, Space>::Haar_random_state(n));
    auto vec1 = state1.get_amplitudes();
    auto vec2 = state2.get_amplitudes();

    state1.add_state_vector_with_coef(coef, state2);
    auto new_vec = state1.get_amplitudes();

    for (std::uint64_t i = 0; i < state1.dim(); ++i) {
        StdComplex res = new_vec[i], val = vec1[i] + coef * vec2[i];
        ASSERT_NEAR(res.real(), val.real(), eps<Prec>);
        ASSERT_NEAR(res.imag(), val.imag(), eps<Prec>);
    }
}

TYPED_TEST(StateVectorTest, MultiplyCoef) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    const std::uint64_t n = 10;
    const StdComplex coef(0.5, 0.2);

    StateVector state(StateVector<Prec, Space>::Haar_random_state(n));
    auto vec = state.get_amplitudes();
    state.multiply_coef(coef);
    auto new_vec = state.get_amplitudes();

    for (std::uint64_t i = 0; i < state.dim(); ++i) {
        StdComplex res = new_vec[i], val = coef * vec[i];
        ASSERT_NEAR(res.real(), val.real(), eps<Prec>);
        ASSERT_NEAR(res.imag(), val.imag(), eps<Prec>);
    }
}

TYPED_TEST(StateVectorTest, GetZeroProbability) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    const std::uint64_t n = 10;
    StateVector<Prec, Space> state(n);
    state.set_computational_basis(1);
    for (std::uint64_t i = 2; i <= 10; ++i) {
        StateVector<Prec, Space> tmp_state(n);
        tmp_state.set_computational_basis(i);
        state.add_state_vector_with_coef(std::sqrt(i), tmp_state);
    }
    state.normalize();
    ASSERT_NEAR(state.get_zero_probability(0), 30.0 / 55.0, eps<Prec>);
    ASSERT_NEAR(state.get_zero_probability(1), 27.0 / 55.0, eps<Prec>);
    ASSERT_NEAR(state.get_zero_probability(2), 33.0 / 55.0, eps<Prec>);
    ASSERT_NEAR(state.get_zero_probability(3), 28.0 / 55.0, eps<Prec>);
}

TYPED_TEST(StateVectorTest, EntropyCalculation) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    const std::uint64_t n = 6;
    const std::uint64_t dim = 1ULL << n;
    const std::uint64_t max_repeat = 10;

    StateVector<Prec, Space> state(n);
    for (std::uint64_t rep = 0; rep < max_repeat; ++rep) {
        state = StateVector<Prec, Space>::Haar_random_state(n);
        auto state_cp = state.get_amplitudes();
        ASSERT_NEAR(state.get_squared_norm(), 1, eps<Prec>);
        Eigen::VectorXcd test_state(dim);
        for (std::uint64_t i = 0; i < dim; ++i) test_state[i] = state_cp[i];

        for (std::uint64_t target = 0; target < n; ++target) {
            double ent = 0;
            for (std::uint64_t ind = 0; ind < dim; ++ind) {
                StdComplex z = test_state[ind];
                double prob = z.real() * z.real() + z.imag() * z.imag();
                if (prob > 0.) ent += -prob * std::log2(prob);
            }
            ASSERT_NEAR(ent, state.get_computational_basis_entropy(), eps<Prec>);
        }
    }
}

TYPED_TEST(StateVectorTest, GetMarginalProbabilityRejectsInvalidValue) {
    using State = StateVector<TestFixture::Prec, TestFixture::Space>;
    const State state(1);

    EXPECT_THROW(static_cast<void>(state.get_marginal_probability({3})), std::runtime_error);
    EXPECT_DOUBLE_EQ(state.get_marginal_probability({0}), 1.);
    EXPECT_DOUBLE_EQ(state.get_marginal_probability({1}), 0.);
    EXPECT_DOUBLE_EQ(state.get_marginal_probability({State::UNMEASURED}), 1.);
}

TYPED_TEST(StateVectorTest, GetMarginalProbability) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    const std::uint64_t n = 2;
    const std::uint64_t dim = 1 << n;
    StateVector state(StateVector<Prec, Space>::Haar_random_state(n));
    auto state_cp = state.get_amplitudes();
    std::vector<double> probs;
    for (std::uint64_t i = 0; i < dim; ++i) {
        probs.push_back(std::norm(state_cp[i]));
    }
    ASSERT_NEAR(state.get_marginal_probability({0, 0}), probs[0], eps<Prec>);
    ASSERT_NEAR(state.get_marginal_probability({1, 0}), probs[1], eps<Prec>);
    ASSERT_NEAR(state.get_marginal_probability({0, 1}), probs[2], eps<Prec>);
    ASSERT_NEAR(state.get_marginal_probability({1, 1}), probs[3], eps<Prec>);
    ASSERT_NEAR(state.get_marginal_probability({0, StateVector<Prec, Space>::UNMEASURED}),
                probs[0] + probs[2],
                eps<Prec>);
    ASSERT_NEAR(state.get_marginal_probability({1, StateVector<Prec, Space>::UNMEASURED}),
                probs[1] + probs[3],
                eps<Prec>);
    ASSERT_NEAR(state.get_marginal_probability({StateVector<Prec, Space>::UNMEASURED, 0}),
                probs[0] + probs[1],
                eps<Prec>);
    ASSERT_NEAR(state.get_marginal_probability({StateVector<Prec, Space>::UNMEASURED, 1}),
                probs[2] + probs[3],
                eps<Prec>);
    ASSERT_NEAR(state.get_marginal_probability(
                    {StateVector<Prec, Space>::UNMEASURED, StateVector<Prec, Space>::UNMEASURED}),
                1.,
                eps<Prec>);
}

TYPED_TEST(StateVectorTest, SamplingSuperpositionState) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    const std::uint64_t n = 10;
    const std::uint64_t nshot = 65536;
    const std::uint64_t test_count = 10;
    std::uint64_t pass_count = 0;
    for (std::uint64_t test_i = 0; test_i < test_count; test_i++) {
        StateVector<Prec, Space> state(n);
        state.set_computational_basis(0);
        for (std::uint64_t i = 1; i <= 4; ++i) {
            StateVector<Prec, Space> tmp_state(n);
            tmp_state.set_computational_basis(i);
            state.add_state_vector_with_coef(1 << i, tmp_state);
        }
        state.normalize();
        std::vector<std::uint64_t> res = state.sampling(nshot);

        std::array<std::uint64_t, 5> cnt = {};
        for (std::uint64_t i = 0; i < nshot; ++i) {
            ASSERT_GE(res[i], 0);
            ASSERT_LE(res[i], (1 << n) - 1);
            cnt[res[i]] += 1;
        }
        bool pass = true;
        for (std::uint64_t i = 0; i < 4; i++) {
            std::string err_message = _CHECK_GT(cnt[i + 1], cnt[i]);
            if (err_message != "") {
                pass = false;
                std::cerr << err_message;
            }
        }
        if (pass) pass_count++;
    }
    ASSERT_GE(pass_count, test_count - 1);
}

TYPED_TEST(StateVectorTest, SamplingComputationalBasis) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    const std::uint64_t n = 10;
    const std::uint64_t nshot = 1024;
    StateVector<Prec, Space> state(n);
    state.set_computational_basis(100);
    auto res = state.sampling(nshot);
    for (std::uint64_t i = 0; i < nshot; ++i) {
        ASSERT_EQ(res[i], 100);
    }
}
