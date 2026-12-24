#include <gtest/gtest.h>

#include <scaluq/operator/operator_batched.hpp>

#include "../test_environment.hpp"
#include "../util/util.hpp"

using namespace scaluq;

template <typename T>
class OperatorBatchedTest : public FixtureBase<T> {};
TYPED_TEST_SUITE(OperatorBatchedTest, TestTypes, NameGenerator);

template <Precision Prec, ExecutionSpace Space>
std::pair<OperatorBatched<Prec, Space>, std::vector<Operator<Prec, Space>>>
generate_random_observable(int n) {
    Random random;
    std::uint64_t batch_size = random.int32() % 5 + 1;
    std::vector<std::vector<PauliOperator<Prec>>> rand_observable;
    std::vector<Operator<Prec, Space>> test_rand_observable;

    for (std::uint64_t b = 0; b < batch_size; ++b) {
        std::vector<PauliOperator<Prec>> ops;
        std::uint64_t term_count = random.int32() % 10 + 1;
        for (std::uint64_t term = 0; term < term_count; ++term) {
            std::vector<std::uint64_t> paulis(n, 0);
            double coef = random.uniform();
            for (std::uint64_t i = 0; i < paulis.size(); ++i) {
                paulis[i] = random.int32() % 4;
            }

            std::string str = "";
            for (std::uint64_t ind = 0; ind < paulis.size(); ind++) {
                std::uint64_t val = paulis[ind];
                if (val != 0) {
                    if (val == 1)
                        str += " X";
                    else if (val == 2)
                        str += " Y";
                    else if (val == 3)
                        str += " Z";
                    str += " " + std::to_string(ind);
                }
            }
            ops.push_back(PauliOperator<Prec>(str.c_str(), coef));
        }
        rand_observable.push_back(ops);
        test_rand_observable.push_back(Operator<Prec, Space>(ops));
    }
    return {OperatorBatched<Prec, Space>(rand_observable), std::move(test_rand_observable)};
}

template <Precision Prec, ExecutionSpace Space>
std::pair<OperatorBatched<Prec, Space>, std::vector<Operator<Prec, Space>>>
generate_random_observable_with_batch_size(std::uint64_t batch_size, int n) {
    Random random;
    std::vector<std::vector<PauliOperator<Prec>>> rand_observable;
    std::vector<Operator<Prec, Space>> test_rand_observable;

    for (std::uint64_t b = 0; b < batch_size; ++b) {
        std::vector<PauliOperator<Prec>> ops;
        std::uint64_t term_count = random.int32() % 10 + 1;
        for (std::uint64_t term = 0; term < term_count; ++term) {
            std::vector<std::uint64_t> paulis(n, 0);
            double coef = random.uniform();
            for (std::uint64_t i = 0; i < paulis.size(); ++i) {
                paulis[i] = random.int32() % 4;
            }

            std::string str = "";
            for (std::uint64_t ind = 0; ind < paulis.size(); ind++) {
                std::uint64_t val = paulis[ind];
                if (val != 0) {
                    if (val == 1)
                        str += " X";
                    else if (val == 2)
                        str += " Y";
                    else if (val == 3)
                        str += " Z";
                    str += " " + std::to_string(ind);
                }
            }
            ops.push_back(PauliOperator<Prec>(str.c_str(), coef));
        }
        rand_observable.push_back(ops);
        test_rand_observable.push_back(Operator<Prec, Space>(ops));
    }
    return {OperatorBatched<Prec, Space>(rand_observable), std::move(test_rand_observable)};
}

TYPED_TEST(OperatorBatchedTest, TransitionAmplitudes) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    std::uint64_t n = 4;
    Random random;
    auto [op_batched, ops] = generate_random_observable<Prec, Space>(n);
    StateVector<Prec, Space> state_vector_bra(n);
    state_vector_bra.set_Haar_random_state();
    StateVector<Prec, Space> state_vector_ket(n);
    state_vector_ket.set_Haar_random_state();

    auto res_batched = op_batched.get_transition_amplitude(state_vector_bra, state_vector_ket);
    for (std::uint64_t b = 0; b < op_batched.batch_size(); ++b) {
        auto res = ops[b].get_transition_amplitude(state_vector_bra, state_vector_ket);
        ASSERT_NEAR(res.real(), res_batched[b].real(), eps<Prec>);
        ASSERT_NEAR(res.imag(), res_batched[b].imag(), eps<Prec>);
    }
}

TYPED_TEST(OperatorBatchedTest, TransitionAmplitudesBB) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    std::uint64_t n = 4;
    std::uint64_t batch_size = 3;
    Random random;
    auto [op_batched, ops] = generate_random_observable_with_batch_size<Prec, Space>(batch_size, n);
    StateVectorBatched<Prec, Space> states_bra(batch_size, n);
    states_bra.set_Haar_random_state(false);
    StateVectorBatched<Prec, Space> states_ket(batch_size, n);
    states_ket.set_Haar_random_state(false);
    auto state0_bra = states_bra.get_state_vector_at(0);
    auto state1_bra = states_bra.get_state_vector_at(1);
    auto state2_bra = states_bra.get_state_vector_at(2);
    auto state0_ket = states_ket.get_state_vector_at(0);
    auto state1_ket = states_ket.get_state_vector_at(1);
    auto state2_ket = states_ket.get_state_vector_at(2);

    auto res_batched = op_batched.get_transition_amplitude(states_bra, states_ket);
    std::vector<StdComplex> res = {};
    res.push_back(ops[0].get_transition_amplitude(state0_bra, state0_ket));
    res.push_back(ops[1].get_transition_amplitude(state1_bra, state1_ket));
    res.push_back(ops[2].get_transition_amplitude(state2_bra, state2_ket));
    for (std::uint64_t b = 0; b < op_batched.batch_size(); ++b) {
        ASSERT_NEAR(res[b].real(), res_batched[b].real(), eps<Prec>);
        ASSERT_NEAR(res[b].imag(), res_batched[b].imag(), eps<Prec>);
    }
}

TYPED_TEST(OperatorBatchedTest, ExpectationValues) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    std::uint64_t n = 4;
    Random random;
    auto [op_batched, ops] = generate_random_observable<Prec, Space>(n);
    StateVector<Prec, Space> state_vector(n);
    state_vector.set_Haar_random_state();

    auto res_batched = op_batched.get_expectation_value(state_vector);
    for (std::uint64_t b = 0; b < op_batched.batch_size(); ++b) {
        auto res = ops[b].get_expectation_value(state_vector);
        ASSERT_NEAR(res.real(), res_batched[b].real(), eps<Prec>);
        ASSERT_NEAR(res.imag(), res_batched[b].imag(), eps<Prec>);
    }
}

TYPED_TEST(OperatorBatchedTest, ExpectationValuesBB) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    std::uint64_t n = 4;
    std::uint64_t batch_size = 3;
    Random random;
    auto [op_batched, ops] = generate_random_observable_with_batch_size<Prec, Space>(batch_size, n);
    StateVectorBatched<Prec, Space> states(batch_size, n);
    states.set_Haar_random_state(false);
    auto state0 = states.get_state_vector_at(0);
    auto state1 = states.get_state_vector_at(1);
    auto state2 = states.get_state_vector_at(2);

    auto res_batched = op_batched.get_expectation_value(states);
    std::vector<StdComplex> res = {};
    res.push_back(ops[0].get_expectation_value(state0));
    res.push_back(ops[1].get_expectation_value(state1));
    res.push_back(ops[2].get_expectation_value(state2));

    for (std::uint64_t b = 0; b < op_batched.batch_size(); ++b) {
        ASSERT_NEAR(res[b].real(), res_batched[b].real(), eps<Prec>);
        ASSERT_NEAR(res[b].imag(), res_batched[b].imag(), eps<Prec>);
    }
}

TYPED_TEST(OperatorBatchedTest, Copy) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    std::uint64_t n = 4;
    Random random;
    auto [op_batched, ops] = generate_random_observable<Prec, Space>(n);
    OperatorBatched<Prec, Space> op_batched_copy = op_batched.copy();
    EXPECT_EQ(op_batched.to_string(), op_batched_copy.to_string());
}

TYPED_TEST(OperatorBatchedTest, ScaleByBatchCoefficients) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    using Pauli = PauliOperator<Prec>;
    const std::vector<std::vector<Pauli>> rows{
        {Pauli("X 0", 1.), Pauli("Y 0", 2.)}, {}, {Pauli("Z 0", 4.)}};
    const std::vector<StdComplex> factors{{3., 1.}, {5., 0.}, {7., -1.}};
    OperatorBatched<Prec, Space> original(rows);
    auto scaled = original * factors;

    for (std::size_t batch = 0; batch < rows.size(); ++batch) {
        const auto original_terms = original.get_operator_at(batch).get_terms();
        const auto scaled_terms = scaled.get_operator_at(batch).get_terms();
        ASSERT_EQ(original_terms.size(), rows[batch].size());
        ASSERT_EQ(scaled_terms.size(), rows[batch].size());
        for (std::size_t term = 0; term < rows[batch].size(); ++term) {
            EXPECT_EQ(original_terms[term].coef(), rows[batch][term].coef());
            EXPECT_EQ(scaled_terms[term].coef(), rows[batch][term].coef() * factors[batch]);
        }
    }

    original *= factors;
    EXPECT_EQ(original.to_string(), scaled.to_string());
}

TYPED_TEST(OperatorBatchedTest, PauliVectorArithmetic) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    using Pauli = PauliOperator<Prec>;
    const std::vector<std::vector<Pauli>> rows{
        {Pauli("X 0", 1.), Pauli("Y 0", 2.)}, {}, {Pauli("Z 0", 4.)}};
    const std::vector<Pauli> pauli{Pauli("Z 0", 3.), Pauli("X 0", 5.), Pauli("X 0", 7.)};
    OperatorBatched<Prec, Space> original(rows);

    // operator+ appends pauli[batch] to each row; operator- appends its negation.
    const auto added = original + pauli;
    const auto subtracted = original - pauli;
    for (std::size_t batch = 0; batch < rows.size(); ++batch) {
        const auto added_terms = added.get_operator_at(batch).get_terms();
        const auto subtracted_terms = subtracted.get_operator_at(batch).get_terms();
        ASSERT_EQ(added_terms.size(), rows[batch].size() + 1);
        ASSERT_EQ(subtracted_terms.size(), rows[batch].size() + 1);
        EXPECT_EQ(added_terms.back().to_string(), pauli[batch].to_string());
        EXPECT_EQ(subtracted_terms.back().coef(), -pauli[batch].coef());
    }

    // operator* / operator*= multiply every term in a row by pauli[batch],
    // without touching the next row (including past an empty row).
    const auto multiplied = original * pauli;
    for (std::size_t batch = 0; batch < rows.size(); ++batch) {
        const auto terms = multiplied.get_operator_at(batch).get_terms();
        ASSERT_EQ(terms.size(), rows[batch].size());
        for (std::size_t term = 0; term < rows[batch].size(); ++term) {
            EXPECT_EQ(terms[term].to_string(), (rows[batch][term] * pauli[batch]).to_string());
        }
    }
    original *= pauli;
    EXPECT_EQ(original.to_string(), multiplied.to_string());

    // A vector whose size differs from the batch size is rejected.
    const std::vector<Pauli> wrong_size{Pauli("X 0", 1.)};
    EXPECT_THROW(original + wrong_size, std::runtime_error);
    EXPECT_THROW(original * wrong_size, std::runtime_error);
    EXPECT_THROW(original *= wrong_size, std::runtime_error);
}

TYPED_TEST(OperatorBatchedTest, SpaceConversionCreatesIndependentCopy) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    auto [op_batched, _] = generate_random_observable<Prec, Space>(4);

    auto op_default = op_batched.copy_to_default_space();
    auto op_host = op_batched.copy_to_host_space();

    ASSERT_EQ(op_batched.to_string(), op_default.to_string());
    ASSERT_EQ(op_batched.to_string(), op_host.to_string());

    auto view = op_default.view_operator_at(0);
    view *= StdComplex(2., 0.);
    ASSERT_NE(op_batched.to_string(), op_default.to_string());
    ASSERT_EQ(op_batched.to_string(), op_host.to_string());
}

TYPED_TEST(OperatorBatchedTest, ViewOperatorAtSharesStorage) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    OperatorBatched<Prec, Space> op_batched(std::vector<std::vector<PauliOperator<Prec>>>{
        {PauliOperator<Prec>("X 0", 1.)}, {PauliOperator<Prec>("Z 0", 2.)}});

    auto view = op_batched.view_operator_at(0);
    view *= StdComplex(3., 0.);

    auto copied = op_batched.get_operator_at(0);
    auto terms = copied.get_terms();
    ASSERT_EQ(terms.size(), 1);
    ASSERT_NEAR(terms[0].coef().real(), 3., eps<Prec>);
    ASSERT_NEAR(terms[0].coef().imag(), 0., eps<Prec>);
}

TYPED_TEST(OperatorBatchedTest, CopyOperatorAtDoesNotAliasStorage) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    OperatorBatched<Prec, Space> op_batched(std::vector<std::vector<PauliOperator<Prec>>>{
        {PauliOperator<Prec>("X 0", 1.)}, {PauliOperator<Prec>("Z 0", 2.)}});

    auto copied = op_batched.get_operator_at(1);
    copied *= StdComplex(5., 0.);

    auto original = op_batched.get_operator_at(1);
    auto terms = original.get_terms();
    ASSERT_EQ(terms.size(), 1);
    ASSERT_NEAR(terms[0].coef().real(), 2., eps<Prec>);
    ASSERT_NEAR(terms[0].coef().imag(), 0., eps<Prec>);
}

TYPED_TEST(OperatorBatchedTest, ViewOperatorAtForbidsOptimize) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    OperatorBatched<Prec, Space> op_batched(
        std::vector<std::vector<PauliOperator<Prec>>>{{PauliOperator<Prec>("X 0", 1.)}});
    auto view = op_batched.view_operator_at(0);
    EXPECT_THROW(view.optimize(), std::runtime_error);
}

TYPED_TEST(OperatorBatchedTest, OperatorAtLastIndexIsValid) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    const std::uint64_t batch_size = 2;
    OperatorBatched<Prec, Space> op_batched(std::vector<std::vector<PauliOperator<Prec>>>{
        {PauliOperator<Prec>("X 0", 1.)}, {PauliOperator<Prec>("Z 0", 2.)}});

    EXPECT_NO_THROW((void)op_batched.view_operator_at(batch_size - 1));
    EXPECT_NO_THROW((void)op_batched.get_operator_at(batch_size - 1));
}

TYPED_TEST(OperatorBatchedTest, OperatorAtBoundsCheck) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    const std::uint64_t batch_size = 2;
    OperatorBatched<Prec, Space> op_batched(std::vector<std::vector<PauliOperator<Prec>>>{
        {PauliOperator<Prec>("X 0", 1.)}, {PauliOperator<Prec>("Z 0", 2.)}});

    EXPECT_THROW((void)op_batched.view_operator_at(batch_size), std::out_of_range);
    EXPECT_THROW((void)op_batched.get_operator_at(batch_size), std::out_of_range);
}

TYPED_TEST(OperatorBatchedTest, Apply) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    std::uint64_t n = 4;
    Random random;
    auto [op_batched, ops] = generate_random_observable<Prec, Space>(n);
    StateVector<Prec, Space> state_vector(n);
    state_vector.set_Haar_random_state();
    auto states_batched = op_batched.get_applied_states(state_vector);
    for (std::uint64_t b = 0; b < op_batched.batch_size(); ++b) {
        StateVector<Prec, Space> state_vector_single = state_vector.copy();
        ops[b].apply_to_state(state_vector_single);
        auto amp_batched = states_batched.get_state_vector_at(b).get_amplitudes();
        auto amp_single = state_vector_single.get_amplitudes();
        ASSERT_EQ(amp_batched.size(), amp_single.size());
        for (std::uint64_t i = 0; i < amp_batched.size(); ++i) {
            ASSERT_NEAR(amp_batched[i].real(), amp_single[i].real(), eps<Prec>);
            ASSERT_NEAR(amp_batched[i].imag(), amp_single[i].imag(), eps<Prec>);
        }
    }
}

TYPED_TEST(OperatorBatchedTest, ApplyMixedPaulis) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    using Pauli = PauliOperator<Prec>;

    OperatorBatched<Prec, Space> ops(std::vector<std::vector<Pauli>>{
        {Pauli("X 0", 2.), Pauli("Z 0", 3.), Pauli("Y 1", 4.), Pauli("X 0 Z 1", 0.5)},
        {}});
    StateVector<Prec, Space> state(2);
    state.set_computational_basis(1);

    const auto results = ops.get_applied_states(state, 1);
    EXPECT_EQ(results.get_state_vector_at(0).get_amplitudes(),
              (std::vector<StdComplex>{{2.5, 0}, {-3, 0}, {0, 0}, {0, 4}}));
    EXPECT_EQ(results.get_state_vector_at(1).get_amplitudes(), std::vector<StdComplex>(4));
}

TYPED_TEST(OperatorBatchedTest, Json) {
    constexpr Precision Prec = TestFixture::Prec;
    constexpr ExecutionSpace Space = TestFixture::Space;
    std::uint64_t n = 4;
    Random random;
    auto [op_batched, ops] = generate_random_observable<Prec, Space>(n);
    Json j = op_batched;
    OperatorBatched<Prec, Space> op_batched_from_json = j;
    EXPECT_EQ(op_batched.to_string(), op_batched_from_json.to_string());
}
