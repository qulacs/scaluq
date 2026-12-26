#include <algorithm>
#include <bit>
#include <cmath>
#include <scaluq/gate/gate_measurement.hpp>
#include <scaluq/prec_space.hpp>

#include "update_ops.hpp"
#include "update_ops_matrix_2x2.hpp"

namespace scaluq::internal {
template <Precision Prec>
ComplexMatrix MeasurementGateImpl<Prec>::get_matrix() const {
    throw std::runtime_error(
        "MeasurementGate::get_matrix(): measurement gate does not have a matrix representation");
}
template <Precision Prec>
std::string MeasurementGateImpl<Prec>::to_string(const std::string& indent) const {
    std::ostringstream ss;
    ss << indent << "Gate Type: Measurement\n";
    ss << indent << "  Classical Bit Index: " << _classical_bit_index << "\n";
    ss << indent << "  Reset: " << std::boolalpha << _reset << "\n";
    ss << this->get_qubit_info_as_string(indent);
    return ss.str();
}

namespace {
template <Precision Prec, ExecutionSpace Space>
bool apply_measurement_update(StateVector<Prec, Space>& state,
                              std::mt19937_64& random_engine,
                              std::uint64_t target_mask,
                              bool reset) {
    const double zero_probability = state.get_zero_probability(std::countr_zero(target_mask));
    std::bernoulli_distribution zero_distribution(zero_probability);
    const bool measured_zero = zero_distribution(random_engine);
    if (measured_zero) {
        p0_gate(target_mask, 0, 0, state);
    } else {
        p1_gate(target_mask, 0, 0, state);
    }
    state.normalize();
    if (reset && !measured_zero) {
        x_gate(target_mask, 0, 0, state);
    }
    return measured_zero;
}

}  // namespace

#define DEFINE_MEASUREMENT_GATE_UPDATE(Space)                                                    \
    template <Precision Prec>                                                                    \
    void MeasurementGateImpl<Prec>::update_quantum_state(ExecutionContext<Prec, Space>& context) \
        const {                                                                                  \
        this->check_qubit_mask_within_bounds(*context.state);                                    \
        if (context.classical_register->register_size() <= _classical_bit_index) {               \
            throw std::runtime_error(                                                            \
                "MeasurementGate::update_quantum_state(): classical register size is too "       \
                "small for the requested classical bit index.");                                 \
        }                                                                                        \
        const bool measured_zero = apply_measurement_update(                                     \
            *context.state, *context.random_engine, this->_target_mask, _reset);                 \
        (*context.classical_register)[_classical_bit_index] = !measured_zero;                    \
    }                                                                                            \
    template <Precision Prec>                                                                    \
    void MeasurementGateImpl<Prec>::update_quantum_state(                                        \
        ExecutionContextBatched<Prec, Space>& context) const {                                   \
        this->check_qubit_mask_within_bounds(*context.states);                                   \
        if (context.classical_register->batch_size() != context.states->batch_size()) {          \
            throw std::runtime_error(                                                            \
                "MeasurementGate::update_quantum_state(): batch size mismatch.");                \
        }                                                                                        \
        if (context.classical_register->register_size() <= _classical_bit_index) {               \
            throw std::runtime_error(                                                            \
                "MeasurementGate::update_quantum_state(): classical register size is too "       \
                "small for the requested classical bit index.");                                 \
        }                                                                                        \
        for (std::uint64_t batch_index = 0; batch_index < context.states->batch_size();          \
             ++batch_index) {                                                                    \
            auto state = context.states->view_state_vector_at(batch_index);                      \
            const bool measured_zero = apply_measurement_update(                                 \
                state, *context.random_engine, this->_target_mask, _reset);                      \
            (*context.classical_register)[batch_index][_classical_bit_index] = !measured_zero;   \
        }                                                                                        \
    }
DEFINE_MEASUREMENT_GATE_UPDATE(ExecutionSpace::Host)
DEFINE_MEASUREMENT_GATE_UPDATE(ExecutionSpace::HostSerial)
#ifdef SCALUQ_USE_DEVICE
DEFINE_MEASUREMENT_GATE_UPDATE(ExecutionSpace::Default)
#endif  // SCALUQ_USE_DEVICE
#undef DEFINE_MEASUREMENT_GATE_UPDATE

template <typename Accum>
struct MeasurementWeights {
    Accum zero = 0;
    Accum one = 0;

    KOKKOS_INLINE_FUNCTION void operator+=(const MeasurementWeights& other) {
        zero += other.zero;
        one += other.one;
    }
};

template <Precision Prec, ExecutionSpace Space>
MeasurementWeights<double> measurement_weights(const DensityMatrix<Prec, Space>& dm,
                                               std::uint64_t target_mask) {
    const auto raw = dm._raw;
    using Accum = DeviceReductionFloat<Space>;
    MeasurementWeights<Accum> weights;
    Kokkos::parallel_reduce(
        "density_matrix_measurement_weights",
        Kokkos::RangePolicy<SpaceType<Space>>(0, dm.dim()),
        KOKKOS_LAMBDA(std::uint64_t i, MeasurementWeights<Accum>& local) {
            const Accum weight = static_cast<Accum>(raw(i, i).real());
            if (i & target_mask)
                local.one += weight;
            else
                local.zero += weight;
        },
        weights);
    return {static_cast<double>(weights.zero), static_cast<double>(weights.one)};
}

#define DEFINE_MEASUREMENT_GATE_DM_UPDATE(Space)                                             \
    template <Precision Prec>                                                                \
    void MeasurementGateImpl<Prec>::update_quantum_state(                                    \
        ExecutionContextDensityMatrix<Prec, Space>& context) const {                         \
        this->check_qubit_mask_within_bounds(*context.state);                                \
        if (context.classical_register->register_size() <= _classical_bit_index) {           \
            throw std::runtime_error(                                                        \
                "MeasurementGate::update_quantum_state(): classical register size is too "   \
                "small for the requested classical bit index.");                             \
        }                                                                                    \
        auto& dm = *context.state;                                                           \
        const auto [p0, p1] = measurement_weights(dm, this->_target_mask);                   \
        const double total = p0 + p1;                                                        \
        if (!std::isfinite(total) || total <= 0. || p0 < 0. || p1 < 0.) {                    \
            throw std::runtime_error(                                                        \
                "Measurement requires finite nonnegative outcome "                           \
                "weights and a positive trace.");                                            \
        }                                                                                    \
        const double zero_probability = std::clamp(p0 / total, 0., 1.);                      \
        const bool measured_zero =                                                           \
            std::bernoulli_distribution(zero_probability)(*context.random_engine);           \
        const double probability = measured_zero ? p0 : p1;                                  \
        measurement_projection(this->_target_mask, !measured_zero, _reset, probability, dm); \
        (*context.classical_register)[_classical_bit_index] = !measured_zero;                \
    }
DEFINE_MEASUREMENT_GATE_DM_UPDATE(ExecutionSpace::Host)
DEFINE_MEASUREMENT_GATE_DM_UPDATE(ExecutionSpace::HostSerial)
#ifdef SCALUQ_USE_DEVICE
DEFINE_MEASUREMENT_GATE_DM_UPDATE(ExecutionSpace::Default)
#endif  // SCALUQ_USE_DEVICE
#undef DEFINE_MEASUREMENT_GATE_DM_UPDATE
template class MeasurementGateImpl<Prec>;

template <Precision Prec>
std::shared_ptr<const MeasurementGateImpl<Prec>> GetGateFromJson<MeasurementGateImpl<Prec>>::get(
    const Json& j) {
    const bool reset = j.contains("reset") ? j.at("reset").get<bool>() : false;
    return std::make_shared<const MeasurementGateImpl<Prec>>(
        vector_to_mask(j.at("target").get<std::vector<std::uint64_t>>()),
        j.at("classical_bit").get<std::uint64_t>(),
        reset);
}
template struct GetGateFromJson<MeasurementGateImpl<Prec>>;

}  // namespace scaluq::internal
