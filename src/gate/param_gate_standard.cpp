#include <scaluq/gate/param_gate_standard.hpp>
#include <scaluq/prec_space.hpp>

#include "update_ops.hpp"
#include "update_ops_matrix_fixed.hpp"

namespace scaluq::internal {
template <Precision Prec>
ComplexMatrix ParamRXGateImpl<Prec>::get_matrix(double param) const {
    double angle = static_cast<double>(this->_pcoef) * param;
    double half_angle = angle / 2;
    ComplexMatrix mat(2, 2);
    mat << std::cos(half_angle), StdComplex(0, -std::sin(half_angle)),
        StdComplex(0, -std::sin(half_angle)), std::cos(half_angle);
    return mat;
}
template <Precision Prec>
std::string ParamRXGateImpl<Prec>::to_string(const std::string& indent) const {
    std::ostringstream ss;
    ss << indent << "Gate Type: ParamRX\n";
    ss << this->get_qubit_info_as_string(indent);
    return ss.str();
}
template <Precision Prec>
void ParamRXGateImpl<Prec>::update_quantum_state(
    ExecutionContext<Prec, ExecutionSpace::Host>& context, double param) const {
    this->check_qubit_mask_within_bounds(*context.state);
    rx_gate(this->_target_mask,
            this->_control_mask,
            this->_control_value_mask,
            this->_pcoef * static_cast<Float<Prec>>(param),
            *context.state);
}
template <Precision Prec>
void ParamRXGateImpl<Prec>::update_quantum_state(
    ExecutionContextBatched<Prec, ExecutionSpace::Host>& context,
    const std::vector<double>& params) const {
    this->check_qubit_mask_within_bounds(*context.states);
    std::vector<Float<Prec>> params_prec(params.size());
    std::ranges::transform(
        params, params_prec.begin(), [](double p) { return static_cast<Float<Prec>>(p); });
    Kokkos::View<Float<Prec>*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> params_view_host(
        params_prec.data(), params_prec.size());
    Kokkos::View<Float<Prec>*, Kokkos::HostSpace> params_view("params_view", params.size());
    Kokkos::deep_copy(params_view, params_view_host);
    rx_gate(this->_target_mask,
            this->_control_mask,
            this->_control_value_mask,
            this->_pcoef,
            params_view,
            *context.states);
}
template <Precision Prec>
void ParamRXGateImpl<Prec>::update_quantum_state(
    ExecutionContext<Prec, ExecutionSpace::HostSerial>& context, double param) const {
    this->check_qubit_mask_within_bounds(*context.state);
    rx_gate(this->_target_mask,
            this->_control_mask,
            this->_control_value_mask,
            this->_pcoef * static_cast<Float<Prec>>(param),
            *context.state);
}
template <Precision Prec>
void ParamRXGateImpl<Prec>::update_quantum_state(
    ExecutionContextBatched<Prec, ExecutionSpace::HostSerial>& context,
    const std::vector<double>& params) const {
    this->check_qubit_mask_within_bounds(*context.states);
    std::vector<Float<Prec>> params_prec(params.size());
    std::ranges::transform(
        params, params_prec.begin(), [](double p) { return static_cast<Float<Prec>>(p); });
    Kokkos::View<Float<Prec>*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> params_view_host(
        params_prec.data(), params_prec.size());
    Kokkos::View<Float<Prec>*, Kokkos::HostSpace> params_view("params_view", params.size());
    Kokkos::deep_copy(params_view, params_view_host);
    rx_gate(this->_target_mask,
            this->_control_mask,
            this->_control_value_mask,
            this->_pcoef,
            params_view,
            *context.states);
}
#ifdef SCALUQ_USE_DEVICE
template <Precision Prec>
void ParamRXGateImpl<Prec>::update_quantum_state(
    ExecutionContext<Prec, ExecutionSpace::Default>& context, double param) const {
    this->check_qubit_mask_within_bounds(*context.state);
    rx_gate(this->_target_mask,
            this->_control_mask,
            this->_control_value_mask,
            this->_pcoef * static_cast<Float<Prec>>(param),
            *context.state);
}
template <Precision Prec>
void ParamRXGateImpl<Prec>::update_quantum_state(
    ExecutionContextBatched<Prec, ExecutionSpace::Default>& context,
    const std::vector<double>& params) const {
    this->check_qubit_mask_within_bounds(*context.states);
    std::vector<Float<Prec>> params_prec(params.size());
    std::ranges::transform(
        params, params_prec.begin(), [](double p) { return static_cast<Float<Prec>>(p); });
    Kokkos::View<Float<Prec>*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> params_view_host(
        params_prec.data(), params_prec.size());
    Kokkos::View<Float<Prec>*, Kokkos::DefaultExecutionSpace> params_view("params_view",
                                                                          params.size());
    Kokkos::deep_copy(params_view, params_view_host);
    rx_gate(this->_target_mask,
            this->_control_mask,
            this->_control_value_mask,
            this->_pcoef,
            params_view,
            *context.states);
}
#endif  // SCALUQ_USE_DEVICE

#define DEFINE_PARAM_ROTATION_DM_UPDATE(Impl, func, Space)                                     \
    template <Precision Prec>                                                                  \
    void Impl<Prec>::update_quantum_state(ExecutionContextDensityMatrix<Prec, Space>& context, \
                                          double param) const {                                \
        this->check_qubit_mask_within_bounds(*context.state);                                  \
        func(this->_target_mask,                                                               \
             this->_control_mask,                                                              \
             this->_control_value_mask,                                                        \
             this->_pcoef* static_cast<Float<Prec>>(param),                                    \
             *context.state);                                                                  \
    }
#ifdef SCALUQ_USE_DEVICE
#define DEFINE_PARAM_ROTATION_DM_UPDATE_ALL(Impl, func)                     \
    DEFINE_PARAM_ROTATION_DM_UPDATE(Impl, func, ExecutionSpace::Host)       \
    DEFINE_PARAM_ROTATION_DM_UPDATE(Impl, func, ExecutionSpace::HostSerial) \
    DEFINE_PARAM_ROTATION_DM_UPDATE(Impl, func, ExecutionSpace::Default)
#else
#define DEFINE_PARAM_ROTATION_DM_UPDATE_ALL(Impl, func)               \
    DEFINE_PARAM_ROTATION_DM_UPDATE(Impl, func, ExecutionSpace::Host) \
    DEFINE_PARAM_ROTATION_DM_UPDATE(Impl, func, ExecutionSpace::HostSerial)
#endif
DEFINE_PARAM_ROTATION_DM_UPDATE_ALL(ParamRXGateImpl, rx_gate)
template class ParamRXGateImpl<Prec>;

template <Precision Prec>
ComplexMatrix ParamRYGateImpl<Prec>::get_matrix(double param) const {
    double angle = static_cast<double>(this->_pcoef) * param;
    double half_angle = angle / 2;
    ComplexMatrix mat(2, 2);
    mat << std::cos(half_angle), -std::sin(half_angle), std::sin(half_angle), std::cos(half_angle);
    return mat;
}
template <Precision Prec>
std::string ParamRYGateImpl<Prec>::to_string(const std::string& indent) const {
    std::ostringstream ss;
    ss << indent << "Gate Type: ParamRY\n";
    ss << this->get_qubit_info_as_string(indent);
    return ss.str();
}
template <Precision Prec>
void ParamRYGateImpl<Prec>::update_quantum_state(
    ExecutionContext<Prec, ExecutionSpace::Host>& context, double param) const {
    this->check_qubit_mask_within_bounds(*context.state);
    ry_gate(this->_target_mask,
            this->_control_mask,
            this->_control_value_mask,
            this->_pcoef * static_cast<Float<Prec>>(param),
            *context.state);
}
template <Precision Prec>
void ParamRYGateImpl<Prec>::update_quantum_state(
    ExecutionContextBatched<Prec, ExecutionSpace::Host>& context,
    const std::vector<double>& params) const {
    this->check_qubit_mask_within_bounds(*context.states);
    std::vector<Float<Prec>> params_prec(params.size());
    std::ranges::transform(
        params, params_prec.begin(), [](double p) { return static_cast<Float<Prec>>(p); });
    Kokkos::View<Float<Prec>*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> params_view_host(
        params_prec.data(), params_prec.size());
    Kokkos::View<Float<Prec>*, Kokkos::HostSpace> params_view("params_view", params.size());
    Kokkos::deep_copy(params_view, params_view_host);
    ry_gate(this->_target_mask,
            this->_control_mask,
            this->_control_value_mask,
            this->_pcoef,
            params_view,
            *context.states);
}
template <Precision Prec>
void ParamRYGateImpl<Prec>::update_quantum_state(
    ExecutionContext<Prec, ExecutionSpace::HostSerial>& context, double param) const {
    this->check_qubit_mask_within_bounds(*context.state);
    ry_gate(this->_target_mask,
            this->_control_mask,
            this->_control_value_mask,
            this->_pcoef * static_cast<Float<Prec>>(param),
            *context.state);
}
template <Precision Prec>
void ParamRYGateImpl<Prec>::update_quantum_state(
    ExecutionContextBatched<Prec, ExecutionSpace::HostSerial>& context,
    const std::vector<double>& params) const {
    this->check_qubit_mask_within_bounds(*context.states);
    std::vector<Float<Prec>> params_prec(params.size());
    std::ranges::transform(
        params, params_prec.begin(), [](double p) { return static_cast<Float<Prec>>(p); });
    Kokkos::View<Float<Prec>*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> params_view_host(
        params_prec.data(), params_prec.size());
    Kokkos::View<Float<Prec>*, Kokkos::HostSpace> params_view("params_view", params.size());
    Kokkos::deep_copy(params_view, params_view_host);
    ry_gate(this->_target_mask,
            this->_control_mask,
            this->_control_value_mask,
            this->_pcoef,
            params_view,
            *context.states);
}
#ifdef SCALUQ_USE_DEVICE
template <Precision Prec>
void ParamRYGateImpl<Prec>::update_quantum_state(
    ExecutionContext<Prec, ExecutionSpace::Default>& context, double param) const {
    this->check_qubit_mask_within_bounds(*context.state);
    ry_gate(this->_target_mask,
            this->_control_mask,
            this->_control_value_mask,
            this->_pcoef * static_cast<Float<Prec>>(param),
            *context.state);
}
template <Precision Prec>
void ParamRYGateImpl<Prec>::update_quantum_state(
    ExecutionContextBatched<Prec, ExecutionSpace::Default>& context,
    const std::vector<double>& params) const {
    this->check_qubit_mask_within_bounds(*context.states);
    std::vector<Float<Prec>> params_prec(params.size());
    std::ranges::transform(
        params, params_prec.begin(), [](double p) { return static_cast<Float<Prec>>(p); });
    Kokkos::View<Float<Prec>*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> params_view_host(
        params_prec.data(), params_prec.size());
    Kokkos::View<Float<Prec>*, Kokkos::DefaultExecutionSpace> params_view("params_view",
                                                                          params.size());
    Kokkos::deep_copy(params_view, params_view_host);
    ry_gate(this->_target_mask,
            this->_control_mask,
            this->_control_value_mask,
            this->_pcoef,
            params_view,
            *context.states);
}
#endif  // SCALUQ_USE_DEVICE
DEFINE_PARAM_ROTATION_DM_UPDATE_ALL(ParamRYGateImpl, ry_gate)
template class ParamRYGateImpl<Prec>;

template <Precision Prec>
ComplexMatrix ParamRZGateImpl<Prec>::get_matrix(double param) const {
    double angle = static_cast<double>(this->_pcoef) * param;
    double half_angle = angle / 2;
    ComplexMatrix mat(2, 2);
    mat << std::exp(StdComplex(0, -half_angle)), 0, 0, std::exp(StdComplex(0, half_angle));
    return mat;
}
template <Precision Prec>
std::string ParamRZGateImpl<Prec>::to_string(const std::string& indent) const {
    std::ostringstream ss;
    ss << indent << "Gate Type: ParamRZ\n";
    ss << this->get_qubit_info_as_string(indent);
    return ss.str();
}
template <Precision Prec>
void ParamRZGateImpl<Prec>::update_quantum_state(
    ExecutionContext<Prec, ExecutionSpace::Host>& context, double param) const {
    this->check_qubit_mask_within_bounds(*context.state);
    rz_gate(this->_target_mask,
            this->_control_mask,
            this->_control_value_mask,
            this->_pcoef * static_cast<Float<Prec>>(param),
            *context.state);
}
template <Precision Prec>
void ParamRZGateImpl<Prec>::update_quantum_state(
    ExecutionContextBatched<Prec, ExecutionSpace::Host>& context,
    const std::vector<double>& params) const {
    this->check_qubit_mask_within_bounds(*context.states);
    std::vector<Float<Prec>> params_prec(params.size());
    std::ranges::transform(
        params, params_prec.begin(), [](double p) { return static_cast<Float<Prec>>(p); });
    Kokkos::View<Float<Prec>*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> params_view_host(
        params_prec.data(), params_prec.size());
    Kokkos::View<Float<Prec>*, Kokkos::HostSpace> params_view("params_view", params.size());
    Kokkos::deep_copy(params_view, params_view_host);
    rz_gate(this->_target_mask,
            this->_control_mask,
            this->_control_value_mask,
            this->_pcoef,
            params_view,
            *context.states);
}
template <Precision Prec>
void ParamRZGateImpl<Prec>::update_quantum_state(
    ExecutionContext<Prec, ExecutionSpace::HostSerial>& context, double param) const {
    this->check_qubit_mask_within_bounds(*context.state);
    rz_gate(this->_target_mask,
            this->_control_mask,
            this->_control_value_mask,
            this->_pcoef * static_cast<Float<Prec>>(param),
            *context.state);
}
template <Precision Prec>
void ParamRZGateImpl<Prec>::update_quantum_state(
    ExecutionContextBatched<Prec, ExecutionSpace::HostSerial>& context,
    const std::vector<double>& params) const {
    this->check_qubit_mask_within_bounds(*context.states);
    std::vector<Float<Prec>> params_prec(params.size());
    std::ranges::transform(
        params, params_prec.begin(), [](double p) { return static_cast<Float<Prec>>(p); });
    Kokkos::View<Float<Prec>*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> params_view_host(
        params_prec.data(), params_prec.size());
    Kokkos::View<Float<Prec>*, Kokkos::HostSpace> params_view("params_view", params.size());
    Kokkos::deep_copy(params_view, params_view_host);
    rz_gate(this->_target_mask,
            this->_control_mask,
            this->_control_value_mask,
            this->_pcoef,
            params_view,
            *context.states);
}
#ifdef SCALUQ_USE_DEVICE
template <Precision Prec>
void ParamRZGateImpl<Prec>::update_quantum_state(
    ExecutionContext<Prec, ExecutionSpace::Default>& context, double param) const {
    this->check_qubit_mask_within_bounds(*context.state);
    rz_gate(this->_target_mask,
            this->_control_mask,
            this->_control_value_mask,
            this->_pcoef * static_cast<Float<Prec>>(param),
            *context.state);
}
template <Precision Prec>
void ParamRZGateImpl<Prec>::update_quantum_state(
    ExecutionContextBatched<Prec, ExecutionSpace::Default>& context,
    const std::vector<double>& params) const {
    this->check_qubit_mask_within_bounds(*context.states);
    std::vector<Float<Prec>> params_prec(params.size());
    std::ranges::transform(
        params, params_prec.begin(), [](double p) { return static_cast<Float<Prec>>(p); });
    Kokkos::View<Float<Prec>*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> params_view_host(
        params_prec.data(), params_prec.size());
    Kokkos::View<Float<Prec>*, Kokkos::DefaultExecutionSpace> params_view("params_view",
                                                                          params.size());
    Kokkos::deep_copy(params_view, params_view_host);
    rz_gate(this->_target_mask,
            this->_control_mask,
            this->_control_value_mask,
            this->_pcoef,
            params_view,
            *context.states);
}
#endif  // SCALUQ_USE_DEVICE
DEFINE_PARAM_ROTATION_DM_UPDATE_ALL(ParamRZGateImpl, rz_gate)
template class ParamRZGateImpl<Prec>;
#undef DEFINE_PARAM_ROTATION_DM_UPDATE_ALL
#undef DEFINE_PARAM_ROTATION_DM_UPDATE

#define DECLARE_GET_FROM_JSON(Impl)                                                          \
    template <Precision Prec>                                                                \
    std::shared_ptr<const Impl<Prec>> GetParamGateFromJson<Impl<Prec>>::get(const Json& j) { \
        auto controls = j.at("control").get<std::vector<std::uint64_t>>();                   \
        auto control_values = j.at("control_value").get<std::vector<std::uint64_t>>();       \
        return std::make_shared<const Impl<Prec>>(                                           \
            vector_to_mask(j.at("target").get<std::vector<std::uint64_t>>()),                \
            vector_to_mask(controls),                                                        \
            vector_to_mask(controls, control_values),                                        \
            static_cast<Float<Prec>>(j.at("param_coef").get<double>()));                     \
    }                                                                                        \
    template struct GetParamGateFromJson<Impl<Prec>>;

DECLARE_GET_FROM_JSON(ParamRXGateImpl)
DECLARE_GET_FROM_JSON(ParamRYGateImpl)
DECLARE_GET_FROM_JSON(ParamRZGateImpl)
}  // namespace scaluq::internal
