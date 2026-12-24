#include <bit>
#include <scaluq/gate/gate_standard.hpp>
#include <scaluq/prec_space.hpp>

#include "update_ops.hpp"
#include "update_ops_matrix_1x1.hpp"
#include "update_ops_matrix_2x2.hpp"

namespace scaluq::internal {
template <Precision Prec>
ComplexMatrix IGateImpl<Prec>::get_matrix() const {
    return ComplexMatrix::Identity(1, 1);
}
template <Precision Prec>
std::string IGateImpl<Prec>::to_string(const std::string& indent) const {
    std::ostringstream ss;
    ss << indent << "Gate Type: I\n";
    ss << this->get_qubit_info_as_string(indent);
    return ss.str();
}
#define DEFINE_I_GATE_UPDATE(ContextClass, state_member, Space)                            \
    template <Precision Prec>                                                              \
    void IGateImpl<Prec>::update_quantum_state(ContextClass<Prec, Space>& context) const { \
        i_gate(this->_target_mask,                                                         \
               this->_control_mask,                                                        \
               this->_control_value_mask,                                                  \
               *context.state_member);                                                     \
    }
DEFINE_I_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Host)
DEFINE_I_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Host)
DEFINE_I_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::HostSerial)
DEFINE_I_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::HostSerial)
#ifdef SCALUQ_USE_DEVICE
DEFINE_I_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Default)
DEFINE_I_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Default)
#endif  // SCALUQ_USE_DEVICE
#undef DEFINE_I_GATE_UPDATE
template <Precision Prec>
void IGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Host>& ctx) const {
    i_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
template <Precision Prec>
void IGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::HostSerial>& ctx) const {
    i_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
#ifdef SCALUQ_USE_DEVICE
template <Precision Prec>
void IGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Default>& ctx) const {
    i_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
#endif  // SCALUQ_USE_DEVICE

template class IGateImpl<Prec>;

template <Precision Prec>
ComplexMatrix GlobalPhaseGateImpl<Prec>::get_matrix() const {
    return ComplexMatrix::Identity(1, 1) * std::exp(StdComplex(0, static_cast<double>(_phase)));
}
template <Precision Prec>
std::string GlobalPhaseGateImpl<Prec>::to_string(const std::string& indent) const {
    std::ostringstream ss;
    ss << indent << "Gate Type: GlobalPhase\n";
    ss << indent << "  Phase: " << static_cast<double>(_phase) << "\n";
    ss << this->get_qubit_info_as_string(indent);
    return ss.str();
}
#define DEFINE_GLOBAL_PHASE_GATE_UPDATE(ContextClass, state_member, Space)                   \
    template <Precision Prec>                                                                \
    void GlobalPhaseGateImpl<Prec>::update_quantum_state(ContextClass<Prec, Space>& context) \
        const {                                                                              \
        this->check_qubit_mask_within_bounds(*context.state_member);                         \
        global_phase_gate(this->_target_mask,                                                \
                          this->_control_mask,                                               \
                          this->_control_value_mask,                                         \
                          this->_phase,                                                      \
                          *context.state_member);                                            \
    }
DEFINE_GLOBAL_PHASE_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Host)
DEFINE_GLOBAL_PHASE_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Host)
DEFINE_GLOBAL_PHASE_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::HostSerial)
DEFINE_GLOBAL_PHASE_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::HostSerial)
#ifdef SCALUQ_USE_DEVICE
DEFINE_GLOBAL_PHASE_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Default)
DEFINE_GLOBAL_PHASE_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Default)
#endif  // SCALUQ_USE_DEVICE
#undef DEFINE_GLOBAL_PHASE_GATE_UPDATE
template <Precision Prec>
void GlobalPhaseGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Host>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    global_phase_gate(this->_target_mask,
                      this->_control_mask,
                      this->_control_value_mask,
                      this->_phase,
                      *ctx.state);
}
template <Precision Prec>
void GlobalPhaseGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::HostSerial>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    global_phase_gate(this->_target_mask,
                      this->_control_mask,
                      this->_control_value_mask,
                      this->_phase,
                      *ctx.state);
}
#ifdef SCALUQ_USE_DEVICE
template <Precision Prec>
void GlobalPhaseGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Default>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    global_phase_gate(this->_target_mask,
                      this->_control_mask,
                      this->_control_value_mask,
                      this->_phase,
                      *ctx.state);
}
#endif  // SCALUQ_USE_DEVICE

template class GlobalPhaseGateImpl<Prec>;

template <Precision Prec>
ComplexMatrix XGateImpl<Prec>::get_matrix() const {
    ComplexMatrix mat(2, 2);
    mat << 0, 1, 1, 0;
    return mat;
}
template <Precision Prec>
std::string XGateImpl<Prec>::to_string(const std::string& indent) const {
    std::ostringstream ss;
    ss << indent << "Gate Type: X\n";
    ss << this->get_qubit_info_as_string(indent);
    return ss.str();
}
#define DEFINE_X_GATE_UPDATE(ContextClass, state_member, Space)                            \
    template <Precision Prec>                                                              \
    void XGateImpl<Prec>::update_quantum_state(ContextClass<Prec, Space>& context) const { \
        this->check_qubit_mask_within_bounds(*context.state_member);                       \
        x_gate(this->_target_mask,                                                         \
               this->_control_mask,                                                        \
               this->_control_value_mask,                                                  \
               *context.state_member);                                                     \
    }
DEFINE_X_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Host)
DEFINE_X_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Host)
DEFINE_X_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::HostSerial)
DEFINE_X_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::HostSerial)
#ifdef SCALUQ_USE_DEVICE
DEFINE_X_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Default)
DEFINE_X_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Default)
#endif  // SCALUQ_USE_DEVICE
#undef DEFINE_X_GATE_UPDATE
template <Precision Prec>
void XGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Host>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    x_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
template <Precision Prec>
void XGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::HostSerial>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    x_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
#ifdef SCALUQ_USE_DEVICE
template <Precision Prec>
void XGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Default>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    x_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
#endif  // SCALUQ_USE_DEVICE

template class XGateImpl<Prec>;

template <Precision Prec>
ComplexMatrix YGateImpl<Prec>::get_matrix() const {
    ComplexMatrix mat(2, 2);
    mat << 0, StdComplex(0, -1), StdComplex(0, 1), 0;
    return mat;
}
template <Precision Prec>
std::string YGateImpl<Prec>::to_string(const std::string& indent) const {
    std::ostringstream ss;
    ss << indent << "Gate Type: Y\n";
    ss << this->get_qubit_info_as_string(indent);
    return ss.str();
}
#define DEFINE_Y_GATE_UPDATE(ContextClass, state_member, Space)                            \
    template <Precision Prec>                                                              \
    void YGateImpl<Prec>::update_quantum_state(ContextClass<Prec, Space>& context) const { \
        this->check_qubit_mask_within_bounds(*context.state_member);                       \
        y_gate(this->_target_mask,                                                         \
               this->_control_mask,                                                        \
               this->_control_value_mask,                                                  \
               *context.state_member);                                                     \
    }
DEFINE_Y_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Host)
DEFINE_Y_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Host)
DEFINE_Y_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::HostSerial)
DEFINE_Y_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::HostSerial)
#ifdef SCALUQ_USE_DEVICE
DEFINE_Y_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Default)
DEFINE_Y_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Default)
#endif  // SCALUQ_USE_DEVICE
#undef DEFINE_Y_GATE_UPDATE
template <Precision Prec>
void YGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Host>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    y_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
template <Precision Prec>
void YGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::HostSerial>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    y_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
#ifdef SCALUQ_USE_DEVICE
template <Precision Prec>
void YGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Default>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    y_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
#endif  // SCALUQ_USE_DEVICE

template class YGateImpl<Prec>;

template <Precision Prec>
ComplexMatrix ZGateImpl<Prec>::get_matrix() const {
    ComplexMatrix mat(2, 2);
    mat << 1, 0, 0, -1;
    return mat;
}
template <Precision Prec>
std::string ZGateImpl<Prec>::to_string(const std::string& indent) const {
    std::ostringstream ss;
    ss << indent << "Gate Type: Z\n";
    ss << this->get_qubit_info_as_string(indent);
    return ss.str();
}
#define DEFINE_Z_GATE_UPDATE(ContextClass, state_member, Space)                            \
    template <Precision Prec>                                                              \
    void ZGateImpl<Prec>::update_quantum_state(ContextClass<Prec, Space>& context) const { \
        this->check_qubit_mask_within_bounds(*context.state_member);                       \
        z_gate(this->_target_mask,                                                         \
               this->_control_mask,                                                        \
               this->_control_value_mask,                                                  \
               *context.state_member);                                                     \
    }
DEFINE_Z_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Host)
DEFINE_Z_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Host)
DEFINE_Z_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::HostSerial)
DEFINE_Z_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::HostSerial)
#ifdef SCALUQ_USE_DEVICE
DEFINE_Z_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Default)
DEFINE_Z_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Default)
#endif  // SCALUQ_USE_DEVICE
#undef DEFINE_Z_GATE_UPDATE
template <Precision Prec>
void ZGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Host>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    z_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
template <Precision Prec>
void ZGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::HostSerial>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    z_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
#ifdef SCALUQ_USE_DEVICE
template <Precision Prec>
void ZGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Default>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    z_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
#endif  // SCALUQ_USE_DEVICE

template class ZGateImpl<Prec>;

template <Precision Prec>
ComplexMatrix HGateImpl<Prec>::get_matrix() const {
    ComplexMatrix mat(2, 2);
    mat << 1, 1, 1, -1;
    mat /= Kokkos::numbers::sqrt2;
    return mat;
}
template <Precision Prec>
std::string HGateImpl<Prec>::to_string(const std::string& indent) const {
    std::ostringstream ss;
    ss << indent << "Gate Type: H\n";
    ss << this->get_qubit_info_as_string(indent);
    return ss.str();
}
#define DEFINE_H_GATE_UPDATE(ContextClass, state_member, Space)                            \
    template <Precision Prec>                                                              \
    void HGateImpl<Prec>::update_quantum_state(ContextClass<Prec, Space>& context) const { \
        this->check_qubit_mask_within_bounds(*context.state_member);                       \
        h_gate(this->_target_mask,                                                         \
               this->_control_mask,                                                        \
               this->_control_value_mask,                                                  \
               *context.state_member);                                                     \
    }
DEFINE_H_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Host)
DEFINE_H_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Host)
DEFINE_H_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::HostSerial)
DEFINE_H_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::HostSerial)
#ifdef SCALUQ_USE_DEVICE
DEFINE_H_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Default)
DEFINE_H_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Default)
#endif  // SCALUQ_USE_DEVICE
#undef DEFINE_H_GATE_UPDATE
template <Precision Prec>
void HGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Host>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    h_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
template <Precision Prec>
void HGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::HostSerial>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    h_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
#ifdef SCALUQ_USE_DEVICE
template <Precision Prec>
void HGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Default>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    h_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
#endif  // SCALUQ_USE_DEVICE

template class HGateImpl<Prec>;

template <Precision Prec>
ComplexMatrix SGateImpl<Prec>::get_matrix() const {
    ComplexMatrix mat(2, 2);
    mat << 1, 0, 0, StdComplex(0, 1);
    return mat;
}
template <Precision Prec>
std::string SGateImpl<Prec>::to_string(const std::string& indent) const {
    std::ostringstream ss;
    ss << indent << "Gate Type: S\n";
    ss << this->get_qubit_info_as_string(indent);
    return ss.str();
}
#define DEFINE_S_GATE_UPDATE(ContextClass, state_member, Space)                            \
    template <Precision Prec>                                                              \
    void SGateImpl<Prec>::update_quantum_state(ContextClass<Prec, Space>& context) const { \
        this->check_qubit_mask_within_bounds(*context.state_member);                       \
        s_gate(this->_target_mask,                                                         \
               this->_control_mask,                                                        \
               this->_control_value_mask,                                                  \
               *context.state_member);                                                     \
    }
DEFINE_S_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Host)
DEFINE_S_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Host)
DEFINE_S_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::HostSerial)
DEFINE_S_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::HostSerial)
#ifdef SCALUQ_USE_DEVICE
DEFINE_S_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Default)
DEFINE_S_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Default)
#endif  // SCALUQ_USE_DEVICE
#undef DEFINE_S_GATE_UPDATE
template <Precision Prec>
void SGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Host>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    s_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
template <Precision Prec>
void SGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::HostSerial>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    s_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
#ifdef SCALUQ_USE_DEVICE
template <Precision Prec>
void SGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Default>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    s_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
#endif  // SCALUQ_USE_DEVICE

template class SGateImpl<Prec>;

template <Precision Prec>
ComplexMatrix SdagGateImpl<Prec>::get_matrix() const {
    ComplexMatrix mat(2, 2);
    mat << 1, 0, 0, StdComplex(0, -1);
    return mat;
}
template <Precision Prec>
std::string SdagGateImpl<Prec>::to_string(const std::string& indent) const {
    std::ostringstream ss;
    ss << indent << "Gate Type: Sdag\n";
    ss << this->get_qubit_info_as_string(indent);
    return ss.str();
}
#define DEFINE_S_DAG_GATE_UPDATE(ContextClass, state_member, Space)                           \
    template <Precision Prec>                                                                 \
    void SdagGateImpl<Prec>::update_quantum_state(ContextClass<Prec, Space>& context) const { \
        this->check_qubit_mask_within_bounds(*context.state_member);                          \
        sdag_gate(this->_target_mask,                                                         \
                  this->_control_mask,                                                        \
                  this->_control_value_mask,                                                  \
                  *context.state_member);                                                     \
    }
DEFINE_S_DAG_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Host)
DEFINE_S_DAG_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Host)
DEFINE_S_DAG_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::HostSerial)
DEFINE_S_DAG_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::HostSerial)
#ifdef SCALUQ_USE_DEVICE
DEFINE_S_DAG_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Default)
DEFINE_S_DAG_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Default)
#endif  // SCALUQ_USE_DEVICE
#undef DEFINE_S_DAG_GATE_UPDATE
template <Precision Prec>
void SdagGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Host>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    sdag_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
template <Precision Prec>
void SdagGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::HostSerial>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    sdag_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
#ifdef SCALUQ_USE_DEVICE
template <Precision Prec>
void SdagGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Default>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    sdag_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
#endif  // SCALUQ_USE_DEVICE

template class SdagGateImpl<Prec>;

template <Precision Prec>
ComplexMatrix TGateImpl<Prec>::get_matrix() const {
    ComplexMatrix mat(2, 2);
    mat << 1, 0, 0, StdComplex(1, 1) / Kokkos::numbers::sqrt2;
    return mat;
}
template <Precision Prec>
std::string TGateImpl<Prec>::to_string(const std::string& indent) const {
    std::ostringstream ss;
    ss << indent << "Gate Type: T\n";
    ss << this->get_qubit_info_as_string(indent);
    return ss.str();
}
#define DEFINE_T_GATE_UPDATE(ContextClass, state_member, Space)                            \
    template <Precision Prec>                                                              \
    void TGateImpl<Prec>::update_quantum_state(ContextClass<Prec, Space>& context) const { \
        this->check_qubit_mask_within_bounds(*context.state_member);                       \
        t_gate(this->_target_mask,                                                         \
               this->_control_mask,                                                        \
               this->_control_value_mask,                                                  \
               *context.state_member);                                                     \
    }
DEFINE_T_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Host)
DEFINE_T_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Host)
DEFINE_T_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::HostSerial)
DEFINE_T_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::HostSerial)
#ifdef SCALUQ_USE_DEVICE
DEFINE_T_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Default)
DEFINE_T_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Default)
#endif  // SCALUQ_USE_DEVICE
#undef DEFINE_T_GATE_UPDATE
template <Precision Prec>
void TGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Host>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    t_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
template <Precision Prec>
void TGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::HostSerial>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    t_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
#ifdef SCALUQ_USE_DEVICE
template <Precision Prec>
void TGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Default>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    t_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
#endif  // SCALUQ_USE_DEVICE

template class TGateImpl<Prec>;

template <Precision Prec>
ComplexMatrix TdagGateImpl<Prec>::get_matrix() const {
    ComplexMatrix mat(2, 2);
    mat << 1, 0, 0, StdComplex(1, -1) / Kokkos::numbers::sqrt2;
    return mat;
}
template <Precision Prec>
std::string TdagGateImpl<Prec>::to_string(const std::string& indent) const {
    std::ostringstream ss;
    ss << indent << "Gate Type: Tdag\n";
    ss << this->get_qubit_info_as_string(indent);
    return ss.str();
}
#define DEFINE_T_DAG_GATE_UPDATE(ContextClass, state_member, Space)                           \
    template <Precision Prec>                                                                 \
    void TdagGateImpl<Prec>::update_quantum_state(ContextClass<Prec, Space>& context) const { \
        this->check_qubit_mask_within_bounds(*context.state_member);                          \
        tdag_gate(this->_target_mask,                                                         \
                  this->_control_mask,                                                        \
                  this->_control_value_mask,                                                  \
                  *context.state_member);                                                     \
    }
DEFINE_T_DAG_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Host)
DEFINE_T_DAG_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Host)
DEFINE_T_DAG_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::HostSerial)
DEFINE_T_DAG_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::HostSerial)
#ifdef SCALUQ_USE_DEVICE
DEFINE_T_DAG_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Default)
DEFINE_T_DAG_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Default)
#endif  // SCALUQ_USE_DEVICE
#undef DEFINE_T_DAG_GATE_UPDATE
template <Precision Prec>
void TdagGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Host>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    tdag_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
template <Precision Prec>
void TdagGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::HostSerial>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    tdag_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
#ifdef SCALUQ_USE_DEVICE
template <Precision Prec>
void TdagGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Default>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    tdag_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
#endif  // SCALUQ_USE_DEVICE

template class TdagGateImpl<Prec>;

template <Precision Prec>
ComplexMatrix SqrtXGateImpl<Prec>::get_matrix() const {
    ComplexMatrix mat(2, 2);
    mat << StdComplex(.5, .5), StdComplex(.5, -.5), StdComplex(.5, -.5), StdComplex(.5, .5);
    return mat;
}
template <Precision Prec>
std::string SqrtXGateImpl<Prec>::to_string(const std::string& indent) const {
    std::ostringstream ss;
    ss << indent << "Gate Type: SqrtX\n";
    ss << this->get_qubit_info_as_string(indent);
    return ss.str();
}
#define DEFINE_SQRT_X_GATE_UPDATE(ContextClass, state_member, Space)                           \
    template <Precision Prec>                                                                  \
    void SqrtXGateImpl<Prec>::update_quantum_state(ContextClass<Prec, Space>& context) const { \
        this->check_qubit_mask_within_bounds(*context.state_member);                           \
        sqrtx_gate(this->_target_mask,                                                         \
                   this->_control_mask,                                                        \
                   this->_control_value_mask,                                                  \
                   *context.state_member);                                                     \
    }
DEFINE_SQRT_X_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Host)
DEFINE_SQRT_X_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Host)
DEFINE_SQRT_X_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::HostSerial)
DEFINE_SQRT_X_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::HostSerial)
#ifdef SCALUQ_USE_DEVICE
DEFINE_SQRT_X_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Default)
DEFINE_SQRT_X_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Default)
#endif  // SCALUQ_USE_DEVICE
#undef DEFINE_SQRT_X_GATE_UPDATE
template <Precision Prec>
void SqrtXGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Host>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    sqrtx_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
template <Precision Prec>
void SqrtXGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::HostSerial>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    sqrtx_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
#ifdef SCALUQ_USE_DEVICE
template <Precision Prec>
void SqrtXGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Default>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    sqrtx_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
#endif  // SCALUQ_USE_DEVICE

template class SqrtXGateImpl<Prec>;

template <Precision Prec>
ComplexMatrix SqrtXdagGateImpl<Prec>::get_matrix() const {
    ComplexMatrix mat(2, 2);
    mat << StdComplex(.5, -.5), StdComplex(.5, .5), StdComplex(.5, .5), StdComplex(.5, -.5);
    return mat;
}
template <Precision Prec>
std::string SqrtXdagGateImpl<Prec>::to_string(const std::string& indent) const {
    std::ostringstream ss;
    ss << indent << "Gate Type: SqrtXdag\n";
    ss << this->get_qubit_info_as_string(indent);
    return ss.str();
}
#define DEFINE_SQRT_XDAG_GATE_UPDATE(ContextClass, state_member, Space)                           \
    template <Precision Prec>                                                                     \
    void SqrtXdagGateImpl<Prec>::update_quantum_state(ContextClass<Prec, Space>& context) const { \
        this->check_qubit_mask_within_bounds(*context.state_member);                              \
        sqrtxdag_gate(this->_target_mask,                                                         \
                      this->_control_mask,                                                        \
                      this->_control_value_mask,                                                  \
                      *context.state_member);                                                     \
    }
DEFINE_SQRT_XDAG_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Host)
DEFINE_SQRT_XDAG_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Host)
DEFINE_SQRT_XDAG_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::HostSerial)
DEFINE_SQRT_XDAG_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::HostSerial)
#ifdef SCALUQ_USE_DEVICE
DEFINE_SQRT_XDAG_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Default)
DEFINE_SQRT_XDAG_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Default)
#endif  // SCALUQ_USE_DEVICE
#undef DEFINE_SQRT_XDAG_GATE_UPDATE
template <Precision Prec>
void SqrtXdagGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Host>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    sqrtxdag_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
template <Precision Prec>
void SqrtXdagGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::HostSerial>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    sqrtxdag_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
#ifdef SCALUQ_USE_DEVICE
template <Precision Prec>
void SqrtXdagGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Default>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    sqrtxdag_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
#endif  // SCALUQ_USE_DEVICE

template class SqrtXdagGateImpl<Prec>;

template <Precision Prec>
ComplexMatrix SqrtYGateImpl<Prec>::get_matrix() const {
    ComplexMatrix mat(2, 2);
    mat << StdComplex(.5, .5), StdComplex(-.5, -.5), StdComplex(.5, .5), StdComplex(.5, .5);
    return mat;
}
template <Precision Prec>
std::string SqrtYGateImpl<Prec>::to_string(const std::string& indent) const {
    std::ostringstream ss;
    ss << indent << "Gate Type: SqrtY\n";
    ss << this->get_qubit_info_as_string(indent);
    return ss.str();
}
#define DEFINE_SQRT_Y_GATE_UPDATE(ContextClass, state_member, Space)                           \
    template <Precision Prec>                                                                  \
    void SqrtYGateImpl<Prec>::update_quantum_state(ContextClass<Prec, Space>& context) const { \
        this->check_qubit_mask_within_bounds(*context.state_member);                           \
        sqrty_gate(this->_target_mask,                                                         \
                   this->_control_mask,                                                        \
                   this->_control_value_mask,                                                  \
                   *context.state_member);                                                     \
    }
DEFINE_SQRT_Y_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Host)
DEFINE_SQRT_Y_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Host)
DEFINE_SQRT_Y_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::HostSerial)
DEFINE_SQRT_Y_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::HostSerial)
#ifdef SCALUQ_USE_DEVICE
DEFINE_SQRT_Y_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Default)
DEFINE_SQRT_Y_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Default)
#endif  // SCALUQ_USE_DEVICE
#undef DEFINE_SQRT_Y_GATE_UPDATE
template <Precision Prec>
void SqrtYGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Host>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    sqrty_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
template <Precision Prec>
void SqrtYGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::HostSerial>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    sqrty_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
#ifdef SCALUQ_USE_DEVICE
template <Precision Prec>
void SqrtYGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Default>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    sqrty_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
#endif  // SCALUQ_USE_DEVICE

template class SqrtYGateImpl<Prec>;

template <Precision Prec>
ComplexMatrix SqrtYdagGateImpl<Prec>::get_matrix() const {
    ComplexMatrix mat(2, 2);
    mat << StdComplex(.5, -.5), StdComplex(.5, -.5), StdComplex(-.5, .5), StdComplex(.5, -.5);
    return mat;
}
template <Precision Prec>
std::string SqrtYdagGateImpl<Prec>::to_string(const std::string& indent) const {
    std::ostringstream ss;
    ss << indent << "Gate Type: SqrtYdag\n";
    ss << this->get_qubit_info_as_string(indent);
    return ss.str();
}
#define DEFINE_SQRT_YDAG_GATE_UPDATE(ContextClass, state_member, Space)                           \
    template <Precision Prec>                                                                     \
    void SqrtYdagGateImpl<Prec>::update_quantum_state(ContextClass<Prec, Space>& context) const { \
        this->check_qubit_mask_within_bounds(*context.state_member);                              \
        sqrtydag_gate(this->_target_mask,                                                         \
                      this->_control_mask,                                                        \
                      this->_control_value_mask,                                                  \
                      *context.state_member);                                                     \
    }
DEFINE_SQRT_YDAG_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Host)
DEFINE_SQRT_YDAG_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Host)
DEFINE_SQRT_YDAG_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::HostSerial)
DEFINE_SQRT_YDAG_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::HostSerial)
#ifdef SCALUQ_USE_DEVICE
DEFINE_SQRT_YDAG_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Default)
DEFINE_SQRT_YDAG_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Default)
#endif  // SCALUQ_USE_DEVICE
#undef DEFINE_SQRT_YDAG_GATE_UPDATE
template <Precision Prec>
void SqrtYdagGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Host>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    sqrtydag_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
template <Precision Prec>
void SqrtYdagGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::HostSerial>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    sqrtydag_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
#ifdef SCALUQ_USE_DEVICE
template <Precision Prec>
void SqrtYdagGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Default>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    sqrtydag_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
#endif  // SCALUQ_USE_DEVICE

template class SqrtYdagGateImpl<Prec>;

template <Precision Prec>
ComplexMatrix P0GateImpl<Prec>::get_matrix() const {
    ComplexMatrix mat(2, 2);
    mat << 1, 0, 0, 0;
    return mat;
}
template <Precision Prec>
std::string P0GateImpl<Prec>::to_string(const std::string& indent) const {
    std::ostringstream ss;
    ss << indent << "Gate Type: P0\n";
    ss << this->get_qubit_info_as_string(indent);
    return ss.str();
}
#define DEFINE_P0_GATE_UPDATE(ContextClass, state_member, Space)                            \
    template <Precision Prec>                                                               \
    void P0GateImpl<Prec>::update_quantum_state(ContextClass<Prec, Space>& context) const { \
        this->check_qubit_mask_within_bounds(*context.state_member);                        \
        p0_gate(this->_target_mask,                                                         \
                this->_control_mask,                                                        \
                this->_control_value_mask,                                                  \
                *context.state_member);                                                     \
    }
DEFINE_P0_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Host)
DEFINE_P0_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Host)
DEFINE_P0_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::HostSerial)
DEFINE_P0_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::HostSerial)
#ifdef SCALUQ_USE_DEVICE
DEFINE_P0_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Default)
DEFINE_P0_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Default)
#endif  // SCALUQ_USE_DEVICE
#undef DEFINE_P0_GATE_UPDATE
template <Precision Prec>
void P0GateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Host>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    p0_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
template <Precision Prec>
void P0GateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::HostSerial>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    p0_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
#ifdef SCALUQ_USE_DEVICE
template <Precision Prec>
void P0GateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Default>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    p0_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
#endif  // SCALUQ_USE_DEVICE

template class P0GateImpl<Prec>;

template <Precision Prec>
ComplexMatrix P1GateImpl<Prec>::get_matrix() const {
    ComplexMatrix mat(2, 2);
    mat << 0, 0, 0, 1;
    return mat;
}
template <Precision Prec>
std::string P1GateImpl<Prec>::to_string(const std::string& indent) const {
    std::ostringstream ss;
    ss << indent << "Gate Type: P1\n";
    ss << this->get_qubit_info_as_string(indent);
    return ss.str();
}
#define DEFINE_P1_GATE_UPDATE(ContextClass, state_member, Space)                            \
    template <Precision Prec>                                                               \
    void P1GateImpl<Prec>::update_quantum_state(ContextClass<Prec, Space>& context) const { \
        this->check_qubit_mask_within_bounds(*context.state_member);                        \
        p1_gate(this->_target_mask,                                                         \
                this->_control_mask,                                                        \
                this->_control_value_mask,                                                  \
                *context.state_member);                                                     \
    }
DEFINE_P1_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Host)
DEFINE_P1_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Host)
DEFINE_P1_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::HostSerial)
DEFINE_P1_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::HostSerial)
#ifdef SCALUQ_USE_DEVICE
DEFINE_P1_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Default)
DEFINE_P1_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Default)
#endif  // SCALUQ_USE_DEVICE
#undef DEFINE_P1_GATE_UPDATE
template <Precision Prec>
void P1GateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Host>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    p1_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
template <Precision Prec>
void P1GateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::HostSerial>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    p1_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
#ifdef SCALUQ_USE_DEVICE
template <Precision Prec>
void P1GateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Default>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    p1_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
#endif  // SCALUQ_USE_DEVICE

template class P1GateImpl<Prec>;

template <Precision Prec>
ComplexMatrix RXGateImpl<Prec>::get_matrix() const {
    ComplexMatrix mat(2, 2);
    double half_angle = static_cast<double>(this->_angle) / 2;
    mat << std::cos(half_angle), StdComplex(0, -std::sin(half_angle)),
        StdComplex(0, -std::sin(half_angle)), std::cos(half_angle);
    return mat;
}
template <Precision Prec>
std::string RXGateImpl<Prec>::to_string(const std::string& indent) const {
    std::ostringstream ss;
    ss << indent << "Gate Type: RX\n";
    ss << indent << "  Angle: " << static_cast<double>(this->_angle) << "\n";
    ss << this->get_qubit_info_as_string(indent);
    return ss.str();
}
#define DEFINE_RX_GATE_UPDATE(ContextClass, state_member, Space)                            \
    template <Precision Prec>                                                               \
    void RXGateImpl<Prec>::update_quantum_state(ContextClass<Prec, Space>& context) const { \
        this->check_qubit_mask_within_bounds(*context.state_member);                        \
        rx_gate(this->_target_mask,                                                         \
                this->_control_mask,                                                        \
                this->_control_value_mask,                                                  \
                this->_angle,                                                               \
                *context.state_member);                                                     \
    }
DEFINE_RX_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Host)
DEFINE_RX_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Host)
DEFINE_RX_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::HostSerial)
DEFINE_RX_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::HostSerial)
#ifdef SCALUQ_USE_DEVICE
DEFINE_RX_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Default)
DEFINE_RX_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Default)
#endif  // SCALUQ_USE_DEVICE
#undef DEFINE_RX_GATE_UPDATE
template <Precision Prec>
void RXGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Host>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    rx_gate(this->_target_mask,
            this->_control_mask,
            this->_control_value_mask,
            this->_angle,
            *ctx.state);
}
template <Precision Prec>
void RXGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::HostSerial>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    rx_gate(this->_target_mask,
            this->_control_mask,
            this->_control_value_mask,
            this->_angle,
            *ctx.state);
}
#ifdef SCALUQ_USE_DEVICE
template <Precision Prec>
void RXGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Default>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    rx_gate(this->_target_mask,
            this->_control_mask,
            this->_control_value_mask,
            this->_angle,
            *ctx.state);
}
#endif  // SCALUQ_USE_DEVICE

template class RXGateImpl<Prec>;

template <Precision Prec>
ComplexMatrix RYGateImpl<Prec>::get_matrix() const {
    ComplexMatrix mat(2, 2);
    double half_angle = static_cast<double>(this->_angle) / 2;
    mat << std::cos(half_angle), -std::sin(half_angle), std::sin(half_angle), std::cos(half_angle);
    return mat;
}
template <Precision Prec>
std::string RYGateImpl<Prec>::to_string(const std::string& indent) const {
    std::ostringstream ss;
    ss << indent << "Gate Type: RY\n";
    ss << indent << "  Angle: " << static_cast<double>(this->_angle) << "\n";
    ss << this->get_qubit_info_as_string(indent);
    return ss.str();
}
#define DEFINE_RY_GATE_UPDATE(ContextClass, state_member, Space)                            \
    template <Precision Prec>                                                               \
    void RYGateImpl<Prec>::update_quantum_state(ContextClass<Prec, Space>& context) const { \
        this->check_qubit_mask_within_bounds(*context.state_member);                        \
        ry_gate(this->_target_mask,                                                         \
                this->_control_mask,                                                        \
                this->_control_value_mask,                                                  \
                this->_angle,                                                               \
                *context.state_member);                                                     \
    }
DEFINE_RY_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Host)
DEFINE_RY_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Host)
DEFINE_RY_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::HostSerial)
DEFINE_RY_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::HostSerial)
#ifdef SCALUQ_USE_DEVICE
DEFINE_RY_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Default)
DEFINE_RY_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Default)
#endif  // SCALUQ_USE_DEVICE
#undef DEFINE_RY_GATE_UPDATE
template <Precision Prec>
void RYGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Host>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    ry_gate(this->_target_mask,
            this->_control_mask,
            this->_control_value_mask,
            this->_angle,
            *ctx.state);
}
template <Precision Prec>
void RYGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::HostSerial>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    ry_gate(this->_target_mask,
            this->_control_mask,
            this->_control_value_mask,
            this->_angle,
            *ctx.state);
}
#ifdef SCALUQ_USE_DEVICE
template <Precision Prec>
void RYGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Default>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    ry_gate(this->_target_mask,
            this->_control_mask,
            this->_control_value_mask,
            this->_angle,
            *ctx.state);
}
#endif  // SCALUQ_USE_DEVICE

template class RYGateImpl<Prec>;

template <Precision Prec>
ComplexMatrix RZGateImpl<Prec>::get_matrix() const {
    ComplexMatrix mat(2, 2);
    double half_angle = static_cast<double>(this->_angle) / 2;
    mat << std::exp(StdComplex(0, -half_angle)), 0, 0, std::exp(StdComplex(0, half_angle));
    return mat;
}
template <Precision Prec>
std::string RZGateImpl<Prec>::to_string(const std::string& indent) const {
    std::ostringstream ss;
    ss << indent << "Gate Type: RZ\n";
    ss << indent << "  Angle: " << static_cast<double>(this->_angle) << "\n";
    ss << this->get_qubit_info_as_string(indent);
    return ss.str();
}
#define DEFINE_RZ_GATE_UPDATE(ContextClass, state_member, Space)                            \
    template <Precision Prec>                                                               \
    void RZGateImpl<Prec>::update_quantum_state(ContextClass<Prec, Space>& context) const { \
        this->check_qubit_mask_within_bounds(*context.state_member);                        \
        rz_gate(this->_target_mask,                                                         \
                this->_control_mask,                                                        \
                this->_control_value_mask,                                                  \
                this->_angle,                                                               \
                *context.state_member);                                                     \
    }
DEFINE_RZ_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Host)
DEFINE_RZ_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Host)
DEFINE_RZ_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::HostSerial)
DEFINE_RZ_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::HostSerial)
#ifdef SCALUQ_USE_DEVICE
DEFINE_RZ_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Default)
DEFINE_RZ_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Default)
#endif  // SCALUQ_USE_DEVICE
#undef DEFINE_RZ_GATE_UPDATE
template <Precision Prec>
void RZGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Host>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    rz_gate(this->_target_mask,
            this->_control_mask,
            this->_control_value_mask,
            this->_angle,
            *ctx.state);
}
template <Precision Prec>
void RZGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::HostSerial>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    rz_gate(this->_target_mask,
            this->_control_mask,
            this->_control_value_mask,
            this->_angle,
            *ctx.state);
}
#ifdef SCALUQ_USE_DEVICE
template <Precision Prec>
void RZGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Default>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    rz_gate(this->_target_mask,
            this->_control_mask,
            this->_control_value_mask,
            this->_angle,
            *ctx.state);
}
#endif  // SCALUQ_USE_DEVICE

template class RZGateImpl<Prec>;

template <Precision Prec>
ComplexMatrix U1GateImpl<Prec>::get_matrix() const {
    ComplexMatrix mat(2, 2);
    mat << 1, 0, 0, std::exp(StdComplex(0, static_cast<double>(_lambda)));
    return mat;
}
template <Precision Prec>
std::string U1GateImpl<Prec>::to_string(const std::string& indent) const {
    std::ostringstream ss;
    ss << indent << "Gate Type: U1\n";
    ss << indent << "  Lambda: " << static_cast<double>(this->_lambda) << "\n";
    ss << this->get_qubit_info_as_string(indent);
    return ss.str();
}
#define DEFINE_U1_GATE_UPDATE(ContextClass, state_member, Space)                            \
    template <Precision Prec>                                                               \
    void U1GateImpl<Prec>::update_quantum_state(ContextClass<Prec, Space>& context) const { \
        this->check_qubit_mask_within_bounds(*context.state_member);                        \
        u1_gate(this->_target_mask,                                                         \
                this->_control_mask,                                                        \
                this->_control_value_mask,                                                  \
                this->_lambda,                                                              \
                *context.state_member);                                                     \
    }
DEFINE_U1_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Host)
DEFINE_U1_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Host)
DEFINE_U1_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::HostSerial)
DEFINE_U1_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::HostSerial)
#ifdef SCALUQ_USE_DEVICE
DEFINE_U1_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Default)
DEFINE_U1_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Default)
#endif  // SCALUQ_USE_DEVICE
#undef DEFINE_U1_GATE_UPDATE
template <Precision Prec>
void U1GateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Host>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    u1_gate(this->_target_mask,
            this->_control_mask,
            this->_control_value_mask,
            this->_lambda,
            *ctx.state);
}
template <Precision Prec>
void U1GateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::HostSerial>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    u1_gate(this->_target_mask,
            this->_control_mask,
            this->_control_value_mask,
            this->_lambda,
            *ctx.state);
}
#ifdef SCALUQ_USE_DEVICE
template <Precision Prec>
void U1GateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Default>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    u1_gate(this->_target_mask,
            this->_control_mask,
            this->_control_value_mask,
            this->_lambda,
            *ctx.state);
}
#endif  // SCALUQ_USE_DEVICE

template class U1GateImpl<Prec>;

template <Precision Prec>
ComplexMatrix U2GateImpl<Prec>::get_matrix() const {
    ComplexMatrix mat(2, 2);
    mat << std::cos(Kokkos::numbers::pi / 4.),
        -std::exp(StdComplex(0, static_cast<double>(_lambda))) * std::sin(Kokkos::numbers::pi / 4),
        std::exp(StdComplex(0, static_cast<double>(_phi))) * std::sin(Kokkos::numbers::pi / 4),
        std::exp(StdComplex(0, static_cast<double>(_phi))) *
            std::exp(StdComplex(0, static_cast<double>(_lambda))) *
            std::cos(Kokkos::numbers::pi / 4);
    return mat;
}
template <Precision Prec>
std::string U2GateImpl<Prec>::to_string(const std::string& indent) const {
    std::ostringstream ss;
    ss << indent << "Gate Type: U2\n";
    ss << indent << "  Phi: " << static_cast<double>(this->_phi) << "\n";
    ss << indent << "  Lambda: " << static_cast<double>(this->_lambda) << "\n";
    ss << this->get_qubit_info_as_string(indent);
    return ss.str();
}
#define DEFINE_U2_GATE_UPDATE(ContextClass, state_member, Space)                            \
    template <Precision Prec>                                                               \
    void U2GateImpl<Prec>::update_quantum_state(ContextClass<Prec, Space>& context) const { \
        this->check_qubit_mask_within_bounds(*context.state_member);                        \
        u2_gate(this->_target_mask,                                                         \
                this->_control_mask,                                                        \
                this->_control_value_mask,                                                  \
                this->_phi,                                                                 \
                this->_lambda,                                                              \
                *context.state_member);                                                     \
    }
DEFINE_U2_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Host)
DEFINE_U2_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Host)
DEFINE_U2_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::HostSerial)
DEFINE_U2_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::HostSerial)
#ifdef SCALUQ_USE_DEVICE
DEFINE_U2_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Default)
DEFINE_U2_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Default)
#endif  // SCALUQ_USE_DEVICE
#undef DEFINE_U2_GATE_UPDATE
template <Precision Prec>
void U2GateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Host>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    u2_gate(this->_target_mask,
            this->_control_mask,
            this->_control_value_mask,
            this->_phi,
            this->_lambda,
            *ctx.state);
}
template <Precision Prec>
void U2GateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::HostSerial>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    u2_gate(this->_target_mask,
            this->_control_mask,
            this->_control_value_mask,
            this->_phi,
            this->_lambda,
            *ctx.state);
}
#ifdef SCALUQ_USE_DEVICE
template <Precision Prec>
void U2GateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Default>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    u2_gate(this->_target_mask,
            this->_control_mask,
            this->_control_value_mask,
            this->_phi,
            this->_lambda,
            *ctx.state);
}
#endif  // SCALUQ_USE_DEVICE

template class U2GateImpl<Prec>;

template <Precision Prec>
ComplexMatrix U3GateImpl<Prec>::get_matrix() const {
    ComplexMatrix mat(2, 2);
    mat << std::cos(static_cast<double>(_theta) / 2),
        -std::exp(StdComplex(0, static_cast<double>(_lambda))) *
            std::sin(static_cast<double>(_theta) / 2),
        std::exp(StdComplex(0, static_cast<double>(_phi))) *
            std::sin(static_cast<double>(_theta) / 2),
        std::exp(StdComplex(0, static_cast<double>(_phi))) *
            std::exp(StdComplex(0, static_cast<double>(_lambda))) *
            std::cos(static_cast<double>(_theta) / 2);
    return mat;
}
template <Precision Prec>
std::string U3GateImpl<Prec>::to_string(const std::string& indent) const {
    std::ostringstream ss;
    ss << indent << "Gate Type: U3\n";
    ss << indent << "  Theta: " << static_cast<double>(this->_theta) << "\n";
    ss << indent << "  Phi: " << static_cast<double>(this->_phi) << "\n";
    ss << indent << "  Lambda: " << static_cast<double>(this->_lambda) << "\n";
    ss << this->get_qubit_info_as_string(indent);
    return ss.str();
}
#define DEFINE_U3_GATE_UPDATE(ContextClass, state_member, Space)                            \
    template <Precision Prec>                                                               \
    void U3GateImpl<Prec>::update_quantum_state(ContextClass<Prec, Space>& context) const { \
        this->check_qubit_mask_within_bounds(*context.state_member);                        \
        u3_gate(this->_target_mask,                                                         \
                this->_control_mask,                                                        \
                this->_control_value_mask,                                                  \
                this->_theta,                                                               \
                this->_phi,                                                                 \
                this->_lambda,                                                              \
                *context.state_member);                                                     \
    }
DEFINE_U3_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Host)
DEFINE_U3_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Host)
DEFINE_U3_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::HostSerial)
DEFINE_U3_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::HostSerial)
#ifdef SCALUQ_USE_DEVICE
DEFINE_U3_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Default)
DEFINE_U3_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Default)
#endif  // SCALUQ_USE_DEVICE
#undef DEFINE_U3_GATE_UPDATE
template <Precision Prec>
void U3GateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Host>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    u3_gate(this->_target_mask,
            this->_control_mask,
            this->_control_value_mask,
            this->_theta,
            this->_phi,
            this->_lambda,
            *ctx.state);
}
template <Precision Prec>
void U3GateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::HostSerial>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    u3_gate(this->_target_mask,
            this->_control_mask,
            this->_control_value_mask,
            this->_theta,
            this->_phi,
            this->_lambda,
            *ctx.state);
}
#ifdef SCALUQ_USE_DEVICE
template <Precision Prec>
void U3GateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Default>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    u3_gate(this->_target_mask,
            this->_control_mask,
            this->_control_value_mask,
            this->_theta,
            this->_phi,
            this->_lambda,
            *ctx.state);
}
#endif  // SCALUQ_USE_DEVICE

template class U3GateImpl<Prec>;

template <Precision Prec>
ComplexMatrix SwapGateImpl<Prec>::get_matrix() const {
    ComplexMatrix mat = ComplexMatrix::Identity(1 << 2, 1 << 2);
    mat << 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1;
    return mat;
}
template <Precision Prec>
std::string SwapGateImpl<Prec>::to_string(const std::string& indent) const {
    std::ostringstream ss;
    ss << indent << "Gate Type: Swap\n";
    ss << this->get_qubit_info_as_string(indent);
    return ss.str();
}
#define DEFINE_SWAP_GATE_UPDATE(ContextClass, state_member, Space)                            \
    template <Precision Prec>                                                                 \
    void SwapGateImpl<Prec>::update_quantum_state(ContextClass<Prec, Space>& context) const { \
        this->check_qubit_mask_within_bounds(*context.state_member);                          \
        swap_gate(this->_target_mask,                                                         \
                  this->_control_mask,                                                        \
                  this->_control_value_mask,                                                  \
                  *context.state_member);                                                     \
    }
DEFINE_SWAP_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Host)
DEFINE_SWAP_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Host)
DEFINE_SWAP_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::HostSerial)
DEFINE_SWAP_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::HostSerial)
#ifdef SCALUQ_USE_DEVICE
DEFINE_SWAP_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Default)
DEFINE_SWAP_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Default)
#endif  // SCALUQ_USE_DEVICE
#undef DEFINE_SWAP_GATE_UPDATE
template <Precision Prec>
void SwapGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Host>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    swap_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
template <Precision Prec>
void SwapGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::HostSerial>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    swap_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
#ifdef SCALUQ_USE_DEVICE
template <Precision Prec>
void SwapGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Default>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    swap_gate(this->_target_mask, this->_control_mask, this->_control_value_mask, *ctx.state);
}
#endif  // SCALUQ_USE_DEVICE

template class SwapGateImpl<Prec>;

template <Precision Prec>
ComplexMatrix EcrGateImpl<Prec>::get_matrix() const {
    ComplexMatrix mat = ComplexMatrix::Identity(1 << 2, 1 << 2);
    if (_physical_target_mask > _physical_control_mask) {
        mat << 0, 1, 0, StdComplex(0, 1), 1, 0, StdComplex(0, -1), 0, 0, StdComplex(0, 1), 0, 1,
            StdComplex(0, -1), 0, 1, 0;
        mat /= Kokkos::numbers::sqrt2;
        return mat;
    }
    if (_physical_target_mask < _physical_control_mask) {
        mat << 0, 0, 1, StdComplex(0, 1), 0, 0, StdComplex(0, 1), 1, 1, StdComplex(0, -1), 0, 0,
            StdComplex(0, -1), 1, 0, 0;
        mat /= Kokkos::numbers::sqrt2;
        return mat;
    }

    return mat;
}
template <Precision Prec>
std::string EcrGateImpl<Prec>::to_string(const std::string& indent) const {
    std::ostringstream ss;
    auto targets = this->target_qubit_list();
    auto controls = this->control_qubit_list();
    auto control_values = this->control_value_list();
    auto physical_control = physical_control_indices();
    auto physical_target = physical_target_indices();
    ss << indent << "Gate Type: Ecr\n";
    ss << indent << "  Physical Control Qubit: {";
    ss << physical_control[0];
    ss << "}\n";
    ss << indent << "  Physical Target Qubit: {";
    ss << physical_target[0];
    ss << "}\n";

    ss << indent << "  Target Qubits: {";
    for (std::uint32_t i = 0; i < targets.size(); ++i)
        ss << targets[i] << (i == targets.size() - 1 ? "" : ", ");
    ss << "}\n";

    ss << indent << "  Control Qubits: {";
    for (std::uint32_t i = 0; i < controls.size(); ++i)
        ss << controls[i] << (i == controls.size() - 1 ? "" : ", ");
    ss << "}\n";
    ss << indent << "  Control Value: {";
    for (std::uint32_t i = 0; i < control_values.size(); ++i)
        ss << control_values[i] << (i == control_values.size() - 1 ? "" : ", ");
    ss << "}";
    return ss.str();
}
#define DEFINE_ECR_GATE_UPDATE(ContextClass, state_member, Space)                            \
    template <Precision Prec>                                                                \
    void EcrGateImpl<Prec>::update_quantum_state(ContextClass<Prec, Space>& context) const { \
        this->check_qubit_mask_within_bounds(*context.state_member);                         \
        ecr_gate(this->_physical_target_mask,                                                \
                 this->_physical_control_mask,                                               \
                 this->_control_mask,                                                        \
                 this->_control_value_mask,                                                  \
                 *context.state_member);                                                     \
    }
DEFINE_ECR_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Host)
DEFINE_ECR_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Host)
DEFINE_ECR_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::HostSerial)
DEFINE_ECR_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::HostSerial)
#ifdef SCALUQ_USE_DEVICE
DEFINE_ECR_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Default)
DEFINE_ECR_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Default)
#endif  // SCALUQ_USE_DEVICE
#undef DEFINE_ECR_GATE_UPDATE
template <Precision Prec>
void EcrGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Host>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    ecr_gate(this->_physical_target_mask,
             this->_physical_control_mask,
             this->_control_mask,
             this->_control_value_mask,
             *ctx.state);
}
template <Precision Prec>
void EcrGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::HostSerial>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    ecr_gate(this->_physical_target_mask,
             this->_physical_control_mask,
             this->_control_mask,
             this->_control_value_mask,
             *ctx.state);
}
#ifdef SCALUQ_USE_DEVICE
template <Precision Prec>
void EcrGateImpl<Prec>::update_quantum_state(
    ExecutionContextDensityMatrix<Prec, ExecutionSpace::Default>& ctx) const {
    this->check_qubit_mask_within_bounds(*ctx.state);
    ecr_gate(this->_physical_target_mask,
             this->_physical_control_mask,
             this->_control_mask,
             this->_control_value_mask,
             *ctx.state);
}
#endif  // SCALUQ_USE_DEVICE

template class EcrGateImpl<Prec>;

template <Precision Prec>
ComplexMatrix PermutationGateImpl<Prec>::get_matrix() const {
    const std::uint64_t n_qubits = _dst.size();
    const std::uint64_t dim = 1ULL << n_qubits;
    ComplexMatrix matrix = ComplexMatrix::Zero(dim, dim);
    for (std::uint64_t src = 0; src < dim; ++src) {
        std::uint64_t dst_index = 0;
        for (std::uint64_t qubit = 0; qubit < n_qubits; ++qubit) {
            dst_index |= ((src >> qubit) & 1ULL) << _dst[qubit];
        }
        matrix(dst_index, src) = 1.;
    }
    return matrix;
}
template <Precision Prec>
std::shared_ptr<const GateBase<Prec>> PermutationGateImpl<Prec>::get_inverse() const {
    std::vector<std::uint64_t> inv(_dst.size());
    for (std::uint64_t i = 0; i < _dst.size(); ++i) {
        inv[_dst[i]] = i;
    }
    return std::make_shared<const PermutationGateImpl<Prec>>(inv);
}
template <Precision Prec>
std::string PermutationGateImpl<Prec>::to_string(const std::string& indent) const {
    std::ostringstream ss;
    ss << indent << "Gate Type: Permutation\n";
    ss << indent << "  Permutation: [";
    for (std::uint64_t i = 0; i < _dst.size(); ++i) {
        if (i > 0) ss << ", ";
        ss << _dst[i];
    }
    ss << "]\n";
    ss << this->get_qubit_info_as_string(indent);
    return ss.str();
}
#define DEFINE_PERMUTATION_GATE_UPDATE(ContextClass, state_member, Space)                    \
    template <Precision Prec>                                                                \
    void PermutationGateImpl<Prec>::update_quantum_state(ContextClass<Prec, Space>& context) \
        const {                                                                              \
        this->check_qubit_mask_within_bounds(*context.state_member);                         \
        permutation_gate(this->_swap_schedule, *context.state_member);                       \
    }
DEFINE_PERMUTATION_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Host)
DEFINE_PERMUTATION_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Host)
DEFINE_PERMUTATION_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::HostSerial)
DEFINE_PERMUTATION_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::HostSerial)
DEFINE_PERMUTATION_GATE_UPDATE(ExecutionContextDensityMatrix, state, ExecutionSpace::Host)
DEFINE_PERMUTATION_GATE_UPDATE(ExecutionContextDensityMatrix, state, ExecutionSpace::HostSerial)
#ifdef SCALUQ_USE_DEVICE
DEFINE_PERMUTATION_GATE_UPDATE(ExecutionContext, state, ExecutionSpace::Default)
DEFINE_PERMUTATION_GATE_UPDATE(ExecutionContextBatched, states, ExecutionSpace::Default)
DEFINE_PERMUTATION_GATE_UPDATE(ExecutionContextDensityMatrix, state, ExecutionSpace::Default)
#endif
#undef DEFINE_PERMUTATION_GATE_UPDATE
template class PermutationGateImpl<Prec>;

// I
template <Precision Prec>
std::shared_ptr<const IGateImpl<Prec>> GetGateFromJson<IGateImpl<Prec>>::get(const Json&) {
    return std::make_shared<const IGateImpl<Prec>>();
}
template struct GetGateFromJson<IGateImpl<Prec>>;

// GlobalPhase
template <Precision Prec>
std::shared_ptr<const GlobalPhaseGateImpl<Prec>> GetGateFromJson<GlobalPhaseGateImpl<Prec>>::get(
    const Json& j) {
    auto control_qubits = j.at("control").get<std::vector<std::uint64_t>>();
    auto control_values = j.at("control_value").get<std::vector<std::uint64_t>>();
    return std::make_shared<const GlobalPhaseGateImpl<Prec>>(
        vector_to_mask(control_qubits),
        vector_to_mask(control_qubits, control_values),
        static_cast<Float<Prec>>(j.at("phase").get<double>()));
}
template struct GetGateFromJson<GlobalPhaseGateImpl<Prec>>;

// X, Y, Z, H, S, Sdag, T, Tdag, SqrtX, SqrtY, P0, P1
#define DECLARE_GET_FROM_JSON_SINGLE_IMPL(Impl)                                         \
    template <Precision Prec>                                                           \
    std::shared_ptr<const Impl<Prec>> GetGateFromJson<Impl<Prec>>::get(const Json& j) { \
        auto control_qubits = j.at("control").get<std::vector<std::uint64_t>>();        \
        auto control_values = j.at("control_value").get<std::vector<std::uint64_t>>();  \
        return std::make_shared<const Impl<Prec>>(                                      \
            vector_to_mask(j.at("target").get<std::vector<std::uint64_t>>()),           \
            vector_to_mask(control_qubits),                                             \
            vector_to_mask(control_qubits, control_values));                            \
    }                                                                                   \
    template struct GetGateFromJson<Impl<Prec>>;
DECLARE_GET_FROM_JSON_SINGLE_IMPL(XGateImpl)
DECLARE_GET_FROM_JSON_SINGLE_IMPL(YGateImpl)
DECLARE_GET_FROM_JSON_SINGLE_IMPL(ZGateImpl)
DECLARE_GET_FROM_JSON_SINGLE_IMPL(HGateImpl)
DECLARE_GET_FROM_JSON_SINGLE_IMPL(SGateImpl)
DECLARE_GET_FROM_JSON_SINGLE_IMPL(SdagGateImpl)
DECLARE_GET_FROM_JSON_SINGLE_IMPL(TGateImpl)
DECLARE_GET_FROM_JSON_SINGLE_IMPL(TdagGateImpl)
DECLARE_GET_FROM_JSON_SINGLE_IMPL(SqrtXGateImpl)
DECLARE_GET_FROM_JSON_SINGLE_IMPL(SqrtXdagGateImpl)
DECLARE_GET_FROM_JSON_SINGLE_IMPL(SqrtYGateImpl)
DECLARE_GET_FROM_JSON_SINGLE_IMPL(SqrtYdagGateImpl)
DECLARE_GET_FROM_JSON_SINGLE_IMPL(P0GateImpl)
DECLARE_GET_FROM_JSON_SINGLE_IMPL(P1GateImpl)
#undef DECLARE_GET_FROM_JSON_SINGLE_IMPL

// RX, RY, RZ
#define DECLARE_GET_FROM_JSON_R_SINGLE_IMPL(Impl)                                       \
    template <Precision Prec>                                                           \
    std::shared_ptr<const Impl<Prec>> GetGateFromJson<Impl<Prec>>::get(const Json& j) { \
        auto control_qubits = j.at("control").get<std::vector<std::uint64_t>>();        \
        auto control_values = j.at("control_value").get<std::vector<std::uint64_t>>();  \
        return std::make_shared<const Impl<Prec>>(                                      \
            vector_to_mask(j.at("target").get<std::vector<std::uint64_t>>()),           \
            vector_to_mask(control_qubits),                                             \
            vector_to_mask(control_qubits, control_values),                             \
            static_cast<Float<Prec>>(j.at("angle").get<double>()));                     \
    }                                                                                   \
    template struct GetGateFromJson<Impl<Prec>>;
DECLARE_GET_FROM_JSON_R_SINGLE_IMPL(RXGateImpl)
DECLARE_GET_FROM_JSON_R_SINGLE_IMPL(RYGateImpl)
DECLARE_GET_FROM_JSON_R_SINGLE_IMPL(RZGateImpl)
#undef DECLARE_GET_FROM_JSON_R_SINGLE_IMPL

// U1, U2, U3
template <Precision Prec>
std::shared_ptr<const U1GateImpl<Prec>> GetGateFromJson<U1GateImpl<Prec>>::get(const Json& j) {
    auto control_qubits = j.at("control").get<std::vector<std::uint64_t>>();
    auto control_values = j.at("control_value").get<std::vector<std::uint64_t>>();
    return std::make_shared<const U1GateImpl<Prec>>(
        vector_to_mask(j.at("target").get<std::vector<std::uint64_t>>()),
        vector_to_mask(control_qubits),
        vector_to_mask(control_qubits, control_values),
        static_cast<Float<Prec>>(j.at("lambda").get<double>()));
}
template <Precision Prec>
std::shared_ptr<const U2GateImpl<Prec>> GetGateFromJson<U2GateImpl<Prec>>::get(const Json& j) {
    auto control_qubits = j.at("control").get<std::vector<std::uint64_t>>();
    auto control_values = j.at("control_value").get<std::vector<std::uint64_t>>();
    return std::make_shared<const U2GateImpl<Prec>>(
        vector_to_mask(j.at("target").get<std::vector<std::uint64_t>>()),
        vector_to_mask(control_qubits),
        vector_to_mask(control_qubits, control_values),
        static_cast<Float<Prec>>(j.at("phi").get<double>()),
        static_cast<Float<Prec>>(j.at("lambda").get<double>()));
}
template <Precision Prec>
std::shared_ptr<const U3GateImpl<Prec>> GetGateFromJson<U3GateImpl<Prec>>::get(const Json& j) {
    auto control_qubits = j.at("control").get<std::vector<std::uint64_t>>();
    auto control_values = j.at("control_value").get<std::vector<std::uint64_t>>();
    return std::make_shared<const U3GateImpl<Prec>>(
        vector_to_mask(j.at("target").get<std::vector<std::uint64_t>>()),
        vector_to_mask(control_qubits),
        vector_to_mask(control_qubits, control_values),
        static_cast<Float<Prec>>(j.at("theta").get<double>()),
        static_cast<Float<Prec>>(j.at("phi").get<double>()),
        static_cast<Float<Prec>>(j.at("lambda").get<double>()));
}
template struct GetGateFromJson<U1GateImpl<Prec>>;
template struct GetGateFromJson<U2GateImpl<Prec>>;
template struct GetGateFromJson<U3GateImpl<Prec>>;

// Swap
template <Precision Prec>
std::shared_ptr<const SwapGateImpl<Prec>> GetGateFromJson<SwapGateImpl<Prec>>::get(const Json& j) {
    auto control_qubits = j.at("control").get<std::vector<std::uint64_t>>();
    auto control_values = j.at("control_value").get<std::vector<std::uint64_t>>();
    return std::make_shared<const SwapGateImpl<Prec>>(
        vector_to_mask(j.at("target").get<std::vector<std::uint64_t>>()),
        vector_to_mask(control_qubits),
        vector_to_mask(control_qubits, control_values));
}
template struct GetGateFromJson<SwapGateImpl<Prec>>;

// Ecr
template <Precision Prec>
std::shared_ptr<const EcrGateImpl<Prec>> GetGateFromJson<EcrGateImpl<Prec>>::get(const Json& j) {
    auto control_qubits = j.at("control").get<std::vector<std::uint64_t>>();
    auto control_values = j.at("control_value").get<std::vector<std::uint64_t>>();
    return std::make_shared<const EcrGateImpl<Prec>>(
        vector_to_mask(j.at("target").get<std::vector<std::uint64_t>>()),
        vector_to_mask(control_qubits),
        vector_to_mask(control_qubits, control_values),
        vector_to_mask(j.at("physical_control").get<std::vector<std::uint64_t>>()),
        vector_to_mask(j.at("physical_target").get<std::vector<std::uint64_t>>()));
}
template struct GetGateFromJson<EcrGateImpl<Prec>>;

template <Precision Prec>
std::shared_ptr<const PermutationGateImpl<Prec>> GetGateFromJson<PermutationGateImpl<Prec>>::get(
    const Json& j) {
    return std::make_shared<const PermutationGateImpl<Prec>>(
        j.at("dst").get<std::vector<std::uint64_t>>());
}
template struct GetGateFromJson<PermutationGateImpl<Prec>>;

}  // namespace scaluq::internal
