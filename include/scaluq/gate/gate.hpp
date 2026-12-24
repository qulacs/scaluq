#pragma once

#include <optional>
#include <random>
#include <variant>

#include "../classical_register/classical_register.hpp"
#include "../classical_register/classical_register_batched.hpp"
#include "../state/density_matrix.hpp"
#include "../state/state_vector.hpp"
#include "../state/state_vector_batched.hpp"
#include "../types.hpp"
#include "../util/utility.hpp"

namespace scaluq {
namespace internal {
// forward declarations

template <Precision Prec>
class GateBase;

template <Precision Prec>
class IGateImpl;
template <Precision Prec>
class GlobalPhaseGateImpl;
template <Precision Prec>
class XGateImpl;
template <Precision Prec>
class YGateImpl;
template <Precision Prec>
class ZGateImpl;
template <Precision Prec>
class HGateImpl;
template <Precision Prec>
class SGateImpl;
template <Precision Prec>
class SdagGateImpl;
template <Precision Prec>
class TGateImpl;
template <Precision Prec>
class TdagGateImpl;
template <Precision Prec>
class SqrtXGateImpl;
template <Precision Prec>
class SqrtXdagGateImpl;
template <Precision Prec>
class SqrtYGateImpl;
template <Precision Prec>
class SqrtYdagGateImpl;
template <Precision Prec>
class P0GateImpl;
template <Precision Prec>
class P1GateImpl;
template <Precision Prec>
class MeasurementGateImpl;
template <Precision Prec>
class RXGateImpl;
template <Precision Prec>
class RYGateImpl;
template <Precision Prec>
class RZGateImpl;
template <Precision Prec>
class U1GateImpl;
template <Precision Prec>
class U2GateImpl;
template <Precision Prec>
class U3GateImpl;
template <Precision Prec>
class SwapGateImpl;
template <Precision Prec>
class EcrGateImpl;
template <Precision Prec>
class PermutationGateImpl;
template <Precision Prec>
class PauliGateImpl;
template <Precision Prec>
class PauliRotationGateImpl;
template <Precision Prec>
class ProbabilisticGateImpl;
template <Precision Prec, ExecutionSpace Space>
class SparseMatrixGateImpl;
template <Precision Prec, ExecutionSpace Space>
class DenseMatrixGateImpl;

}  // namespace internal

enum class GateType {
    Unknown,
    I,
    GlobalPhase,
    X,
    Y,
    Z,
    H,
    S,
    Sdag,
    T,
    Tdag,
    SqrtX,
    SqrtXdag,
    SqrtY,
    SqrtYdag,
    P0,
    P1,
    Measurement,
    RX,
    RY,
    RZ,
    U1,
    U2,
    U3,
    Swap,
    Ecr,
    Permutation,
    Pauli,
    PauliRotation,
    SparseMatrix,
    DenseMatrix,
    Probabilistic
};

template <typename T, Precision Prec>
constexpr GateType get_gate_type() {
    using TWithoutConst = std::remove_cv_t<T>;
    if constexpr (std::is_same_v<TWithoutConst, internal::GateBase<Prec>>)
        return GateType::Unknown;
    else if constexpr (std::is_same_v<TWithoutConst, internal::IGateImpl<Prec>>)
        return GateType::I;
    else if constexpr (std::is_same_v<TWithoutConst, internal::GlobalPhaseGateImpl<Prec>>)
        return GateType::GlobalPhase;
    else if constexpr (std::is_same_v<TWithoutConst, internal::XGateImpl<Prec>>)
        return GateType::X;
    else if constexpr (std::is_same_v<TWithoutConst, internal::YGateImpl<Prec>>)
        return GateType::Y;
    else if constexpr (std::is_same_v<TWithoutConst, internal::ZGateImpl<Prec>>)
        return GateType::Z;
    else if constexpr (std::is_same_v<TWithoutConst, internal::HGateImpl<Prec>>)
        return GateType::H;
    else if constexpr (std::is_same_v<TWithoutConst, internal::SGateImpl<Prec>>)
        return GateType::S;
    else if constexpr (std::is_same_v<TWithoutConst, internal::SdagGateImpl<Prec>>)
        return GateType::Sdag;
    else if constexpr (std::is_same_v<TWithoutConst, internal::TGateImpl<Prec>>)
        return GateType::T;
    else if constexpr (std::is_same_v<TWithoutConst, internal::TdagGateImpl<Prec>>)
        return GateType::Tdag;
    else if constexpr (std::is_same_v<TWithoutConst, internal::SqrtXGateImpl<Prec>>)
        return GateType::SqrtX;
    else if constexpr (std::is_same_v<TWithoutConst, internal::SqrtXdagGateImpl<Prec>>)
        return GateType::SqrtXdag;
    else if constexpr (std::is_same_v<TWithoutConst, internal::SqrtYGateImpl<Prec>>)
        return GateType::SqrtY;
    else if constexpr (std::is_same_v<TWithoutConst, internal::SqrtYdagGateImpl<Prec>>)
        return GateType::SqrtYdag;
    else if constexpr (std::is_same_v<TWithoutConst, internal::P0GateImpl<Prec>>)
        return GateType::P0;
    else if constexpr (std::is_same_v<TWithoutConst, internal::P1GateImpl<Prec>>)
        return GateType::P1;
    else if constexpr (std::is_same_v<TWithoutConst, internal::MeasurementGateImpl<Prec>>)
        return GateType::Measurement;
    else if constexpr (std::is_same_v<TWithoutConst, internal::RXGateImpl<Prec>>)
        return GateType::RX;
    else if constexpr (std::is_same_v<TWithoutConst, internal::RYGateImpl<Prec>>)
        return GateType::RY;
    else if constexpr (std::is_same_v<TWithoutConst, internal::RZGateImpl<Prec>>)
        return GateType::RZ;
    else if constexpr (std::is_same_v<TWithoutConst, internal::U1GateImpl<Prec>>)
        return GateType::U1;
    else if constexpr (std::is_same_v<TWithoutConst, internal::U2GateImpl<Prec>>)
        return GateType::U2;
    else if constexpr (std::is_same_v<TWithoutConst, internal::U3GateImpl<Prec>>)
        return GateType::U3;
    else if constexpr (std::is_same_v<TWithoutConst, internal::SwapGateImpl<Prec>>)
        return GateType::Swap;
    else if constexpr (std::is_same_v<TWithoutConst, internal::EcrGateImpl<Prec>>)
        return GateType::Ecr;
    else if constexpr (std::is_same_v<TWithoutConst, internal::PermutationGateImpl<Prec>>)
        return GateType::Permutation;
    else if constexpr (std::is_same_v<TWithoutConst, internal::PauliGateImpl<Prec>>)
        return GateType::Pauli;
    else if constexpr (std::is_same_v<TWithoutConst, internal::PauliRotationGateImpl<Prec>>)
        return GateType::PauliRotation;
    else if constexpr (
        std::is_same_v<TWithoutConst, internal::SparseMatrixGateImpl<Prec, ExecutionSpace::Host>> ||
        std::is_same_v<TWithoutConst,
                       internal::SparseMatrixGateImpl<Prec, ExecutionSpace::HostSerial>> ||
        std::is_same_v<TWithoutConst,
                       internal::SparseMatrixGateImpl<Prec, ExecutionSpace::Default>>)
        return GateType::SparseMatrix;
    else if constexpr (std::is_same_v<TWithoutConst,
                                      internal::DenseMatrixGateImpl<Prec, ExecutionSpace::Host>> ||
                       std::is_same_v<
                           TWithoutConst,
                           internal::DenseMatrixGateImpl<Prec, ExecutionSpace::HostSerial>> ||
                       std::is_same_v<TWithoutConst,
                                      internal::DenseMatrixGateImpl<Prec, ExecutionSpace::Default>>)
        return GateType::DenseMatrix;
    else if constexpr (std::is_same_v<TWithoutConst, internal::ProbabilisticGateImpl<Prec>>)
        return GateType::Probabilistic;
    else
        static_assert(internal::lazy_false_v<T>, "unknown GateImpl");
}

namespace internal {
template <Precision Prec, ExecutionSpace Space>
struct ExecutionContext {
    StateVector<Prec, Space>* state;
    ClassicalRegister* classical_register;
    std::mt19937_64* random_engine;

    ExecutionContext(StateVector<Prec, Space>& state_,
                     ClassicalRegister& classical_register_,
                     std::mt19937_64& random_engine_)
        : state(&state_),
          classical_register(&classical_register_),
          random_engine(&random_engine_) {}
};

template <Precision Prec, ExecutionSpace Space>
struct ExecutionContextBatched {
    StateVectorBatched<Prec, Space>* states;
    ClassicalRegisterBatched* classical_register;
    std::mt19937_64* random_engine;

    ExecutionContextBatched(StateVectorBatched<Prec, Space>& states_,
                            ClassicalRegisterBatched& classical_register_,
                            std::mt19937_64& random_engine_)
        : states(&states_),
          classical_register(&classical_register_),
          random_engine(&random_engine_) {}
};

template <Precision Prec, ExecutionSpace Space>
struct ExecutionContextDensityMatrix {
    DensityMatrix<Prec, Space>* state;
    ClassicalRegister* classical_register;
    std::mt19937_64* random_engine;

    ExecutionContextDensityMatrix(DensityMatrix<Prec, Space>& state_,
                                  ClassicalRegister& classical_register_,
                                  std::mt19937_64& random_engine_)
        : state(&state_),
          classical_register(&classical_register_),
          random_engine(&random_engine_) {}
};

// GateBase テンプレートクラス
template <Precision PrecVal>
class GateBase : public std::enable_shared_from_this<GateBase<PrecVal>> {
public:
    constexpr static Precision Prec = PrecVal;
    using FloatType = Float<Prec>;
    using ComplexType = Complex<Prec>;

protected:
    std::uint64_t _target_mask, _control_mask, _control_value_mask;

    void check_qubit_mask_within_bounds(
        const StateVector<Prec, ExecutionSpace::Host>& state_vector) const;
    void check_qubit_mask_within_bounds(
        const StateVectorBatched<Prec, ExecutionSpace::Host>& states) const;
    void check_qubit_mask_within_bounds(
        const StateVector<Prec, ExecutionSpace::HostSerial>& state_vector) const;
    void check_qubit_mask_within_bounds(
        const StateVectorBatched<Prec, ExecutionSpace::HostSerial>& states) const;
#ifdef SCALUQ_USE_DEVICE
    void check_qubit_mask_within_bounds(
        const StateVector<Prec, ExecutionSpace::Default>& state_vector) const;
    void check_qubit_mask_within_bounds(
        const StateVectorBatched<Prec, ExecutionSpace::Default>& states) const;
#endif  // SCALUQ_USE_DEVICE
    void check_qubit_mask_within_bounds(const DensityMatrix<Prec, ExecutionSpace::Host>& dm) const;
    void check_qubit_mask_within_bounds(
        const DensityMatrix<Prec, ExecutionSpace::HostSerial>& dm) const;
#ifdef SCALUQ_USE_DEVICE
    void check_qubit_mask_within_bounds(
        const DensityMatrix<Prec, ExecutionSpace::Default>& dm) const;
#endif  // SCALUQ_USE_DEVICE

    std::string get_qubit_info_as_string(const std::string& indent) const;

public:
    GateBase(std::uint64_t target_mask,
             std::uint64_t control_mask,
             std::uint64_t control_value_mask);
    virtual ~GateBase() = default;
    GateBase(const GateBase&) = delete;
    GateBase(GateBase&&) = delete;
    GateBase& operator=(const GateBase&) = delete;
    GateBase& operator=(GateBase&&) = delete;

    [[nodiscard]] virtual std::vector<std::uint64_t> target_qubit_list() const {
        return mask_to_vector(_target_mask);
    }
    [[nodiscard]] virtual std::vector<std::uint64_t> control_qubit_list() const {
        return mask_to_vector(_control_mask);
    }
    [[nodiscard]] virtual std::vector<std::uint64_t> control_value_list() const {
        return mask_to_vector(_control_mask, _control_value_mask);
    }
    [[nodiscard]] virtual std::vector<std::uint64_t> operand_qubit_list() const {
        return mask_to_vector(_target_mask | _control_mask);
    }
    [[nodiscard]] virtual std::uint64_t target_qubit_mask() const { return _target_mask; }
    [[nodiscard]] virtual std::uint64_t control_qubit_mask() const { return _control_mask; }
    [[nodiscard]] virtual std::uint64_t control_value_mask() const { return _control_value_mask; }
    [[nodiscard]] virtual std::uint64_t operand_qubit_mask() const {
        return _target_mask | _control_mask;
    }

    [[nodiscard]] virtual GateType gate_type() const = 0;
    [[nodiscard]] virtual std::shared_ptr<const GateBase<Prec>> get_inverse() const = 0;
    [[nodiscard]] virtual ComplexMatrix get_matrix() const = 0;

    void update_quantum_state(StateVector<Prec, ExecutionSpace::Host>& state_vector) const {
        ClassicalRegister classical_register(0);
        std::mt19937_64 random_engine(std::random_device{}());
        ExecutionContext<Prec, ExecutionSpace::Host> context{
            state_vector, classical_register, random_engine};
        update_quantum_state(context);
    }
    void update_quantum_state(StateVector<Prec, ExecutionSpace::Host>& state_vector,
                              ClassicalRegister& classical_register,
                              std::optional<std::uint64_t> seed = std::nullopt) const {
        std::mt19937_64 random_engine(resolve_seed(seed));
        ExecutionContext<Prec, ExecutionSpace::Host> context{
            state_vector, classical_register, random_engine};
        update_quantum_state(context);
    }
    void update_quantum_state(StateVectorBatched<Prec, ExecutionSpace::Host>& states) const {
        ClassicalRegisterBatched classical_register(0, states.batch_size());
        std::mt19937_64 random_engine(std::random_device{}());
        ExecutionContextBatched<Prec, ExecutionSpace::Host> context{
            states, classical_register, random_engine};
        update_quantum_state(context);
    }
    void update_quantum_state(StateVectorBatched<Prec, ExecutionSpace::Host>& states,
                              ClassicalRegisterBatched& classical_register,
                              std::optional<std::uint64_t> seed = std::nullopt) const {
        if (classical_register.batch_size() != states.batch_size()) {
            throw std::runtime_error(
                "GateBase::update_quantum_state(StateVectorBatched&, ClassicalRegisterBatched&, "
                "...): batch size mismatch.");
        }
        std::mt19937_64 random_engine(resolve_seed(seed));
        ExecutionContextBatched<Prec, ExecutionSpace::Host> context{
            states, classical_register, random_engine};
        update_quantum_state(context);
    }
    void update_quantum_state(StateVector<Prec, ExecutionSpace::HostSerial>& state_vector) const {
        ClassicalRegister classical_register(0);
        std::mt19937_64 random_engine(std::random_device{}());
        ExecutionContext<Prec, ExecutionSpace::HostSerial> context{
            state_vector, classical_register, random_engine};
        update_quantum_state(context);
    }
    void update_quantum_state(StateVector<Prec, ExecutionSpace::HostSerial>& state_vector,
                              ClassicalRegister& classical_register,
                              std::optional<std::uint64_t> seed = std::nullopt) const {
        std::mt19937_64 random_engine(resolve_seed(seed));
        ExecutionContext<Prec, ExecutionSpace::HostSerial> context{
            state_vector, classical_register, random_engine};
        update_quantum_state(context);
    }
    void update_quantum_state(StateVectorBatched<Prec, ExecutionSpace::HostSerial>& states) const {
        ClassicalRegisterBatched classical_register(0, states.batch_size());
        std::mt19937_64 random_engine(std::random_device{}());
        ExecutionContextBatched<Prec, ExecutionSpace::HostSerial> context{
            states, classical_register, random_engine};
        update_quantum_state(context);
    }
    void update_quantum_state(StateVectorBatched<Prec, ExecutionSpace::HostSerial>& states,
                              ClassicalRegisterBatched& classical_register,
                              std::optional<std::uint64_t> seed = std::nullopt) const {
        if (classical_register.batch_size() != states.batch_size()) {
            throw std::runtime_error(
                "GateBase::update_quantum_state(StateVectorBatched&, ClassicalRegisterBatched&, "
                "...): batch size mismatch.");
        }
        std::mt19937_64 random_engine(resolve_seed(seed));
        ExecutionContextBatched<Prec, ExecutionSpace::HostSerial> context{
            states, classical_register, random_engine};
        update_quantum_state(context);
    }
#ifdef SCALUQ_USE_DEVICE
    void update_quantum_state(StateVector<Prec, ExecutionSpace::Default>& state_vector) const {
        ClassicalRegister classical_register(0);
        std::mt19937_64 random_engine(std::random_device{}());
        ExecutionContext<Prec, ExecutionSpace::Default> context{
            state_vector, classical_register, random_engine};
        update_quantum_state(context);
    }
    void update_quantum_state(StateVector<Prec, ExecutionSpace::Default>& state_vector,
                              ClassicalRegister& classical_register,
                              std::optional<std::uint64_t> seed = std::nullopt) const {
        std::mt19937_64 random_engine(resolve_seed(seed));
        ExecutionContext<Prec, ExecutionSpace::Default> context{
            state_vector, classical_register, random_engine};
        update_quantum_state(context);
    }
    void update_quantum_state(StateVectorBatched<Prec, ExecutionSpace::Default>& states) const {
        ClassicalRegisterBatched classical_register(0, states.batch_size());
        std::mt19937_64 random_engine(std::random_device{}());
        ExecutionContextBatched<Prec, ExecutionSpace::Default> context{
            states, classical_register, random_engine};
        update_quantum_state(context);
    }
    void update_quantum_state(StateVectorBatched<Prec, ExecutionSpace::Default>& states,
                              ClassicalRegisterBatched& classical_register,
                              std::optional<std::uint64_t> seed = std::nullopt) const {
        if (classical_register.batch_size() != states.batch_size()) {
            throw std::runtime_error(
                "GateBase::update_quantum_state(StateVectorBatched&, ClassicalRegisterBatched&, "
                "...): batch size mismatch.");
        }
        std::mt19937_64 random_engine(resolve_seed(seed));
        ExecutionContextBatched<Prec, ExecutionSpace::Default> context{
            states, classical_register, random_engine};
        update_quantum_state(context);
    }
#endif  // SCALUQ_USE_DEVICE
    virtual void update_quantum_state(
        ExecutionContext<Prec, ExecutionSpace::Host>& context) const = 0;
    virtual void update_quantum_state(
        ExecutionContextBatched<Prec, ExecutionSpace::Host>& context) const = 0;
    virtual void update_quantum_state(
        ExecutionContext<Prec, ExecutionSpace::HostSerial>& context) const = 0;
    virtual void update_quantum_state(
        ExecutionContextBatched<Prec, ExecutionSpace::HostSerial>& context) const = 0;
#ifdef SCALUQ_USE_DEVICE
    virtual void update_quantum_state(
        ExecutionContext<Prec, ExecutionSpace::Default>& context) const = 0;
    virtual void update_quantum_state(
        ExecutionContextBatched<Prec, ExecutionSpace::Default>& context) const = 0;
#endif

    void update_quantum_state(DensityMatrix<Prec, ExecutionSpace::Host>& state) const {
        ClassicalRegister classical_register(0);
        std::mt19937_64 random_engine(std::random_device{}());
        ExecutionContextDensityMatrix<Prec, ExecutionSpace::Host> context{
            state, classical_register, random_engine};
        update_quantum_state(context);
    }
    void update_quantum_state(DensityMatrix<Prec, ExecutionSpace::Host>& state,
                              ClassicalRegister& classical_register,
                              std::optional<std::uint64_t> seed = std::nullopt) const {
        std::mt19937_64 random_engine(resolve_seed(seed));
        ExecutionContextDensityMatrix<Prec, ExecutionSpace::Host> context{
            state, classical_register, random_engine};
        update_quantum_state(context);
    }
    void update_quantum_state(DensityMatrix<Prec, ExecutionSpace::HostSerial>& state) const {
        ClassicalRegister classical_register(0);
        std::mt19937_64 random_engine(std::random_device{}());
        ExecutionContextDensityMatrix<Prec, ExecutionSpace::HostSerial> context{
            state, classical_register, random_engine};
        update_quantum_state(context);
    }
    void update_quantum_state(DensityMatrix<Prec, ExecutionSpace::HostSerial>& state,
                              ClassicalRegister& classical_register,
                              std::optional<std::uint64_t> seed = std::nullopt) const {
        std::mt19937_64 random_engine(resolve_seed(seed));
        ExecutionContextDensityMatrix<Prec, ExecutionSpace::HostSerial> context{
            state, classical_register, random_engine};
        update_quantum_state(context);
    }
#ifdef SCALUQ_USE_DEVICE
    void update_quantum_state(DensityMatrix<Prec, ExecutionSpace::Default>& state) const {
        ClassicalRegister classical_register(0);
        std::mt19937_64 random_engine(std::random_device{}());
        ExecutionContextDensityMatrix<Prec, ExecutionSpace::Default> context{
            state, classical_register, random_engine};
        update_quantum_state(context);
    }
    void update_quantum_state(DensityMatrix<Prec, ExecutionSpace::Default>& state,
                              ClassicalRegister& classical_register,
                              std::optional<std::uint64_t> seed = std::nullopt) const {
        std::mt19937_64 random_engine(resolve_seed(seed));
        ExecutionContextDensityMatrix<Prec, ExecutionSpace::Default> context{
            state, classical_register, random_engine};
        update_quantum_state(context);
    }
#endif  // SCALUQ_USE_DEVICE
    virtual void update_quantum_state(
        ExecutionContextDensityMatrix<Prec, ExecutionSpace::Host>&) const {
        throw std::runtime_error(
            "update_quantum_state for DensityMatrix is not implemented for this gate.");
    }
    virtual void update_quantum_state(
        ExecutionContextDensityMatrix<Prec, ExecutionSpace::HostSerial>&) const {
        throw std::runtime_error(
            "update_quantum_state for DensityMatrix is not implemented for this gate.");
    }
#ifdef SCALUQ_USE_DEVICE
    virtual void update_quantum_state(
        ExecutionContextDensityMatrix<Prec, ExecutionSpace::Default>&) const {
        throw std::runtime_error(
            "update_quantum_state for DensityMatrix is not implemented for this gate.");
    }
#endif  // SCALUQ_USE_DEVICE

    [[nodiscard]] virtual std::string to_string(const std::string& indent = "") const = 0;

    virtual void get_as_json(Json& j) const { j = Json{{"type", "Unknown"}}; }
};

template <typename T>
concept GateImpl = std::derived_from<T, GateBase<T::Prec>>;

template <GateImpl T>
struct GetGateFromJson {
    static std::shared_ptr<const T> get(const Json&) {
        throw std::runtime_error("GetGateFromJson<T>::get() is not implemented");
    }
};
#define DECLARE_GET_FROM_JSON_PARTIAL_SPECIALIZATION(Impl)           \
    template <Precision Prec>                                        \
    struct GetGateFromJson<Impl<Prec>> {                             \
        static std::shared_ptr<const Impl<Prec>> get(const Json& j); \
    };
#define DECLARE_GET_FROM_JSON_PARTIAL_SPECIALIZATION_WITH_SPACE(Impl)       \
    template <Precision Prec, ExecutionSpace Space>                         \
    struct GetGateFromJson<Impl<Prec, Space>> {                             \
        static std::shared_ptr<const Impl<Prec, Space>> get(const Json& j); \
    };
DECLARE_GET_FROM_JSON_PARTIAL_SPECIALIZATION(IGateImpl)
DECLARE_GET_FROM_JSON_PARTIAL_SPECIALIZATION(GlobalPhaseGateImpl)
DECLARE_GET_FROM_JSON_PARTIAL_SPECIALIZATION(XGateImpl)
DECLARE_GET_FROM_JSON_PARTIAL_SPECIALIZATION(YGateImpl)
DECLARE_GET_FROM_JSON_PARTIAL_SPECIALIZATION(ZGateImpl)
DECLARE_GET_FROM_JSON_PARTIAL_SPECIALIZATION(HGateImpl)
DECLARE_GET_FROM_JSON_PARTIAL_SPECIALIZATION(SGateImpl)
DECLARE_GET_FROM_JSON_PARTIAL_SPECIALIZATION(SdagGateImpl)
DECLARE_GET_FROM_JSON_PARTIAL_SPECIALIZATION(TGateImpl)
DECLARE_GET_FROM_JSON_PARTIAL_SPECIALIZATION(TdagGateImpl)
DECLARE_GET_FROM_JSON_PARTIAL_SPECIALIZATION(SqrtXGateImpl)
DECLARE_GET_FROM_JSON_PARTIAL_SPECIALIZATION(SqrtXdagGateImpl)
DECLARE_GET_FROM_JSON_PARTIAL_SPECIALIZATION(SqrtYGateImpl)
DECLARE_GET_FROM_JSON_PARTIAL_SPECIALIZATION(SqrtYdagGateImpl)
DECLARE_GET_FROM_JSON_PARTIAL_SPECIALIZATION(P0GateImpl)
DECLARE_GET_FROM_JSON_PARTIAL_SPECIALIZATION(P1GateImpl)
DECLARE_GET_FROM_JSON_PARTIAL_SPECIALIZATION(MeasurementGateImpl)
DECLARE_GET_FROM_JSON_PARTIAL_SPECIALIZATION(RXGateImpl)
DECLARE_GET_FROM_JSON_PARTIAL_SPECIALIZATION(RYGateImpl)
DECLARE_GET_FROM_JSON_PARTIAL_SPECIALIZATION(RZGateImpl)
DECLARE_GET_FROM_JSON_PARTIAL_SPECIALIZATION(U1GateImpl)
DECLARE_GET_FROM_JSON_PARTIAL_SPECIALIZATION(U2GateImpl)
DECLARE_GET_FROM_JSON_PARTIAL_SPECIALIZATION(U3GateImpl)
DECLARE_GET_FROM_JSON_PARTIAL_SPECIALIZATION(SwapGateImpl)
DECLARE_GET_FROM_JSON_PARTIAL_SPECIALIZATION(EcrGateImpl)
DECLARE_GET_FROM_JSON_PARTIAL_SPECIALIZATION(PermutationGateImpl)
DECLARE_GET_FROM_JSON_PARTIAL_SPECIALIZATION(PauliGateImpl)
DECLARE_GET_FROM_JSON_PARTIAL_SPECIALIZATION(PauliRotationGateImpl)
DECLARE_GET_FROM_JSON_PARTIAL_SPECIALIZATION(ProbabilisticGateImpl)
DECLARE_GET_FROM_JSON_PARTIAL_SPECIALIZATION_WITH_SPACE(SparseMatrixGateImpl)
DECLARE_GET_FROM_JSON_PARTIAL_SPECIALIZATION_WITH_SPACE(DenseMatrixGateImpl)
#undef DECLARE_GET_FROM_JSON_PARTIAL_SPECIALIZATION
#undef DECLARE_GET_FROM_JSON_PARTIAL_SPECIALIZATION_WITH_SPACE

template <GateImpl T>
class GatePtr {
    friend class GateFactory;
    template <GateImpl U>
    friend class GatePtr;

private:
    std::shared_ptr<const T> _gate_ptr;
    GateType _gate_type;

public:
    constexpr static Precision Prec = T::Prec;
    using FloatType = Float<Prec>;
    using ComplexType = Complex<Prec>;
    GatePtr() : _gate_ptr(nullptr), _gate_type(get_gate_type<T, Prec>()) {}
    template <GateImpl U>
    GatePtr(const std::shared_ptr<const U>& gate_ptr) {
        if constexpr (std::is_same_v<T, GateBase<Prec>>) {
            if constexpr (std::is_same_v<U, GateBase<Prec>>) {
                _gate_type = gate_ptr ? gate_ptr->gate_type() : GateType::Unknown;
            } else {
                // upcast
                _gate_type = get_gate_type<U, Prec>();
            }
            _gate_ptr = std::static_pointer_cast<const T>(gate_ptr);
        } else if constexpr (std::is_same_v<T, U>) {
            _gate_type = get_gate_type<T, Prec>();
            _gate_ptr = gate_ptr;
        } else {
            // downcast
            _gate_type = get_gate_type<T, Prec>();
            _gate_ptr = std::dynamic_pointer_cast<const T>(gate_ptr);
            if (!_gate_ptr) {
                throw std::runtime_error("invalid gate cast");
            }
        }
    }
    template <GateImpl U>
    GatePtr(const GatePtr<U>& gate) {
        if constexpr (std::is_same_v<T, U>) {
            _gate_type = gate._gate_type;
            _gate_ptr = gate._gate_ptr;
        } else if constexpr (std::is_same_v<T, GateBase<Prec>>) {
            // upcast
            _gate_type = gate._gate_type;
            _gate_ptr = std::static_pointer_cast<const T>(gate._gate_ptr);
        } else {
            // downcast
            if (gate._gate_type != get_gate_type<T, Prec>()) {
                throw std::runtime_error("invalid gate cast");
            }
            _gate_type = gate._gate_type;
            _gate_ptr = std::static_pointer_cast<const T>(gate._gate_ptr);
        }
    }

    GateType gate_type() const { return _gate_type; }

    const T* operator->() const {
        if (!_gate_ptr) {
            throw std::runtime_error("GatePtr::operator->(): Gate is Null");
        }
        return _gate_ptr.get();
    }

    friend std::ostream& operator<<(std::ostream& os, GatePtr gate) {
        os << gate->to_string("");
        return os;
    }

    friend void to_json(Json& j, const GatePtr& gate) { gate->get_as_json(j); }

    friend void from_json(const Json& j, GatePtr& gate) {
        std::string type = j.at("type");

        // clang-format off
        if (type == "I") gate = GetGateFromJson<IGateImpl<Prec>>::get(j);
        else if (type == "GlobalPhase") gate = GetGateFromJson<GlobalPhaseGateImpl<Prec>>::get(j);
        else if (type == "X") gate = GetGateFromJson<XGateImpl<Prec>>::get(j);
        else if (type == "Y") gate = GetGateFromJson<YGateImpl<Prec>>::get(j);
        else if (type == "Z") gate = GetGateFromJson<ZGateImpl<Prec>>::get(j);
        else if (type == "H") gate = GetGateFromJson<HGateImpl<Prec>>::get(j);
        else if (type == "S") gate = GetGateFromJson<SGateImpl<Prec>>::get(j);
        else if (type == "Sdag") gate = GetGateFromJson<SdagGateImpl<Prec>>::get(j);
        else if (type == "T") gate = GetGateFromJson<TGateImpl<Prec>>::get(j);
        else if (type == "Tdag") gate = GetGateFromJson<TdagGateImpl<Prec>>::get(j);
        else if (type == "SqrtX") gate = GetGateFromJson<SqrtXGateImpl<Prec>>::get(j);
        else if (type == "SqrtXdag") gate = GetGateFromJson<SqrtXdagGateImpl<Prec>>::get(j);
        else if (type == "SqrtY") gate = GetGateFromJson<SqrtYGateImpl<Prec>>::get(j);
        else if (type == "SqrtYdag") gate = GetGateFromJson<SqrtYdagGateImpl<Prec>>::get(j);
        else if (type == "P0") gate = GetGateFromJson<P0GateImpl<Prec>>::get(j);
        else if (type == "P1") gate = GetGateFromJson<P1GateImpl<Prec>>::get(j);
        else if (type == "Measurement") gate = GetGateFromJson<MeasurementGateImpl<Prec>>::get(j);
        else if (type == "RX") gate = GetGateFromJson<RXGateImpl<Prec>>::get(j);
        else if (type == "RY") gate = GetGateFromJson<RYGateImpl<Prec>>::get(j);
        else if (type == "RZ") gate = GetGateFromJson<RZGateImpl<Prec>>::get(j);
        else if (type == "U1") gate = GetGateFromJson<U1GateImpl<Prec>>::get(j);
        else if (type == "U2") gate = GetGateFromJson<U2GateImpl<Prec>>::get(j);
        else if (type == "U3") gate = GetGateFromJson<U3GateImpl<Prec>>::get(j);
        else if (type == "Swap") gate = GetGateFromJson<SwapGateImpl<Prec>>::get(j);
        else if (type == "Ecr") gate = GetGateFromJson<EcrGateImpl<Prec>>::get(j);
        else if (type == "Permutation") gate = GetGateFromJson<PermutationGateImpl<Prec>>::get(j);
        else if (type == "Pauli") gate = GetGateFromJson<PauliGateImpl<Prec>>::get(j);
        else if (type == "PauliRotation") gate = GetGateFromJson<PauliRotationGateImpl<Prec>>::get(j);
        else if (type == "Probabilistic") gate = GetGateFromJson<ProbabilisticGateImpl<Prec>>::get(j);
        else throw std::runtime_error("GatePtr::from_json: unsupported gate type: " + type);
        // clang-format on
    }
};

}  // namespace internal

template <Precision Prec>
using Gate = internal::GatePtr<internal::GateBase<Prec>>;

#ifdef SCALUQ_USE_NANOBIND
namespace internal {
template <class... Ts>
struct Overloaded : Ts... {
    using Ts::operator()...;
};
template <class... Ts>
Overloaded(Ts...) -> Overloaded<Ts...>;

using ClassicalRegisterVariant =
    std::variant<std::monostate, ClassicalRegister*, ClassicalRegisterBatched*>;

inline ClassicalRegisterVariant parse_classical_register(nb::handle classical_register) {
    if (classical_register.is_none()) {
        return std::monostate{};
    }
    if (nb::isinstance<ClassicalRegister>(classical_register)) {
        return nb::cast<ClassicalRegister*>(classical_register);
    }
    if (nb::isinstance<ClassicalRegisterBatched>(classical_register)) {
        return nb::cast<ClassicalRegisterBatched*>(classical_register);
    }
    throw nb::type_error("Expected a ClassicalRegister or ClassicalRegisterBatched.");
}

template <Precision>
using GateStateVariant = nb::handle;

template <typename GateT, Precision Prec, typename State>
void update_gate_state(const GateT& gate,
                       State* state,
                       ClassicalRegisterVariant classical_register,
                       std::optional<std::uint64_t> seed) {
    std::visit(
        Overloaded{[&](std::monostate) {
                       if (seed) {
                           ClassicalRegister reg(0);
                           gate->update_quantum_state(*state, reg, *seed);
                       } else {
                           gate->update_quantum_state(*state);
                       }
                   },
                   [&](ClassicalRegister* reg) {
                       gate->update_quantum_state(
                           *state, *reg, seed.value_or(std::random_device{}()));
                   },
                   [&](ClassicalRegisterBatched*) {
                       throw std::runtime_error(
                           "Gate::update_quantum_state(): ClassicalRegisterBatched cannot be "
                           "used with StateVector or DensityMatrix.");
                   }},
        classical_register);
}

template <typename GateT, Precision Prec, ExecutionSpace Space>
void update_gate_state(const GateT& gate,
                       DensityMatrix<Prec, Space>* state,
                       ClassicalRegisterVariant classical_register,
                       std::optional<std::uint64_t> seed) {
    std::visit(
        Overloaded{[&](std::monostate) {
                       if (seed) {
                           ClassicalRegister reg(0);
                           gate->update_quantum_state(*state, reg, *seed);
                       } else {
                           gate->update_quantum_state(*state);
                       }
                   },
                   [&](ClassicalRegister* reg) {
                       gate->update_quantum_state(
                           *state, *reg, seed.value_or(std::random_device{}()));
                   },
                   [&](ClassicalRegisterBatched*) {
                       throw std::runtime_error(
                           "Gate::update_quantum_state(): ClassicalRegisterBatched cannot be "
                           "used with DensityMatrix.");
                   }},
        classical_register);
}

template <typename GateT, Precision Prec, ExecutionSpace Space>
void update_gate_state(const GateT& gate,
                       StateVectorBatched<Prec, Space>* states,
                       ClassicalRegisterVariant classical_register,
                       std::optional<std::uint64_t> seed) {
    std::visit(
        Overloaded{[&](std::monostate) {
                       if (seed) {
                           ClassicalRegisterBatched reg(0, states->batch_size());
                           gate->update_quantum_state(*states, reg, *seed);
                       } else {
                           gate->update_quantum_state(*states);
                       }
                   },
                   [&](ClassicalRegister*) {
                       throw std::runtime_error(
                           "Gate::update_quantum_state(): ClassicalRegister cannot be used with "
                           "StateVectorBatched.");
                   },
                   [&](ClassicalRegisterBatched* reg) {
                       gate->update_quantum_state(
                           *states, *reg, seed.value_or(std::random_device{}()));
                   }},
        classical_register);
}

template <Precision Prec, typename F>
void visit_gate_state(nb::handle state, F&& function) {
    if (nb::isinstance<StateVector<Prec, ExecutionSpace::Host>>(state)) {
        function(nb::cast<StateVector<Prec, ExecutionSpace::Host>*>(state));
    } else if (nb::isinstance<StateVectorBatched<Prec, ExecutionSpace::Host>>(state)) {
        function(nb::cast<StateVectorBatched<Prec, ExecutionSpace::Host>*>(state));
    } else if (nb::isinstance<StateVector<Prec, ExecutionSpace::HostSerial>>(state)) {
        function(nb::cast<StateVector<Prec, ExecutionSpace::HostSerial>*>(state));
    } else if (nb::isinstance<StateVectorBatched<Prec, ExecutionSpace::HostSerial>>(state)) {
        function(nb::cast<StateVectorBatched<Prec, ExecutionSpace::HostSerial>*>(state));
    } else if (nb::isinstance<DensityMatrix<Prec, ExecutionSpace::Host>>(state)) {
        function(nb::cast<DensityMatrix<Prec, ExecutionSpace::Host>*>(state));
    } else if (nb::isinstance<DensityMatrix<Prec, ExecutionSpace::HostSerial>>(state)) {
        function(nb::cast<DensityMatrix<Prec, ExecutionSpace::HostSerial>*>(state));
#ifdef SCALUQ_USE_DEVICE
    } else if (nb::isinstance<StateVector<Prec, ExecutionSpace::Default>>(state)) {
        function(nb::cast<StateVector<Prec, ExecutionSpace::Default>*>(state));
    } else if (nb::isinstance<StateVectorBatched<Prec, ExecutionSpace::Default>>(state)) {
        function(nb::cast<StateVectorBatched<Prec, ExecutionSpace::Default>*>(state));
    } else if (nb::isinstance<DensityMatrix<Prec, ExecutionSpace::Default>>(state)) {
        function(nb::cast<DensityMatrix<Prec, ExecutionSpace::Default>*>(state));
#endif
    } else {
        throw nb::type_error("Expected a StateVector, StateVectorBatched or DensityMatrix.");
    }
}

template <typename GateT, Precision Prec>
void register_gate_common_methods(nb::class_<GateT>& c) {
    using namespace nb::literals;

    constexpr bool is_base_gate = std::is_same_v<GateT, Gate<Prec>>;

    c.def(
         "gate_type",
         &GateT::gate_type,
         ([]() {
             auto ds = DocString().desc("Get gate type as `GateType` enum.");
             if constexpr (is_base_gate) {
                 ds.ex(DocString::Code({">>> g = H(0)", ">>> print(g.gate_type())", "GateType.H"}));
             }
             return ds.build_as_google_style();
         }())
             .c_str())
        .def(
            "target_qubit_list",
            [](const GateT& gate) { return gate->target_qubit_list(); },
            ([]() {
                auto ds = DocString().desc(
                    "Get target qubits as `list[int]`. **Control qubits are not included.**");
                if constexpr (is_base_gate) {
                    ds.ex(DocString::Code(
                        {">>> gate = CX(0, 1)", ">>> gate.target_qubit_list()", "[1]"}));
                }
                return ds.build_as_google_style();
            }())
                .c_str())
        .def(
            "control_qubit_list",
            [](const GateT& gate) { return gate->control_qubit_list(); },
            ([]() {
                auto ds = DocString().desc("Get control qubits as `list[int]`.");
                if constexpr (is_base_gate) {
                    ds.ex(DocString::Code(
                        {">>> gate = CX(0, 1)", ">>> gate.control_qubit_list()", "[0]"}));
                }
                return ds.build_as_google_style();
            }())
                .c_str())
        .def(
            "control_value_list",
            [](const GateT& gate) { return gate->control_value_list(); },
            ([]() {
                auto ds = DocString().desc("Get control values as `list[int]`.");
                if constexpr (is_base_gate) {
                    ds.ex(DocString::Code(
                        {">>> gate = CX(0, 1)", ">>> gate.control_value_list()", "[1]"}));
                }
                return ds.build_as_google_style();
            }())
                .c_str())
        .def(
            "operand_qubit_list",
            [](const GateT& gate) { return gate->operand_qubit_list(); },
            ([]() {
                auto ds = DocString().desc("Get target and control qubits as `list[int]`.");
                if constexpr (is_base_gate) {
                    ds.ex(DocString::Code(
                        {">>> gate = CX(0, 1)", ">>> gate.operand_qubit_list()", "[0, 1]"}));
                }
                return ds.build_as_google_style();
            }())
                .c_str())
        .def(
            "target_qubit_mask",
            [](const GateT& gate) { return gate->target_qubit_mask(); },
            ([]() {
                auto ds = DocString().desc(
                    "Get target qubits as mask. **Control qubits are not included.**");
                if constexpr (is_base_gate) {
                    ds.ex(
                        DocString::Code({">>> gate = H(0, controls=[1, 2], control_values=[1, 0])",
                                         ">>> print(bin(gate.target_qubit_mask()))",
                                         "0b1"}));
                }
                return ds.build_as_google_style();
            }())
                .c_str())
        .def(
            "control_qubit_mask",
            [](const GateT& gate) { return gate->control_qubit_mask(); },
            ([]() {
                auto ds = DocString().desc("Get control qubits as mask.");
                if constexpr (is_base_gate) {
                    ds.ex(
                        DocString::Code({">>> gate = H(0, controls=[1, 2], control_values=[1, 0])",
                                         ">>> print(bin(gate.control_qubit_mask()))",
                                         "0b110"}));
                }
                return ds.build_as_google_style();
            }())
                .c_str())
        .def(
            "control_value_mask",
            [](const GateT& gate) { return gate->control_value_mask(); },
            ([]() {
                auto ds = DocString().desc("Get control values as mask.");
                if constexpr (is_base_gate) {
                    ds.ex(
                        DocString::Code({">>> gate = H(0, controls=[1, 2], control_values=[1, 0])",
                                         ">>> print(bin(gate.control_value_mask()))",
                                         "0b10"}));
                }
                return ds.build_as_google_style();
            }())
                .c_str())
        .def(
            "operand_qubit_mask",
            [](const GateT& gate) { return gate->operand_qubit_mask(); },
            ([]() {
                auto ds = DocString().desc("Get target and control qubits as mask.");
                if constexpr (is_base_gate) {
                    ds.ex(
                        DocString::Code({">>> gate = H(0, controls=[1, 2], control_values=[1, 0])",
                                         ">>> print(bin(gate.operand_qubit_mask()))",
                                         "0b111"}));
                }
                return ds.build_as_google_style();
            }())
                .c_str())
        .def(
            "get_inverse",
            [](const GateT& gate) -> nb::object {
                auto inv = gate->get_inverse();
                if (!inv) return nb::none();
                return nb::cast(Gate<Prec>(inv));
            },
            ([]() {
                auto ds = DocString().desc(
                    "Return the inverse gate. For a sparse matrix gate, the result is a "
                    "Gate with gate type DenseMatrix. Raises RuntimeError if no inverse is "
                    "available.");
                if constexpr (is_base_gate) {
                    ds.ex(DocString::Code({">>> s = S(0)",
                                           ">>> print(s.get_inverse())",
                                           "Gate Type: Sdag",
                                           "  Target Qubits: {0}",
                                           "  Control Qubits: {}",
                                           "  Control Value: {}"}));
                }
                return ds.build_as_google_style();
            }())
                .c_str())
        .def(
            "get_matrix",
            [](const GateT& gate) { return gate->get_matrix(); },
            ([]() {
                auto ds = DocString().desc(
                    "Get matrix representation of the gate. "
                    "Note: The matrix is constructed by reordering "
                    "target qubits in ascending order of their indices. The qubit with the "
                    "smaller index is treated as the first target, and the larger as the second.");
                if constexpr (is_base_gate) {
                    ds.ex(
                        DocString::Code({">>> gate = H(0, controls=[1, 2], control_values=[1, 0])",
                                         ">>> print(gate.get_matrix())",
                                         "[[ 0.70710678+0.j  0.70710678+0.j]",
                                         " [ 0.70710678+0.j -0.70710678+0.j]]"}));
                }
                return ds.build_as_google_style();
            }())
                .c_str())
        .def(
            "to_string",
            [](const GateT& gate) { return gate->to_string(""); },
            ([]() {
                auto ds = DocString().desc("Get string representation of the gate.");
                if constexpr (is_base_gate) {
                    ds.ex(DocString::Code({">>> g = H(0)",
                                           ">>> print(g.to_string())",
                                           "Gate Type: H  Target Qubits: {0}  Control Qubits: {}  "
                                           "Control Value: {}"}));
                }
                return ds.build_as_google_style();
            }())
                .c_str())
        .def(
            "__str__",
            [](const GateT& gate) { return gate->to_string(""); },
            ([]() {
                auto ds =
                    DocString().desc("Information as `str`.").desc("Same as :meth:`.to_string()`.");
                if constexpr (is_base_gate) {
                    ds.ex(DocString::Code({">>> g = H(0)",
                                           ">>> print(g)",
                                           "Gate Type: H  Target Qubits: {0}  Control Qubits: {}  "
                                           "Control Value: {}"}));
                }
                return ds.build_as_google_style();
            }())
                .c_str())
        .def(
            "to_json",
            [](const GateT& gate) { return Json(gate).dump(); },
            ([]() {
                auto ds = DocString().desc("Get JSON representation of the gate.");
                if constexpr (is_base_gate) {
                    ds.ex(DocString::Code(
                        {">>> g = H(0)",
                         ">>> print(g.to_json())",
                         "{\"control\":[],\"control_value\":[],\"target\":[0],\"type\":\"H\"}"}));
                }
                return ds.build_as_google_style();
            }())
                .c_str())
        .def(
            "load_json",
            [](GateT& gate, const std::string& str) { gate = nlohmann::json::parse(str); },
            "json_str"_a,
            "Read an object from the JSON representation of the gate.");

    constexpr const char* update_signature =
        "def update_quantum_state(self, state: StateVector | StateVectorBatched | DensityMatrix, "
        "*, classical_register: scaluq.scaluq_core.ClassicalRegister | "
        "scaluq.scaluq_core.ClassicalRegisterBatched | None = None, seed: int | None = "
        "None) -> None";
    auto update_doc_str = ([]() {
        auto ds =
            DocString()
                .desc("Apply gate to `state`. `state` in args is directly updated.")
                .desc("Optionally pass a matching classical register and seed.")
                .arg("state",
                     "StateVector | StateVectorBatched | DensityMatrix",
                     "State to be updated. Can be `StateVector`, `StateVectorBatched` or "
                     "`DensityMatrix` (probabilistic gates act as the mixture on it).")
                .arg("classical_register",
                     "ClassicalRegister | ClassicalRegisterBatched | None",
                     "Classical register to be used in the gate. If not provided, a new register "
                     "with appropriate size is created and used internally.")
                .arg("seed",
                     "int | None",
                     "Seed for random number generator. If not provided, a random seed is "
                     "generated using `std::random_device`.");
        if constexpr (is_base_gate) {
            ds.ex(DocString::Code({">>> state = StateVector(2)",
                                   ">>> state.set_computational_basis(0)",
                                   ">>> H(0).update_quantum_state(state)",
                                   ">>> print(state)",
                                   "Qubit Count : 2",
                                   "Dimension : 4",
                                   "State vector : ",
                                   "  00 : (0.707107,0)",
                                   "  01 : (0.707107,0)",
                                   "  10 : (0,0)",
                                   "  11 : (0,0)"}));
            ds.ex(DocString::Code({">>> states = StateVectorBatched(2, 1)",
                                   ">>> states.set_computational_basis(0)",
                                   ">>> H(0).update_quantum_state(states)",
                                   ">>> print(states)",
                                   "Qubit Count : 1",
                                   "Dimension : 2",
                                   "--------------------",
                                   "Batch_id : 0",
                                   "State vector : ",
                                   "  0 : (0.707107,0)",
                                   "  1 : (0.707107,0)",
                                   "--------------------",
                                   "Batch_id : 1",
                                   "State vector : ",
                                   "  0 : (0.707107,0)",
                                   "  1 : (0.707107,0)",
                                   "<BLANKLINE>"}));
        }
        return ds.build_as_google_style();
    }());

    c.def(
        "update_quantum_state",
        [](const GateT& gate,
           GateStateVariant<Prec> state,
           nb::handle classical_register,
           std::optional<std::uint64_t> seed) {
            auto classical_register_variant = parse_classical_register(classical_register);
            visit_gate_state<Prec>(state, [&](auto* state_ptr) {
                update_gate_state<GateT, Prec>(gate, state_ptr, classical_register_variant, seed);
            });
        },
        "state"_a,
        nb::kw_only(),
        "classical_register"_a = nb::none(),
        "seed"_a = std::nullopt,
        nb::sig(update_signature),
        update_doc_str.c_str());
}

void bind_gate_gate_hpp_without_precision_and_space(nb::module_& m) {
    nb::enum_<GateType>(m, "GateType", "Enum of Gate Type.")
        .value("I", GateType::I)
        .value("GlobalPhase", GateType::GlobalPhase)
        .value("X", GateType::X)
        .value("Y", GateType::Y)
        .value("Z", GateType::Z)
        .value("H", GateType::H)
        .value("S", GateType::S)
        .value("Sdag", GateType::Sdag)
        .value("T", GateType::T)
        .value("Tdag", GateType::Tdag)
        .value("SqrtX", GateType::SqrtX)
        .value("SqrtXdag", GateType::SqrtXdag)
        .value("SqrtY", GateType::SqrtY)
        .value("SqrtYdag", GateType::SqrtYdag)
        .value("P0", GateType::P0)
        .value("P1", GateType::P1)
        .value("Measurement", GateType::Measurement)
        .value("RX", GateType::RX)
        .value("RY", GateType::RY)
        .value("RZ", GateType::RZ)
        .value("U1", GateType::U1)
        .value("U2", GateType::U2)
        .value("U3", GateType::U3)
        .value("Swap", GateType::Swap)
        .value("Ecr", GateType::Ecr)
        .value("Permutation", GateType::Permutation)
        .value("Pauli", GateType::Pauli)
        .value("PauliRotation", GateType::PauliRotation)
        .value("SparseMatrix", GateType::SparseMatrix)
        .value("DenseMatrix", GateType::DenseMatrix)
        .value("Probabilistic", GateType::Probabilistic);
}

template <Precision Prec>
nb::class_<Gate<Prec>> bind_gate_gate_hpp(nb::module_& m) {
    using BaseGateT = Gate<Prec>;
    const char* description =
        "General class of QuantumGate.\n\nNotes\n\t"
        "Downcast to required to use gate-specific functions.";
    auto c = nb::class_<BaseGateT>(m, "Gate", description);
    register_gate_common_methods<BaseGateT, Prec>(c);
    return c;
}

template <typename SpecificGateT, Precision Prec>
nb::class_<SpecificGateT> bind_specific_gate(nb::module_& m,
                                             nb::class_<Gate<Prec>>& base_class,
                                             const char* name,
                                             const char* description) {
    using BaseGateT = Gate<Prec>;
    base_class.def(nb::init<SpecificGateT>(), ("Upcast from `" + std::string(name) + "`.").c_str());
    std::string full_description = std::string(description) +
                                   "\n\nNotes\n\tUpcast is required to use gate-general functions "
                                   "(ex: add to Circuit).";
    auto c = nb::class_<SpecificGateT>(m, name, full_description.c_str());
    register_gate_common_methods<SpecificGateT, Prec>(c);
    c.def(nb::init<BaseGateT>(), "Downcast from `Gate`.");
    return c;
}
}  // namespace internal
#endif

}  // namespace scaluq

// Include all gate header files for the correct definition of concept GateImpl
#include "./gate_matrix.hpp"
#include "./gate_measurement.hpp"
#include "./gate_pauli.hpp"
#include "./gate_probabilistic.hpp"
#include "./gate_standard.hpp"
