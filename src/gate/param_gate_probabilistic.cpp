#include <scaluq/gate/param_gate_probabilistic.hpp>
#include <scaluq/prec_space.hpp>

#include "dm_mixture.hpp"
#include "update_ops.hpp"

namespace scaluq::internal {
namespace {
template <Precision Prec>
using EitherGate = std::variant<Gate<Prec>, ParamGate<Prec>>;

template <Precision Prec, ExecutionSpace Space>
std::uint64_t select_probabilistic_gate_index(const std::vector<double>& cumulative_distribution,
                                              ExecutionContext<Prec, Space>& context) {
    std::uniform_real_distribution<double> dist(0., 1.);
    std::uint64_t i = std::distance(cumulative_distribution.begin(),
                                    std::ranges::upper_bound(cumulative_distribution,
                                                             dist(*context.random_engine))) -
                      1;
    return std::min<std::uint64_t>(i, cumulative_distribution.size() - 2);
}

template <Precision Prec>
void flatten_param_probabilistic_gate(double prob_prefix,
                                      const EitherGate<Prec>& gate,
                                      std::vector<double>& accumulated_distribution,
                                      std::vector<EitherGate<Prec>>& accumulated_gate_list) {
    if (gate.index() == 0) {
        const auto& gate_non_param = std::get<0>(gate);
        if (gate_non_param.gate_type() == GateType::Measurement) {
            throw std::runtime_error(
                "ParamProbabilisticGateImpl::ParamProbabilisticGateImpl() MeasurementGate cannot "
                "be added to ParamProbabilisticGate.");
        }
        if (gate_non_param.gate_type() == GateType::Probabilistic) {
            auto probabilistic_gate = ProbabilisticGate<Prec>(gate_non_param);
            const auto& distribution = probabilistic_gate->distribution();
            const auto& gate_list = probabilistic_gate->gate_list();
            for (std::size_t i = 0; i < distribution.size(); ++i) {
                flatten_param_probabilistic_gate(prob_prefix * distribution[i],
                                                 EitherGate<Prec>{gate_list[i]},
                                                 accumulated_distribution,
                                                 accumulated_gate_list);
            }
            return;
        }
    } else {
        const auto& gate_param = std::get<1>(gate);
        if (gate_param.param_gate_type() == ParamGateType::ParamProbabilistic) {
            auto probabilistic_gate = ParamProbabilisticGate<Prec>(gate_param);
            const auto& distribution = probabilistic_gate->distribution();
            const auto& gate_list = probabilistic_gate->gate_list();
            for (std::size_t i = 0; i < distribution.size(); ++i) {
                flatten_param_probabilistic_gate(prob_prefix * distribution[i],
                                                 gate_list[i],
                                                 accumulated_distribution,
                                                 accumulated_gate_list);
            }
            return;
        }
    }
    accumulated_distribution.push_back(prob_prefix);
    accumulated_gate_list.push_back(gate);
}
}  // namespace

template <Precision Prec>
ParamProbabilisticGateImpl<Prec>::ParamProbabilisticGateImpl(
    const std::vector<double>& distribution,
    const std::vector<std::variant<Gate<Prec>, ParamGate<Prec>>>& gate_list)
    : ParamGateBase<Prec>(0, 0, 0) {
    std::uint64_t n = distribution.size();
    if (n == 0) {
        throw std::runtime_error(
            "ParamProbabilisticGateImpl::ParamProbabilisticGateImpl() At least one gate is "
            "required.");
    }
    if (n != gate_list.size()) {
        throw std::runtime_error(
            "ParamProbabilisticGateImpl::ParamProbabilisticGateImpl() Distribution and gate_list "
            "have different size.");
    }
    for (double probability : distribution) {
        if (!std::isfinite(probability)) {
            throw std::runtime_error("distribution must contain only finite values.");
        }
        if (probability < 0. || probability > 1.) {
            throw std::runtime_error("Each probability must be between 0 and 1.");
        }
    }

    for (std::size_t i = 0; i < n; ++i) {
        flatten_param_probabilistic_gate(distribution[i], gate_list[i], _distribution, _gate_list);
    }

    _cumulative_distribution.resize(_distribution.size() + 1);
    std::partial_sum(
        _distribution.begin(), _distribution.end(), _cumulative_distribution.begin() + 1);
    if (std::abs(_cumulative_distribution.back() - 1.) > 1e-6) {
        throw std::runtime_error("Sum of distribution must be equal to 1.");
    }
}
template <Precision Prec>
std::shared_ptr<const ParamGateBase<Prec>> ParamProbabilisticGateImpl<Prec>::get_inverse() const {
    std::vector<EitherGate> inv_gate_list;
    inv_gate_list.reserve(_gate_list.size());
    std::ranges::transform(
        _gate_list, std::back_inserter(inv_gate_list), [](const EitherGate& gate) {
            return std::visit([](const auto& g) { return EitherGate{g->get_inverse()}; }, gate);
        });
    return std::make_shared<const ParamProbabilisticGateImpl>(_distribution, inv_gate_list);
}
template <Precision Prec>
std::string ParamProbabilisticGateImpl<Prec>::to_string(const std::string& indent) const {
    std::ostringstream ss;
    const auto dist = distribution();
    ss << indent << "Gate Type: ParamProbabilistic\n";
    for (std::size_t i = 0; i < dist.size(); ++i) {
        ss << indent << "  --------------------\n";
        ss << indent << "  Probability: " << dist[i] << "\n";
        std::visit(
            [&](auto&& arg) {
                ss << arg->to_string(indent + "  ") << (i == dist.size() - 1 ? "" : "\n");
            },
            gate_list()[i]);
    }
    return ss.str();
}
template <Precision Prec>
void ParamProbabilisticGateImpl<Prec>::update_quantum_state(
    ExecutionContext<Prec, ExecutionSpace::Host>& context, double param) const {
    const std::uint64_t i = select_probabilistic_gate_index(_cumulative_distribution, context);
    const auto& gate = _gate_list[i];
    if (gate.index() == 0) {
        std::get<0>(gate)->update_quantum_state(context);
    } else {
        std::get<1>(gate)->update_quantum_state(context, param);
    }
}
template <Precision Prec>
void ParamProbabilisticGateImpl<Prec>::update_quantum_state(
    ExecutionContextBatched<Prec, ExecutionSpace::Host>& context,
    const std::vector<double>& params) const {
    for (std::size_t i = 0; i < context.states->batch_size(); ++i) {
        auto state_vector = context.states->view_state_vector_at(i);
        ExecutionContext<Prec, ExecutionSpace::Host> state_context{
            state_vector, (*context.classical_register)[i], *context.random_engine};
        this->update_quantum_state(state_context, params[i]);
    }
}
template <Precision Prec>
void ParamProbabilisticGateImpl<Prec>::update_quantum_state(
    ExecutionContext<Prec, ExecutionSpace::HostSerial>& context, double param) const {
    const std::uint64_t i = select_probabilistic_gate_index(_cumulative_distribution, context);
    const auto& gate = _gate_list[i];
    if (gate.index() == 0) {
        std::get<0>(gate)->update_quantum_state(context);
    } else {
        std::get<1>(gate)->update_quantum_state(context, param);
    }
}
template <Precision Prec>
void ParamProbabilisticGateImpl<Prec>::update_quantum_state(
    ExecutionContextBatched<Prec, ExecutionSpace::HostSerial>& context,
    const std::vector<double>& params) const {
    for (std::size_t i = 0; i < context.states->batch_size(); ++i) {
        auto state_vector = context.states->view_state_vector_at(i);
        ExecutionContext<Prec, ExecutionSpace::HostSerial> state_context{
            state_vector, (*context.classical_register)[i], *context.random_engine};
        this->update_quantum_state(state_context, params[i]);
    }
}
#ifdef SCALUQ_USE_DEVICE
template <Precision Prec>
void ParamProbabilisticGateImpl<Prec>::update_quantum_state(
    ExecutionContext<Prec, ExecutionSpace::Default>& context, double param) const {
    const std::uint64_t i = select_probabilistic_gate_index(_cumulative_distribution, context);
    const auto& gate = _gate_list[i];
    if (gate.index() == 0) {
        std::get<0>(gate)->update_quantum_state(context);
    } else {
        std::get<1>(gate)->update_quantum_state(context, param);
    }
}
template <Precision Prec>
void ParamProbabilisticGateImpl<Prec>::update_quantum_state(
    ExecutionContextBatched<Prec, ExecutionSpace::Default>& context,
    const std::vector<double>& params) const {
    for (std::size_t i = 0; i < context.states->batch_size(); ++i) {
        auto state_vector = context.states->view_state_vector_at(i);
        ExecutionContext<Prec, ExecutionSpace::Default> state_context{
            state_vector, (*context.classical_register)[i], *context.random_engine};
        this->update_quantum_state(state_context, params[i]);
    }
}
#endif
namespace {
template <Precision Prec, ExecutionSpace Space, class GateVariant>
void update_param_probabilistic_dm(const std::vector<double>& distribution,
                                   const std::vector<GateVariant>& gate_list,
                                   double param,
                                   ExecutionContextDensityMatrix<Prec, Space>& context) {
    std::uint64_t operand_mask = 0;
    for (const auto& gate : gate_list)
        operand_mask |= std::visit([](const auto& g) { return g->operand_qubit_mask(); }, gate);
    if (operand_mask >> context.state->n_qubits()) {
        throw std::runtime_error(
            "Error: ParamProbabilisticGate::update_quantum_state(DensityMatrix& dm): "
            "Target/Control qubit exceeds the number of qubits in the system.");
    }
    std::uint64_t active_mask = 0;
    std::size_t active_count = 0;
    for (std::size_t i = 0; i < gate_list.size(); ++i) {
        if (distribution[i] == 0.) continue;
        active_mask |=
            std::visit([](const auto& g) { return g->operand_qubit_mask(); }, gate_list[i]);
        ++active_count;
    }
    if (can_fuse_dm_mixture<Space>(active_mask, active_count)) {
        std::optional<std::vector<DmMixtureTerm>> terms;
        try {
            std::vector<DmMixtureTerm> t;
            t.reserve(active_count);
            for (std::size_t i = 0; i < gate_list.size(); ++i) {
                if (distribution[i] == 0.) continue;
                const auto& gate = gate_list[i];
                if (gate.index() == 0) {
                    const auto& g = std::get<0>(gate);
                    t.push_back({distribution[i],
                                 g->target_qubit_mask(),
                                 g->control_qubit_mask(),
                                 g->control_value_mask(),
                                 g->get_matrix()});
                } else {
                    const auto& g = std::get<1>(gate);
                    t.push_back({distribution[i],
                                 g->target_qubit_mask(),
                                 g->control_qubit_mask(),
                                 g->control_value_mask(),
                                 g->get_matrix(param)});
                }
            }
            terms = std::move(t);
        } catch (const std::runtime_error&) {
            // Some term has no matrix representation; fall back to the general path.
        }
        if (terms && apply_mixture_superoperator(*terms, *context.state)) return;
    }
    apply_mixture_general(
        distribution,
        [&](std::size_t i, DensityMatrix<Prec, Space>& state) {
            ExecutionContextDensityMatrix<Prec, Space> sub{
                state, *context.classical_register, *context.random_engine};
            const auto& gate = gate_list[i];
            if (gate.index() == 0) {
                std::get<0>(gate)->update_quantum_state(sub);
            } else {
                std::get<1>(gate)->update_quantum_state(sub, param);
            }
        },
        *context.state);
}
}  // namespace
#define DEFINE_PARAM_PROBABILISTIC_DM_UPDATE(Space)                                \
    template <Precision Prec>                                                      \
    void ParamProbabilisticGateImpl<Prec>::update_quantum_state(                   \
        ExecutionContextDensityMatrix<Prec, Space>& context, double param) const { \
        update_param_probabilistic_dm(_distribution, _gate_list, param, context);  \
    }
DEFINE_PARAM_PROBABILISTIC_DM_UPDATE(ExecutionSpace::Host)
DEFINE_PARAM_PROBABILISTIC_DM_UPDATE(ExecutionSpace::HostSerial)
#ifdef SCALUQ_USE_DEVICE
DEFINE_PARAM_PROBABILISTIC_DM_UPDATE(ExecutionSpace::Default)
#endif
#undef DEFINE_PARAM_PROBABILISTIC_DM_UPDATE
template class ParamProbabilisticGateImpl<Prec>;

template <Precision Prec>
std::shared_ptr<const ParamProbabilisticGateImpl<Prec>>
GetParamGateFromJson<ParamProbabilisticGateImpl<Prec>>::get(const Json& j) {
    auto distribution = j.at("distribution").get<std::vector<double>>();
    std::vector<std::variant<Gate<Prec>, ParamGate<Prec>>> gate_list;
    const Json& tmp_list = j.at("gate_list");
    for (const Json& tmp_j : tmp_list) {
        if (tmp_j.at("type").get<std::string>().starts_with("Param"))
            gate_list.emplace_back(tmp_j.get<ParamGate<Prec>>());
        else
            gate_list.emplace_back(tmp_j.get<Gate<Prec>>());
    }
    return std::make_shared<const ParamProbabilisticGateImpl<Prec>>(distribution, gate_list);
}
template struct GetParamGateFromJson<ParamProbabilisticGateImpl<Prec>>;
}  // namespace scaluq::internal
