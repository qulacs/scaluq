#pragma once

#include <optional>
#include <span>

#include "gate.hpp"

namespace scaluq {
namespace internal {
template <Precision Prec, ExecutionSpace Space>
std::optional<std::pair<Gate<Prec>, double>> try_merge_gate_special_case(const Gate<Prec>& gate1,
                                                                         const Gate<Prec>& gate2);

template <Precision Prec, ExecutionSpace Space>
Gate<Prec> merge_gates_dense(std::span<const Gate<Prec>> gates);
}  // namespace internal

template <Precision Prec, ExecutionSpace Space>
std::pair<Gate<Prec>, double> merge_gate(const Gate<Prec>& gate1, const Gate<Prec>& gate2);

#ifdef SCALUQ_USE_NANOBIND
namespace internal {
template <Precision Prec, ExecutionSpace Space>
void bind_gate_merge_gate_hpp(nb::module_& m) {
    m.def("merge_gate",
          &merge_gate<Prec, Space>,
          "Merge two gates. return value is (merged gate, global phase).");
}
}  // namespace internal
#endif
}  // namespace scaluq
