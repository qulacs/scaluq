import math

import pytest

import scaluq
from scaluq import gate


def test_nested_snapshots_and_json():
    child = scaluq.Circuit()
    child.add_gate(gate.X(0))
    parent = scaluq.Circuit()
    parent.add_subcircuit(circuit=child)
    child.add_gate(gate.X(1))
    copy = parent.copy()
    parent.add_subcircuit(parent)
    assert parent.n_instructions() == 2
    assert copy.n_instructions() == 1
    nested, condition, otherwise = copy.get_instruction_at(0)
    assert condition is otherwise is None
    nested.add_gate(gate.X(1))
    with pytest.raises(RuntimeError, match="get_instruction_at"):
        parent.gate_list()
    restored = scaluq.Circuit()
    restored.load_json(parent.to_json())
    state = scaluq.StateVector(1)
    restored.update_quantum_state(state)
    assert state.get_amplitude_at(0) == 1
    copy.update_quantum_state(state)
    assert state.get_amplitude_at(1) == 1


def test_branch_snapshots_and_callbacks():
    flip = scaluq.Circuit()
    flip.add_gate(gate.X(0))
    c = scaluq.Circuit()
    c.add_conditional_circuit(then_circuit=flip, condition=lambda reg: reg[0])
    c.add_conditional_circuit(then_circuit=c, classical_bit_index=0, expected_value=True)
    c.add_conditional_circuit(
        then_circuit=flip, else_circuit=c, condition=lambda reg: not reg[0]
    )
    flip.add_gate(gate.X(0))
    then, predicate, otherwise = c.get_instruction_at(2)
    assert then.n_gates() == 1
    assert otherwise.n_gates() == 2
    for bit in [False, True]:
        reg = scaluq.ClassicalRegister(1)
        reg[0] = bit
        assert predicate(reg) == (not bit)
        dm = scaluq.DensityMatrix(1)
        c.update_quantum_state(dm, classical_register=reg)
        expected = int(not bit)
        assert dm.get_coherence_at(expected, expected) == 1


def test_batched_branch_parameters():
    yes, no = scaluq.Circuit(), scaluq.Circuit()
    yes.add_param_gate(gate.ParamRY(0), "theta")
    no.add_gate(gate.X(1))
    c = scaluq.Circuit()
    c.add_conditional_circuit(
        then_circuit=yes, else_circuit=no, classical_bit_index=0, expected_value=True
    )
    states = scaluq.StateVectorBatched(2, 2)
    regs = scaluq.ClassicalRegisterBatched(1, 2)
    regs[1][0] = True
    c.update_quantum_state(states, params={"theta": [0.0, math.pi]}, classical_register=regs)
    first, second = states.get_amplitudes()
    assert first[2] == 1
    assert abs(second[1]) == pytest.approx(1.0)


def test_branch_with_keyword_register_only():
    flip = scaluq.Circuit()
    flip.add_gate(gate.X(0))
    c = scaluq.Circuit()
    c.add_conditional_circuit(flip, 0, True)
    reg = scaluq.ClassicalRegister(1)
    reg[0] = True
    state = scaluq.StateVector(1)
    c.update_quantum_state(state, classical_register=reg)
    assert state.get_amplitude_at(1) == 1
    regs = scaluq.ClassicalRegisterBatched(1, 2)
    regs[1][0] = True
    states = scaluq.StateVectorBatched(2, 1)
    c.update_quantum_state(states, classical_register=regs)
    assert states.get_amplitudes() == [[1, 0], [0, 1]]


def test_nested_gates_share_seeded_random_stream():
    nested, flat = scaluq.Circuit(), scaluq.Circuit()
    for q in range(2):
        child = scaluq.Circuit()
        child.add_gate(gate.Probabilistic([0.5, 0.5], [gate.X(q), gate.I()]))
        nested.add_subcircuit(child)
        flat.add_circuit(child)
    for seed in range(4):
        a = scaluq.StateVectorBatched(5, 2)
        b = scaluq.StateVectorBatched(5, 2)
        nested.update_quantum_state(a, seed=seed)
        flat.update_quantum_state(b, seed=seed)
        assert a.get_amplitudes() == b.get_amplitudes()
