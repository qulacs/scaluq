# Circuit

A {class}`scaluq.Circuit` holds a sequence of gates and nested circuits.

```{note}
To learn about `ParamGate`, see [Using parametric gates and circuits](./param.md).
```

Unlike Qulacs, you cannot insert Gate in the middle of Circuit or remove Gate from Circuit. These operations make user do complicated index-management.

## Create Circuit
Circuit is created without arguments.

```py
from scaluq import Circuit

nqubits = 2
circuit = Circuit()
print(circuit.to_json())
```
```
{"gate_list":[]}
```

## Add Gate to Circuit
You can add `Gate` to `Circuit` by {func}`add_gate <scaluq.Circuit.add_gate>`. `Gate` to be added is shallow-copied. Since all the `Gate`s in Scaluq are immutable, this is always safe!

```py
from scaluq import Circuit
from scaluq.gate import H, X

nqubits = 2
circuit = Circuit()
circuit.add_gate(H(0))
circuit.add_gate(X(1, controls=[0]))
```

## Apply Circuit to StateVector
You can run Circuit by applying {func}`update_quantum_state <scaluq.Circuit.update_quantum_state>` to {class}`scaluq.StateVector`.

```py
from scaluq import Circuit, StateVector
from scaluq.gate import H, X

nqubits = 2
circuit = Circuit()
circuit.add_gate(H(0))
circuit.add_gate(X(1, controls=[0]))

state = StateVector(nqubits)
circuit.update_quantum_state(state)
print(state.get_amplitudes())
```
```
[(0.7071067811865476+0j), 0j, 0j, (0.7071067811865476+0j)]
```

## Get properties of Circuit
You can get some properties of `Circuit`.
```py
from scaluq import Circuit
from scaluq.gate import H, X

nqubits = 2
circuit = Circuit()
circuit.add_gate(H(0))
circuit.add_gate(X(1))
circuit.add_gate(X(1, controls=[0]))

print(circuit.gate_list()) # [H, X, CX]
print(circuit.n_gates()) # 3
print(circuit.calculate_depth()) # 2
```

## `add_subcircuit` / `add_conditional_circuit`

`add_subcircuit` appends a snapshot of a circuit as one instruction. Later edits to the
original circuit leave the snapshot unchanged. `add_circuit` appends the individual
top-level instructions instead. A circuit can contain up to 1,024 levels of nested blocks.

`add_conditional_circuit` takes a snapshot of each branch. It evaluates the condition
once on entry and runs the selected branch to completion, even if a measurement
changes the register. With `StateVectorBatched`, each row selects its branch using
its own classical register. Supply parameters for both branches.

Use `n_instructions()` to count top-level instructions and `get_instruction_at(i)`
to inspect one. The returned tuple contains the operation (a gate, a parametric
gate paired with its key, or a circuit), the condition and the else circuit.
Absent conditions and else branches appear as `None`.

`get_inverse()` preserves the conditions and inverts each branch. It requires
invertible gates, which excludes measurements. Use circuits without classical
conditions for `to_json()`, `simulate_noise()` and expectation gradients.
Noise simulation also excludes measurements, and gradients require deterministic
unitary gates.

```py
from scaluq import Circuit, ClassicalRegister, StateVector, gate

flip = Circuit()
flip.add_gate(gate.X(0))
flip.add_gate(gate.X(1))

flat = Circuit()
flat.add_circuit(flip)
assert flat.n_instructions() == 2

circuit = Circuit()
circuit.add_subcircuit(flip)
assert circuit.n_instructions() == 1

flip.add_gate(gate.X(0))
circuit.add_conditional_circuit(then_circuit=flip, else_circuit=flat,
                                classical_bit_index=0, expected_value=True)
then_branch, condition, else_branch = circuit.get_instruction_at(1)
assert then_branch.n_gates() == 3
assert else_branch.n_gates() == 2

state = StateVector(2)
reg = ClassicalRegister(1)
reg[0] = True
circuit.update_quantum_state(state, classical_register=reg)
assert state.get_amplitude_at(1) == 1
```
