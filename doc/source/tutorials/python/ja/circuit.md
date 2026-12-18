# 量子回路

量子回路は {class}`scaluq.Circuit` で表されています。

```{note}
このセクションでは`Circuit`を`Gate`インスタンスの配列とみなします。`ParamGate`の詳しい説明は、[パラメトリックゲートと量子回路を使う](./param.md)を参照してください。
```

Qulacsとは異なり、ゲートを回路の途中に入れること、回路からゲートを取り除くことはできません。これらの操作はユーザーへ複雑なインデックス管理を要請するためです。

## 回路を構築する
回路は引数なしで構築されます。

```py
from scaluq import Circuit

nqubits = 2
circuit = Circuit()
print(circuit.to_json())
```
```
{"gate_list":[]}
```

## 回路にゲートを追加する
{func}`add_gate <scaluq.Circuit.add_gate>` により、`Circuit`に`Gate`を追加できます。`Gate`は浅いコピーで追加されます。Scaluqのすべての`Gate`はイミュータブルであり、これは常に安全です。

```py
from scaluq import Circuit
from scaluq.gate import H, X

nqubits = 2
circuit = Circuit()
circuit.add_gate(H(0))
circuit.add_gate(X(1, controls=[0]))
```

## StateVectorに回路を作用させる
{class}`scaluq.StateVector`に{func}`update_quantum_state <scaluq.Circuit.update_quantum_state>`を適用することにより、回路を作用させることができます。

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

## 回路のプロパティを取得する
`Circuit`のプロパティを取得することができます。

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
