# 量子回路

{class}`scaluq.Circuit` は、ゲートや子回路を順に並べた量子回路です。

```{note}
`ParamGate`の詳しい説明は、[パラメトリックゲートと量子回路を使う](./param.md)を参照してください。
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

`add_subcircuit` は、追加した時点の回路を 1 つの命令として保存します。
後から元の回路を編集しても、追加済みの回路はそのままです。
`add_circuit` は、回路の最上位にある命令を 1 つずつ追加します。
ブロックは 1,024 階層まで入れ子にできます。

`add_conditional_circuit` は、追加時点の各分岐の回路を保存します。
ブロックに入るときに一度だけ条件を判定し、途中の測定で古典レジスタの値が変わっても、
選択した分岐を最後まで実行します。`StateVectorBatched` では、各行の古典レジスタを使って
行ごとに分岐を選びます。パラメータは両方の分岐で使うものをすべて指定してください。

`n_instructions()` は最上位の命令数を返します。`get_instruction_at(i)` の戻り値は、
操作（ゲート、パラメトリックゲートとキーの組、または回路）、条件、else 側の回路の
タプルです。条件や else 側の回路がない場合、その要素は `None` になります。

`get_inverse()` は条件を保ったまま各分岐の逆回路を作ります。測定を含めず、
逆演算が定義されたゲートだけで回路を構成してください。
`to_json()`、`simulate_noise()`、期待値の勾配計算には、古典条件を含まない回路を使います。
さらに、`simulate_noise()` では測定を除き、勾配計算では決定論的なユニタリゲートだけを使います。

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
