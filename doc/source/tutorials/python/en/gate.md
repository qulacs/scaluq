# Gate

Quantum gate is expressed as {class}`scaluq.Gate`.
This holds indices of target and control qubits, types of Gate (ex: `X`, `H`, `RY`, `DenseMatrix`...), and other properties.
Properties of a Gate differ by its type. To access these properties, down-casting to specific class is required. (See [Downcast to GateType-specific function](#downcast-to-gatetype-specific-function))

Unlike Qulacs, {class}`scaluq.Gate` objects are immutable. You have to pass all properties when generating the gate. This change enables us to provide fast and safe copy.

## Creating Gate

{class}`scaluq.Gate` type instances are created from factory functions in {mod}`scaluq.gate`.

```py
from scaluq.gate import X, Swap, RX, DenseMatrix
import math
import numpy as np

x = X(0) # X gate with target 0
swap = Swap(2, 4) # Swap gate with target 2, 4
rx = RX(1, math.pi/4) # RX(pi/4) gate with target 1

mat = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])
# DenseMatrix gate with certain unitary matrix and target 1,2
mat_gate = DenseMatrix([1, 2], mat, is_unitary=True)
```

For detail usage of creating each types of gate, see {mod}`API document of gate module <scaluq.gate>`.

You can add arbitrary number of control qubits to almost all types of Gates.
Control-values can be passed. All control-values are set to $1$ when omitted.

```py
from scaluq.gate import H

ch = H(0, controls=[1]) # H(0) applied when 1st qubit is |1>
cch = H(0, controls=[1, 2]) # H(0) applied when 1st qubit is |1> and 2nd qubit is |1>
cch = H(0, controls=[1, 2], control_values=[1, 0]) # H(0) applied when 1st qubit is |1> and 2nd qubit is |0>
```

## Getting properties of Gate.
General properties are simply gotten by using methods of {class}`scaluq.Gate` class.

```py
from scaluq.gate import H

cch = H(0, controls=[1, 2], control_values=[1, 0])
print(cch.target_qubit_list()) # [0]
print(cch.control_qubit_list()) # [1, 2]
print(cch.control_value_list()) # [1, 0]
```

Matrix representation is showed by {func}`get_matrix <scaluq.Gate.get_matrix>`. Unlike Qulacs, control qubits are ignored.

```py
from scaluq.gate import H

cch = H(0, controls=[1, 2], control_values=[1, 0])
print(cch.get_matrix())
'''
[[ 0.70710678+0.j  0.70710678+0.j]
 [ 0.70710678+0.j -0.70710678+0.j]]
'''
```

Inverse gate is gotten by {func}`get_inverse <scaluq.Gate.get_inverse>`.
If inverse gate is completely same as the original gate, the gate is shallow-copied.
```py
from scaluq.gate import H, S

h = H(0)
h_inv = h.get_inverse()
print(h_inv)
'''
Gate Type: H
  Target Qubits: {0}
  Control Qubits: {}
  Control Value: {}
'''
s = S(1)
s_inv = s.get_inverse()
print(s_inv)
'''
Gate Type: Sdag
  Target Qubits: {0}
  Control Qubits: {}
  Control Value: {}
'''
```
(downcast-to-gatetype-specific-function)=
## Downcast to GateType-specific function
To get GateType-specific properties, downcast to specific class is required.

Scaluq Gate is implemented by tag-based polymorphism. Each Gate has detailed type as enum {class}`scaluq.GateType`. You can get type of Gate by {func}`get_type <scaluq.Gate.gate_type>`.

There is a specific Gate class for each type. You can use functions of these specific types by downcast.

```py
from scaluq import GateType, RXGate
from scaluq.gate import RX
import math

rx = RX(0, math.pi/4)
assert rx.gate_type() == GateType.RX
rx = RXGate(rx) # convert to RXGate class
print(rx.angle())
```

Since this inheritance relation is not shown in language layer, explicit upcast is required when you pass the Gate as {class}`scaluq.Gate` type.

```py
from scaluq import Gate, RXGate, Circuit
from scaluq.gate import RX
import math

rx = RXGate(RX(0, math.pi/4))
circuit = Circuit()
rx = Gate(rx) # omitting this upcast causes error on next line
circuit.add_gate(rx)
```

## Apply to StateVector
Gate can be applied to {class}`scaluq.StateVector` object by function {func}`update_quantum_state <scaluq.Gate.update_quantum_state>`.
Indices of Target/control qubits of Gate are corresponded to that of StateVector.

```py
from scaluq import StateVector
from scaluq.gate import H, CX

h0 = H(0)
cx01 = CX(0, 1)
state = StateVector(2)
print(state.get_amplitudes()) # [(1+0j), 0j, 0j, 0j]
h0.update_quantum_state(state)
print(state.get_amplitudes()) # [(0.7071067811865476+0j), (0.7071067811865476+0j), 0j, 0j]
cx01.update_quantum_state(state)
print(state.get_amplitudes()) # [(0.7071067811865476+0j), 0j, 0j, (0.7071067811865476+0j)]
```

### CPU parallelization threshold

When running on CPU with OpenMP enabled (`space='host'`, or `space='default'` in CPU builds), multithreading overhead can outweigh the computation itself on small states. To avoid this overhead, Scaluq automatically runs a gate on a single thread when the amplitude data it reads and writes is smaller than `32768` bytes (32 KiB) by default. This applies to standard gates (such as `X`, `H`, `RX`, `CX`, `Swap`, `Ecr`, and `Permutation`) and `DenseMatrix` gates with up to 3 target qubits on {class}`scaluq.StateVector` and {class}`scaluq.StateVectorBatched`.

You rarely need to change this setting, but you can inspect or adjust it at runtime for tuning or benchmarking with {func}`scaluq.get_host_parallel_threshold_bytes` and {func}`scaluq.set_host_parallel_threshold_bytes`:

```py
import scaluq

default_threshold = scaluq.get_host_parallel_threshold_bytes()  # 32768 (32 KiB)
scaluq.set_host_parallel_threshold_bytes(0)            # disable the data-size threshold
scaluq.set_host_parallel_threshold_bytes(2**64 - 1)    # always run affected gates on a single thread
scaluq.set_host_parallel_threshold_bytes(default_threshold)
```

To run all operations sequentially on CPU, create the state with `space='host_serial'` instead (see {func}`scaluq.set_host_parallel_threshold_bytes` for affected operations and details).

## Merge two Gates
You can merge two Gates by {func}`merge_gate <scaluq.merge_gate>`.
The type of result gate is flexible.

```py
from scaluq.gate import X, Y, RX, RY, RZ, S
from scaluq import merge_gate
import math

def print_merge_result(gate1, gate2):
    mgate, phase = merge_gate(gate1, gate2)
    print("Gate:")
    print(mgate.to_string())
    print("Phase:", phase)

print_merge_result(X(0), X(0)) # Gate=I(), Phase=0
print_merge_result(X(0), Y(0)) # Gate=Z(0), Phase=-pi/2
print_merge_result(RZ(0, -math.pi/8*3), S(0)) # Gate=U1(0, math.pi/8), Phase=math.pi/16*3)
print_merge_result(RX(2, math.pi/6, controls=[1]), RY(2, math.pi/3, controls=[0, 1])) # gate=DenseMatrix([0,2], [...], controls=[1], Phase=0)
```
