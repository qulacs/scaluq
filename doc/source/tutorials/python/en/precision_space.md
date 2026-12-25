# Precision and Execution Space

## Precision

Scaluq supports multiple floating-point precisions: `f16`, `f32`, `f64`, and `bf16`.  
By default, only `f32` and `f64` are enabled.  
While `f64` is generally recommended, lower precisions like `f32` can be up to 2–4x faster in applications such as quantum machine learning that do not require high precision.

| Precision | Python keyword (`precision=`) | Description               |
|-----------|-------------------------------|---------------------------|
| `f16`     | `'f16'`                       | IEEE754 binary16          |
| `f32`     | `'f32'`                       | IEEE754 binary32          |
| `f64`     | `'f64'`                       | IEEE754 binary64          |
| `bf16`    | `'bf16'`                      | bfloat16                  |

```{note}
With `f16` / `bf16` precision, the calculation error may be very large (sometimes larger than $0.1$).
We do not test the accuracy with these options.
```

## Execution Space

Execution spaces determine whether computation is performed on CPU or GPU:

| Execution Space  | Python keyword (`space=`)  | Description                                   |
|------------------|----------------------------|-----------------------------------------------|
| `default`        | `'default'`                | Runs on GPU if CUDA or HIP or SYCL is enabled, otherwise CPU |
| `host`           | `'host'`                   | Always runs on CPU                            |
| `host_serial`    | `'host_serial'`            | Always runs sequentially on CPU               |


## Specifying Precision and Execution Space

You can only perform operations between objects with the same precision and execution space.  
For example, a gate created for 32-bit precision cannot be used with a 64-bit Circuit.

```python
from scaluq import Circuit, gate

circuit = Circuit()
circuit.add_gate(gate.X(0, precision="f32")) # error: Circuit default precision is f64.
```
```
Traceback (most recent call last):
    circuit.add_gate(gate.X(0, precision="f32"))
TypeError: add_gate(): incompatible function arguments. The following argument types are supported:
    1. add_gate(self, gate: scaluq.scaluq_core.default.f64.Gate) -> None

Invoked with types: scaluq.scaluq_core.default.f64.Circuit, scaluq.scaluq_core.default.f32.Gate
```

If you control precision or execution space, check it carefully.

```python
from scaluq import StateVector, Circuit, PauliOperator, Operator
from scaluq import gate
import math

prec = "f32"
space = "host_serial"
n_qubits = 3

state = StateVector.Haar_random_state(n_qubits, 0, precision=prec, space=space)

circuit = Circuit(precision=prec)
circuit.add_gate(gate.X(0, precision=prec))
circuit.add_gate(gate.CNot(0, 1, precision=prec))
circuit.add_gate(gate.RX(1, math.pi / 2, precision=prec))
circuit.update_quantum_state(state)

terms = [PauliOperator("Z 0", precision=prec)]
observable = Operator(terms, precision=prec, space=space)
value = observable.get_expectation_value(state)
```

## Check Available Precision and Execution Space

By default, only `f32` and `f64`, `default` and `host_serial` are enabled. 

Check precision with {func}`precision_available <scaluq.precision_available>` or {func}`get_available_precisions <scaluq.get_available_precisions>`.

Check execution space with {func}`get_default_execution_space <scaluq.get_default_execution_space>` or {func}`get_available_execution_spaces <scaluq.get_available_execution_spaces>`.

```{note}
The value returned by `get_default_execution_space` (`'cuda'`, `'hip'`, `'sycl'`, or `'host'`) cannot be passed directly to the `space` keyword argument.
Use `'default'` to specify the execution space returned by `get_default_execution_space`.

If the available execution spaces are only `'host_serial'` and `'host'`, `'host'` is the default execution space, so you must pass `'default'` instead of `'host'` to `space`.

If the available execution spaces are `'host_serial'`, `'host'`, and one of `'cuda'`, `'hip'`, or `'sycl'`, you must pass `'default'` for `'cuda'`, `'hip'`, or `'sycl'`, as mentioned above.
In this case, `'host'` can be passed directly to `space`.
```


## Keyword argument acceptance

- {class}`scaluq.StateVector`
- {class}`scaluq.StateVectorBatched`
- {class}`scaluq.DensityMatrix`
- {class}`scaluq.Operator`
- {class}`scaluq.OperatorBatched`
- {class}`scaluq.GroupedPauliOperator`
- {func}`DenseMatrix <scaluq.gate.DenseMatrix>`
- {func}`SparseMatrix <scaluq.gate.SparseMatrix>`

accept `precision` and `space` keyword arguments, defaulting to `'f64'` and `'default'` respectively.


- {class}`scaluq.Circuit`
- {class}`scaluq.PauliOperator`
- {mod}`scaluq.gate` (`DenseMatrix` and `SparseMatrix` functions also accept `space`.)

accept `precision` keyword argument, defaulting to `'f64'`.
