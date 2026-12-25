# 精度と実行スペース

## 精度
Scaluqでは、計算に使用する浮動小数点数のサイズとして`f16` `f32` `f64` `bf16`が選択できます。
ただしデフォルトのビルドオプションでは`f16` `bf16`は無効になっています。
通常は`f64`の使用が推奨されますが、量子機械学習での利用などあまり精度が必要でない場合は`f32`以下を使用すると最大2~4倍の高速化が見込めます。

各精度の指定方法と内容は以下のとおりです。
|精度|C++で指定するテンプレート引数|Pythonのキーワード引数 (`precision=`)|内容|
|-|-|-|-|
|`f16`|`Precision::F16`|`'f16'`|IEEE754 binary16|
|`f32`|`Precision::F32`|`'f32'`|IEEE754 binary32|
|`f64`|`Precision::F64`|`'f64'`|IEEE754 binary64|
|`bf16`|`Precision::BF16`|`'bf16'`|bfloat16|

```{note}
`f16` / `bf16` 精度では、計算誤差が非常に大きくなる可能性があります（場合によっては $0.1$ を超えることもあります）。
これらのオプションについては精度の検証を行っていません。
```

## 実行スペース

実行スペースは、計算を CPU と GPU のどちらで実行するかを決めます。

各実行スペースの指定方法と内容は以下のとおりです。

|実行スペース|C++で指定するテンプレート引数|Pythonのキーワード引数 (`space=`)|内容|
|-|-|-|-|
|`default`|`ExecutionSpace::Default`|`'default'`|CUDA、HIP、SYCL が有効なら GPU、そうでなければ CPU で実行|
|`host`|`ExecutionSpace::Host`|`'host'`|常に CPU で実行|
|`host_serial`|`ExecutionSpace::HostSerial`|`'host_serial'`|常に CPU で逐次実行|

## 精度と実行スペースを指定する

同じ精度、実行スペースのオブジェクト同士でしか演算を行うことができません。
例えば32bit用に作成したゲートでは64bitの`Circuit`にゲートの追加を行うことができません。

```python
from scaluq import Circuit, gate

circuit = Circuit()
circuit.add_gate(gate.X(0, precision="f32")) # エラー: Circuit のデフォルトの精度は f64
```
```
Traceback (most recent call last):
    circuit.add_gate(gate.X(0, precision="f32"))
TypeError: add_gate(): incompatible function arguments. The following argument types are supported:
    1. add_gate(self, gate: scaluq.scaluq_core.default.f64.Gate) -> None

Invoked with types: scaluq.scaluq_core.default.f64.Circuit, scaluq.scaluq_core.default.f32.Gate
```

精度と実行スペースを調整する際は、それらを慎重に確認してください。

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

## 利用可能な精度と実行スペースを確認する

デフォルトでは`f32`と`f64`、`default`と`host_serial`が有効です。

{func}`precision_available <scaluq.precision_available>` か {func}`get_available_precisions <scaluq.get_available_precisions>` によって精度を確認できます。

{func}`get_default_execution_space <scaluq.get_default_execution_space>` か {func}`get_available_execution_spaces <scaluq.get_available_execution_spaces>`  によって実行スペースを確認できます。

```{note}
`cuda`、`hip`、`sycl`、`host` をデフォルトの実行スペースとして確認された場合それらはキーワード引数として使うことはできません。
`get_default_execution_space` の結果をキーワード引数として指定するには `default` を使います。

利用可能な実行スペースが`host_serial`と`host`のみである場合、`host`は`default`として扱われるためキーワード引数としては`default`を渡す必要があります。

利用可能な実行スペースが`host_serial`と`host`に加えて、`cuda`、`hip`、`sycl`のいずれかである場合、`cuda`、`hip`、`sycl`は先述の通り`default`として指定する必要があります。
この際、`host`はキーワード引数としてそのまま指定することが可能です。
```


## キーワード引数の受け入れ

- {class}`scaluq.StateVector`
- {class}`scaluq.StateVectorBatched`
- {class}`scaluq.DensityMatrix`
- {class}`scaluq.Operator`
- {class}`scaluq.OperatorBatched`
- {class}`scaluq.GroupedPauliOperator`
- {func}`DenseMatrix <scaluq.gate.DenseMatrix>`
- {func}`SparseMatrix <scaluq.gate.SparseMatrix>`

では`precision`と`space`のキーワード引数を受け入れます。デフォルトではそれぞれ`'f64'`と`'default'`になっています。


- {class}`scaluq.Circuit`
- {class}`scaluq.PauliOperator`
- {mod}`scaluq.gate` (`DenseMatrix`と`SparseMatrix`関数は`space`も受け入れます。)

では`precision`のキーワード引数を受け入れます。デフォルトでは`'f64'`になっています。
