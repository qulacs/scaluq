# 量子演算子

量子演算子は量子状態に作用する数学的な演算対象であり、一般に物理的な観測可能量 (エネルギーなど)や状態変換を記述するために用いられます。

Scaluqにおいて、量子演算子は{class}`scaluq.Operator`で表されます。
これは1つ以上の{class}`scaluq.PauliOperator`インスタンスにより構成されます。

## PauliOperator

{class}`scaluq.PauliOperator`は、特定の量子ビットに作用するパウリ演算子 (I,X,Y,Z)のテンソル積に、複素係数 (coef)を乗じたものを表します。

パウリ演算子は文字列、リスト、ビットマスクを使って、柔軟に定義できます。

```py
from scaluq import PauliOperator

# 1. 文字列により初期化
# 量子ビットのインデックス0にX、量子ビットのインデックス2にYを適用する。
p1 = PauliOperator("X 0 Y 2", coef=1.0)

# 2. ターゲット量子ビットとパウリIDリストにより初期化
# IDs: 0=I, 1=X, 2=Y, 3=Z
p2 = PauliOperator.from_targets_and_pauli_ids(target_qubit_list=[0, 1, 2], pauli_id_list=[1, 0, 2], coef=1.0)

# 3. ビットマスクにより初期化
# bit_flip_mask: Xの位置, phase_flip_mask: Zの位置
p3 = PauliOperator.from_XZ_mask(bit_flip_mask=0b101, phase_flip_mask=0b010, coef=1.0)
```

## Operator

{class}`scaluq.Operator`は複数の{class}`scaluq.PauliOperator`の項の和で定義される一般的な演算子 (ハミルトニアンなど)を表します。

```py
from scaluq import Operator, PauliOperator

#prepare two pauli
pauli1 = PauliOperator("Z 0 Z 1", coef=0.5) # (0.5 + 0.0j) Z0 Z1
pauli2 = PauliOperator("Z 0 Z 1", coef=0.3) # (0.3 + 0.0j) Z0 Z1
terms = [pauli1, pauli2]

op1 = Operator(terms)
print(op1) # (0.5 + 0.0j) Z0 Z1，(0.3 + 0.0j) Z0 Z1

# 同じパウリ文字列の項を統合することで演算子を最適化できます。
op1.optimize()
print(op1) # (0.8 + 0.0j) Z0 Z1
```

## 期待値の計算と遷移振幅

定義した演算子を用いて、{class}`scaluq.StateVector`から物理的な情報を取得できます。

```py
from scaluq import Operator, PauliOperator, StateVector

# ハール測度を用いてランダムな状態ベクトルに初期化
state = StateVector.Haar_random_state(2)

# 1. 期待値: <state|op|state>　を取得する
pauli = PauliOperator("Z 0 X 1", coef=1.0)
op = Operator([pauli])
exp_val = op.get_expectation_value(state)
print(f"Expectation value: {exp_val}") # e.g., (0.16471708718595834+0j)

# 2. 遷移振幅: <target_state|op|state>　を取得する
# 1番目の引数は "Bra" 、2番目の引数は "Ket" 。
target_state = StateVector.Haar_random_state(2) 
trans_amp = op.get_transition_amplitude(target_state, state) 
print(f"Transition amplitude: {trans_amp}") # e.g., (0.2589420813971237+0.355705558096908j)
```

### パウリ演算子の和の適用

{func}`apply_add(input, output, coef) <scaluq.PauliOperator.apply_add>` はPが保持する係数も含めて `coef * P * input` を `output` に加算します。 `input` と `output` は実体の異なる状態ベクトルである必要があり、実体が同じ状態ベクトルを両方に渡した場合の動作は未定義です。

### グループ化されたパウリ演算子の和

{class}`GroupedPauliOperator(n_qubits, terms, cache_budget=0) <scaluq.GroupedPauliOperator>` は `PauliOperator` のリストのスナップショットを取り、X/Y のビット反転マスクが等しい項をまとめます。
{func}`apply_add(input, output, coef=1) <scaluq.GroupedPauliOperator.apply_add>` は `coef * H * input` を `output` に加算します。 `input` と `output` は実体の異なる状態ベクトルである必要があり、実体が同じ状態ベクトルを両方に渡した場合の動作は未定義です。
{func}`get_expectation_value(state) <scaluq.GroupedPauliOperator.get_expectation_value>` と {func}`get_transition_amplitude(bra, ket) <scaluq.GroupedPauliOperator.get_transition_amplitude>` も提供し、いずれも複素係数を保持します。

キャッシュ予算はバイト単位で、項のメタデータを除く対角重み配列を対象とします。すべての配列が収まる場合、構築に $O(L 2^n)$、各適用・遷移振幅の計算に $O(G 2^n)$ かかります（ $L$ は項数、 $G$ はグループ数）。収まらない場合は呼び出しごとに項を逐次評価し、$O(L 2^n)$ かかります。既定の予算は 0 です。{func}`n_groups <scaluq.GroupedPauliOperator.n_groups>` と {func}`is_cached <scaluq.GroupedPauliOperator.is_cached>` で選択された表現を確認できます。
