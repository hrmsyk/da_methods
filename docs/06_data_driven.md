# 6. データから学習する手法：リザバーコンピューティング・時系列解析・機械学習

1〜5 章の同化手法は、予報モデルの方程式を知っていることを前提にしていました。
この章では、方程式を使わずに**時系列データだけから**学習する手法を扱います。使い方は 3 通りあります。

| 使い方 | 入力 → 出力 | 実装 | 節 |
|---|---|---|---|
| A. 予測 | 現在までの状態 → 将来の状態 | `train_forecaster`, `forecast_skill` | 6.1〜6.4 |
| B. 予報モデルの代わり | 学習した予測モデルを ETKF・LETKF の予報に使う | `ForecasterETKF` | 6.5 |
| C. 状態推定 | 観測の履歴 → 現在の状態（予報も解析もしない） | `ReservoirObserver` | 6.6 |

既存の同化手法（1〜5 章）と同じ土俵で比べられるのは B と C です。

## 6.1 共通の枠組み

間隔 $\Delta t$ の時系列 $\mathbf{x}(0), \mathbf{x}(\Delta t), \dots$ から、1 ステップの変化量を学習します。

$$
\mathbf{x}(t+\Delta t) = \mathbf{x}(t) + \mathbf{g}\left(\mathbf{x}(t), \mathbf{s}(t)\right)
$$

$\mathbf{s}(t)$ は手法ごとの「記憶」です。予測値を次の入力に戻すことを繰り返して、任意の先まで予測します（自律予測）。
入力と変化量は、学習データの平均と標準偏差で標準化します。

| 手法 | $\mathbf{g}$ の形 | 記憶 $\mathbf{s}$ | 学習 |
|---|---|---|---|
| AR | 自分自身の過去の値の線形結合 | 過去 $p-1$ ステップ | 線形回帰 |
| VAR | 全変数の過去の値の線形結合 | 過去 $p-1$ ステップ | 線形回帰 |
| アナログ法 | 似た過去の事例の、その後の変化 | なし | なし（データを保存するだけ） |
| NVAR | 過去の値とその積の線形結合 | 過去 $p-1$ ステップ | 線形回帰 |
| RC（ESN） | リザバーの状態の線形結合 | リザバーの状態 | 線形回帰 |
| MLP | 多層ニューラルネット | なし | 勾配法 |
| LSTM | 再帰型ニューラルネット | 隠れ状態とセル状態 | 勾配法 |

**近傍だけを使う学習**：Lorenz-96 のように空間的に一様なモデルでは、成分 $i$ の変化量を両側 $l$ 個までの近傍 $x_{i-l},\dots,x_{i+l}$ だけから求め、
同じ重みを全成分で共有します（`stencil=l`）。学習サンプルが成分の数だけ増え、入力の次元は小さくなります。
MLP では畳み込みニューラルネット（[Brajard et al. 2020](https://doi.org/10.1016/j.jocs.2020.101171)）、
RC では並列リザバー（[Pathak et al. 2018](https://doi.org/10.1103/PhysRevLett.120.024102)）と同じ考え方で、同化の局所化（[3.6 節](03_kalman.md)）とも共通しています。

**評価**：リード時間ごとの RMSE と、**有効予測時間**を使います。有効予測時間は、誤差のノルムを気候学的なばらつきで割った値

$$
e(t) = \frac{\|\hat{\mathbf{x}}(t) - \mathbf{x}(t)\|}{\sqrt{\mathrm{E}\|\mathbf{x} - \bar{\mathbf{x}}\|^2}}
$$

が初めて 0.4 を超えるまでの時間です。最大リヤプノフ指数 $\lambda_1$ を掛けて、誤差が $e$ 倍になる時間（リヤプノフ時間）を単位に表します。

コードとの対応：[src/forecast/common.jl](../src/forecast/common.jl)。

## 6.2 時系列解析の手法

**AR・VAR**：$p$ 次のベクトル自己回帰モデル（[Sims 1980](https://doi.org/10.2307/1912017) 以来、多変量時系列の標準的なモデル）は

$$
\Delta\mathbf{x}(t) = \mathbf{c} + \sum_{k=0}^{p-1}\mathbf{A}_k\,\mathbf{x}(t - k\Delta t)
$$

です。AR は $\mathbf{A}_k$ を対角行列に限ったもので、変数ごとに独立に予測します。線形なので、減衰・増幅・振動しか表せず、カオスは再現できません。

**アナログ法**（[Lorenz 1969](https://doi.org/10.1175/1520-0469%281969%2926%3C636%3AAPARBN%3E2.0.CO%3B2)）：過去のデータから現在の状態に近い $k$ 個の状態を探し、その後の変化から予測します。
既定では単純な平均ではなく、近傍で重み付き線形回帰をします（局所線形）。重みは距離 $d_j$ のガウス関数 $\exp\left(-d_j^2 / (2\,\mathrm{med}(d^2))\right)$ です。

**NVAR**（非線形ベクトル自己回帰, [Gauthier et al. 2021](https://doi.org/10.1038/s41467-021-25801-2)）：過去の値を並べたベクトル $\mathbf{v}(t)$ に、その成分どうしの積を加えて線形回帰します。

$$
\Delta\mathbf{x}(t) = \mathbf{W}_{\text{out}}\left[1;\ \mathbf{v}(t);\ \mathbf{v}(t)\otimes\mathbf{v}(t)\right]
$$

ある種の RC と数学的に等価で、「次世代リザバーコンピューティング」とも呼ばれます。
Lorenz-63 と Lorenz-96 の方程式は 2 次の多項式なので、**NVAR はこの 2 つのモデルに特に有利**です。比較結果を見るときは注意してください。

コードとの対応：`AR`, `VAR`, `NVAR`, `Analog`（[src/forecast/regression.jl](../src/forecast/regression.jl)）。

## 6.3 リザバーコンピューティング（RC）

### 考え方

再帰型ニューラルネットの結合をすべて学習するのは計算量が大きく、学習も不安定になりがちです。
RC は、**ランダムに決めた再帰結合（リザバー）を固定**し、リザバーの状態から出力への線形の重みだけを学習します（田中 2019；潮・中嶋 2024）。
代表的な実装がエコーステートネットワーク（ESN, [Jaeger & Haas 2004](https://doi.org/10.1126/science.1091277)）です。

### 定式化

$$
\mathbf{r}(k) = (1-a)\,\mathbf{r}(k-1) + a\tanh\left(\mathbf{W}\mathbf{r}(k-1) + \mathbf{W}_{\text{in}}\mathbf{u}(k) + \mathbf{b}\right)
$$

$$
\Delta\mathbf{x}(k) = \mathbf{W}_{\text{out}}\,[1;\ \mathbf{u}(k);\ \mathbf{r}(k)]
$$

$\mathbf{W}$、$\mathbf{W}_{\text{in}}$、$\mathbf{b}$ は乱数で決めて固定します。$a$ は漏れ率（既定は 1）です。
$\mathbf{W}_{\text{out}}$ は、計画行列 $\boldsymbol{\Phi}$（各列が 1 時刻の説明変数）と教師データ $\mathbf{Z}$ から、リッジ回帰 1 回で求まります。

$$
\mathbf{W}_{\text{out}} = \mathbf{Z}\boldsymbol{\Phi}^\top\left(\boldsymbol{\Phi}\boldsymbol{\Phi}^\top + \lambda K\mathbf{I}\right)^{-1}
$$

$K$ はサンプル数です。バイアス $\mathbf{b}$ は、tanh の奇対称性を破るために入れています。
Lorenz-63 は $(x,y,z)\to(-x,-y,z)$ の対称性を持ちますが、$\mathbf{b}=\mathbf{0}$ のリザバーは全変数の符号反転に対して対称になり、$z$ をうまく表せません。

### 使えるリザバーの条件：共通入力信号同期

同じ入力に対して同じ出力を返すには、リザバーの状態が初期状態によらず同じ状態に収束する必要があります。
これを共通入力信号同期、またはエコーステート性と呼びます（犬伏・吉村 2019）。判定には**条件付きリヤプノフ指数**

$$
\lambda = \lim_{T\to\infty}\frac{1}{T}\ln\|\delta\mathbf{r}(T)\|
$$

を使います。$\delta\mathbf{r}$ は、同じ入力のもとでのリザバーの状態の微小なずれです。$\lambda<0$ なら同期します。
入力がないときは $\mathbf{W}$ のスペクトル半径 $\rho$ が 1 未満かどうかが目安になりますが、入力があるときは $\rho > 1$ でも $\lambda < 0$ になり得ます。

### パラメータの選び方の目安

- **カオスの縁**：$\lambda$ が 0 に近い負の値のときに性能が高いことが多い、という経験則です。
- **記憶と非線形性のトレードオフ**：リザバーが線形に近いほど過去の入力を長く覚え、非線形なほど複雑な変換ができます。
  線形ノードと tanh ノードを混ぜた**混合リザバー**（[Inubushi & Yoshimura 2017](https://doi.org/10.1038/s41598-017-10257-6)）は両者を両立させる方法で、`nonlinear_fraction`（tanh ノードの割合 $p$）で使えます。

コードとの対応：`ESN`（[src/forecast/reservoir.jl](../src/forecast/reservoir.jl)）、`conditional_lyapunov`（[src/methods/reservoir.jl](../src/methods/reservoir.jl)）。

## 6.4 機械学習・深層学習の手法

**多層ニューラルネット（MLP）**：$\mathbf{a}_0 = \mathbf{x}$ から $\mathbf{a}_l = \tanh(\mathbf{W}_l\mathbf{a}_{l-1} + \mathbf{b}_l)$ を重ね、最後の層だけを線形にします。
勾配は誤差逆伝播法（[Rumelhart et al. 1986](https://doi.org/10.1038/323533a0)）で求めます。

**LSTM**（[Hochreiter & Schmidhuber 1997](https://doi.org/10.1162/neco.1997.9.8.1735)）：記憶 $\mathbf{c}$ を、入力・忘却・出力の 3 つのゲート（0〜1 の値）で制御する再帰型ニューラルネットです。

$$
\begin{aligned}
\mathbf{i},\mathbf{f},\mathbf{o} &= \text{sigmoid}\left(\mathbf{W}_{i,f,o}[\mathbf{u}(k);\mathbf{h}(k-1)] + \mathbf{b}_{i,f,o}\right),\quad
\mathbf{g} = \tanh\left(\mathbf{W}_g[\mathbf{u}(k);\mathbf{h}(k-1)] + \mathbf{b}_g\right)\\
\mathbf{c}(k) &= \mathbf{f}\circ\mathbf{c}(k-1) + \mathbf{i}\circ\mathbf{g},\qquad
\mathbf{h}(k) = \mathbf{o}\circ\tanh\mathbf{c}(k)
\end{aligned}
$$

RC と違って再帰結合の重みもすべて学習するので、時間をさかのぼる逆伝播（BPTT）が要ります。

どちらも Adam（[Kingma & Ba 2015](https://arxiv.org/abs/1412.6980)）で、1 ステップ先の変化量の平均二乗誤差を最小化します。
逆伝播は [2 章](02_variational.md)の 4D-Var の随伴モデルと同じ計算です。4D-Var は初期値についての勾配を、ニューラルネットの学習は重みについての勾配を、どちらも時間や層を逆向きにたどって求めます。
深層学習パッケージは Colab でのインストールに時間がかかるので使わず、順伝播・逆伝播を直接書いて、差分による勾配と一致することをテストで確認しています。

コードとの対応：`MLP`, `LSTM`（[src/forecast/neural.jl](../src/forecast/neural.jl)）。

## 6.5 学習した予測モデルをデータ同化に使う

ETKF に必要なのは各メンバーを先へ進めることだけなので、予報モデルを学習した予測モデルに置き換えられます。
アナログ法を使うアナログデータ同化（Lguensat et al. 2017）や、RC と EnKF を組み合わせた [Tomizawa & Sawada (2021)](https://doi.org/10.5194/gmd-14-5623-2021) などがあります。

RC や LSTM は記憶も持つので、メンバーごとに状態と記憶を並べた拡張状態 $\mathbf{z} = [\mathbf{x};\mathbf{s}]$ を進め、解析では ETKF の重みで両方を更新します。

$$
\mathbf{Z}^a = \bar{\mathbf{z}}\,\mathbf{1}^\top + \mathbf{Z}'\left(\mathbf{w}^a\mathbf{1}^\top + \mathbf{W}\right)
$$

観測されるのは $\mathbf{x}$ だけですが、アンサンブルの中で $\mathbf{x}$ と相関している記憶も一緒に修正されます。
予測モデルの誤差は、乗算的インフレーションでだけ扱っています。

コードとの対応：`ForecasterETKF`（[src/forecast/da.jl](../src/forecast/da.jl)）。

## 6.6 リザバー観測器：観測から状態を直接推定する

[Lu et al. (2017)](https://doi.org/10.1063/1.4979665) の reservoir observer は、観測できる変数の時系列をリザバーに入力し、観測できない変数を含む全変数を推定します。
予報モデルも解析の式も使わずに「観測の履歴 → 状態」の写像を直接学習するので、データ同化の代わりとして既存の手法と並べて比べられます。

観測が $q$ ステップごとにあるとき、観測時刻 $t_k$ にリザバーを 1 回進め、次の観測までの各ステップを別々の重みで求めます。

$$
\hat{\mathbf{x}}(t_k + j\Delta t) = \mathbf{W}_{\text{out},j}\,[1;\ \mathbf{r}(k)],\qquad j = 0, 1, \dots, q-1
$$

学習には、予報モデルの長期積分と、それに観測誤差を加えた模擬観測を使います。同化実験の真値は使いません。
3D-Var の $\mathbf{B}$ を気候学的共分散から作るのと同じ情報源です。学習時の観測誤差が実際と同じなので、どれだけ観測を平滑化すればよいかも学習に含まれます。
Lorenz-96 では、成分ごとに近くの観測だけを入力とする別々のリザバーを使います（`loc_radius`）。

観測の種類・誤差・間隔が変わると学習し直しが必要なことと、推定の不確実性（スプレッド）が得られないことが、アンサンブル手法に対する弱点です。

コードとの対応：`ReservoirObserver`, `train_reservoir`（[src/methods/reservoir.jl](../src/methods/reservoir.jl)）。

## 6.7 比較の結果

実験の設定と結果は [README の「比較実験」](../README.md#比較実験) にあります。

---

参考文献の一覧は [references.md](references.md) にあります。
