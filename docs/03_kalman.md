# 3. カルマンフィルタ系：EKF と EnKF（PO 法・ETKF・LETKF）

カルマンフィルタ系の手法は、状態の推定値と並んでその誤差共分散も予報し、観測が来るたびに逐次的に更新します。
変分法との最大の違いは、背景誤差共分散が時間とともに変わる（「流れに依存する」）ことです。

## 3.1 カルマンフィルタ（線形の場合）

線形モデル $\mathbf{x}_{k+1} = \mathbf{M}\mathbf{x}_k + \boldsymbol{\eta}_k$（$\boldsymbol{\eta}_k \sim \mathcal{N}(\mathbf{0},\mathbf{Q})$）と
線形観測 $\mathbf{y}_k = \mathbf{H}\mathbf{x}_k + \boldsymbol{\varepsilon}_k$ に対する最適な推定は、
[Kalman (1960)](https://doi.org/10.1115/1.3662552) の次の 2 段階を交互に繰り返すことで得られます。

**予報**

$$
\mathbf{x}^f_{k+1} = \mathbf{M}\mathbf{x}^a_k,\qquad
\mathbf{P}^f_{k+1} = \mathbf{M}\mathbf{P}^a_k\mathbf{M}^\top + \mathbf{Q}
$$

**解析**

$$
\mathbf{K}_k = \mathbf{P}^f_k\mathbf{H}^\top\left(\mathbf{H}\mathbf{P}^f_k\mathbf{H}^\top + \mathbf{R}\right)^{-1}
$$

$$
\mathbf{x}^a_k = \mathbf{x}^f_k + \mathbf{K}_k\left(\mathbf{y}_k - \mathbf{H}\mathbf{x}^f_k\right),\qquad
\mathbf{P}^a_k = \left(\mathbf{I} - \mathbf{K}_k\mathbf{H}\right)\mathbf{P}^f_k
$$

$\mathbf{K}_k$ はカルマンゲイン、$\mathbf{y}_k - \mathbf{H}\mathbf{x}^f_k$ はイノベーション（観測と予報の差）です。
解析式は 3D-Var の閉じた解（[2.2 節](02_variational.md#22-3d-var)）で $\mathbf{B}$ を $\mathbf{P}^f_k$ に置き換えたものです。
線形・ガウスで $\mathbf{Q} = \mathbf{0}$ の場合、窓の初めの $\mathbf{B}$ が $\mathbf{P}^f$ と等しければ、強拘束 4D-Var の窓の終わりの解析は、同じ窓の観測を同化したカルマンフィルタの解析と一致します。

## 3.2 拡張カルマンフィルタ（EKF）

非線形モデルでは、状態を非線形モデルで予報し、誤差共分散を接線形モデル $\mathbf{M}_k$ で予報します。

$$
\mathbf{x}^f_{k+1} = \mathcal{M}(\mathbf{x}^a_k),\qquad
\mathbf{P}^f_{k+1} = \rho\,\mathbf{M}_k\mathbf{P}^a_k\mathbf{M}_k^\top + \mathbf{Q},\qquad
\mathbf{M}_k = \left.\frac{\partial\mathcal{M}}{\partial\mathbf{x}}\right|_{\mathbf{x}^a_k}
$$

解析は線形の場合と同じです。$\mathbf{M}_k$ は手書きの接線形（`jac=:tl`）か、ソルバーを通した自動微分（`jac=:autodiff`）で求めます。
観測間隔が $\Delta k_{\text{obs}}$ ステップのときは、予報を 1 ステップずつ $\Delta k_{\text{obs}}$ 回繰り返します。

### 乗算的インフレーション

完全モデル（$\mathbf{Q} = \mathbf{0}$）でも、接線形近似で無視した高次の項のために $\mathbf{P}^f$ は真の誤差より小さく見積もられがちです。
$\mathbf{P}^f$ が小さすぎると観測を軽視するようになり、推定が真値から離れていく（フィルタ発散）ことがあります。
これを防ぐため、予報誤差共分散に 1 より少し大きな係数 $\rho$ を掛けます（乗算的インフレーション、
[Anderson & Anderson 1999](https://doi.org/10.1175/1520-0493%281999%29127%3C2741%3AAMCIOT%3E2.0.CO%3B2)）。
EKF では 1 モデルステップごとに $\rho$ を掛けます。ノートブックの例では、Lorenz-63 で $\rho = 1$ のとき RMSE 5.4 だったものが $\rho = 1.02$ で 0.36 になります。

EKF の計算量は $\mathbf{P}$ の予報に $O(n_x^3)$ かかり（$\mathbf{M}_k$ を作るのにも $n_x$ 回の接線形積分が要る）、大きなモデルには使えません。

コードとの対応：`EKF(; P0, Q, inflation=1.0, jac=:tl | :autodiff)`（[src/methods/ekf.jl](../src/methods/ekf.jl)）。

## 3.3 アンサンブルカルマンフィルタ（EnKF）の考え方

[Evensen (1994)](https://doi.org/10.1029/94JC00572) は、誤差共分散を $m$ 個のアンサンブルメンバー $\{\mathbf{x}^{(i)}\}_{i=1}^m$ の標本共分散で置き換えました。
各メンバーを非線形モデルでそのまま予報するので、接線形モデルは不要です。

$$
\bar{\mathbf{x}} = \frac1m\sum_{i=1}^m\mathbf{x}^{(i)},\qquad
\mathbf{X} = \frac{1}{\sqrt{m-1}}\left[\mathbf{x}^{(1)}-\bar{\mathbf{x}},\ \dots,\ \mathbf{x}^{(m)}-\bar{\mathbf{x}}\right],\qquad
\mathbf{P}^f \approx \mathbf{X}^f\mathbf{X}^{f\top}
$$

観測空間の摂動を $\mathbf{Y}^f = \mathbf{H}\mathbf{X}^f$ とすると、カルマンゲインは

$$
\mathbf{K} = \mathbf{X}^f\mathbf{Y}^{f\top}\left(\mathbf{Y}^f\mathbf{Y}^{f\top} + \mathbf{R}\right)^{-1}
$$

と書けます。EnKF の解析の作り方には、観測に乱数の摂動を加える「摂動観測法」と、乱数を使わない「平方根フィルタ」の 2 系統があります。

**インフレーション**：EnKF では解析の直前に予報摂動を $\sqrt{\rho}$ 倍します（$\mathbf{P}^f$ が $\rho$ 倍になる）。
メンバー数が少ないと標本共分散が真の誤差を過小評価しやすいので、$\rho$ は 1 より少し大きくします。

## 3.4 摂動観測法（EnKF-PO）

[Burgers et al. (1998)](https://doi.org/10.1175/1520-0493%281998%29126%3C1719%3AASITEK%3E2.0.CO%3B2) と
[Houtekamer & Mitchell (1998)](https://doi.org/10.1175/1520-0493%281998%29126%3C0796%3ADAUAEK%3E2.0.CO%3B2) は、
各メンバーを観測誤差と同じ分布の乱数で摂動した観測に同化させる必要があることを示しました。

$$
\mathbf{x}^{a(i)} = \mathbf{x}^{f(i)} + \mathbf{K}\left(\mathbf{y} + \boldsymbol{\varepsilon}^{(i)} - \mathbf{H}\mathbf{x}^{f(i)}\right),\qquad
\boldsymbol{\varepsilon}^{(i)} \sim \mathcal{N}(\mathbf{0},\mathbf{R})
$$

摂動しないと解析アンサンブルの共分散が $(\mathbf{I}-\mathbf{K}\mathbf{H})\mathbf{P}^f(\mathbf{I}-\mathbf{K}\mathbf{H})^\top$ となり、
正しい $(\mathbf{I}-\mathbf{K}\mathbf{H})\mathbf{P}^f$ より小さくなります。
実装では摂動の標本平均を引いて $\sum_i\boldsymbol{\varepsilon}^{(i)} = \mathbf{0}$ とし、解析平均が平均の式と厳密に一致するようにしています。

コードとの対応：`EnKF_PO(; m=10, inflation=1.0)`（[src/methods/enkf.jl](../src/methods/enkf.jl)）。

## 3.5 アンサンブル変換カルマンフィルタ（ETKF）

[Bishop et al. (2001)](https://doi.org/10.1175/1520-0493%282001%29129%3C0420%3AASWTET%3E2.0.CO%3B2) の ETKF は、
解析アンサンブルを予報摂動の線形結合として決定論的に作る平方根フィルタです。
ここでは [Hunt et al. (2007)](https://doi.org/10.1016/j.physd.2006.11.008) の定式化に従います。

解析を $m$ 次元の重みの空間で考え、$\mathbf{x} = \bar{\mathbf{x}}^f + \mathbf{X}^f\mathbf{w}$ とおきます。
以下では摂動を $\sqrt{m-1}$ で割らない形 $\mathbf{X}^f = [\mathbf{x}^{f(1)}-\bar{\mathbf{x}}^f,\dots]$、$\mathbf{Y}^f = \mathbf{H}\mathbf{X}^f$ を使います。
重み空間での解析誤差共分散、平均の重み、変換行列は

$$
\tilde{\mathbf{P}}^a = \left[\frac{(m-1)}{\rho}\mathbf{I} + \mathbf{Y}^{f\top}\mathbf{R}^{-1}\mathbf{Y}^f\right]^{-1}
$$

$$
\bar{\mathbf{w}}^a = \tilde{\mathbf{P}}^a\,\mathbf{Y}^{f\top}\mathbf{R}^{-1}\left(\mathbf{y} - \mathbf{H}\bar{\mathbf{x}}^f\right),\qquad
\mathbf{W}^a = \left[(m-1)\,\tilde{\mathbf{P}}^a\right]^{1/2}
$$

で、解析アンサンブルは

$$
\mathbf{x}^{a(i)} = \bar{\mathbf{x}}^f + \mathbf{X}^f\left(\bar{\mathbf{w}}^a + \mathbf{w}^{a(i)}\right)
$$

です（$\mathbf{w}^{a(i)}$ は $\mathbf{W}^a$ の第 $i$ 列）。
$1/\rho$ の因子は乗算的インフレーションで、実装では代わりに $\mathbf{X}^f$ を先に $\sqrt{\rho}$ 倍しています（両者は等価）。
$\mathbf{W}^a$ に対称平方根を使うと解析摂動の平均が 0 に保たれ、解析アンサンブルが予報アンサンブルに最も近くなります
（Hunt et al. 2007）。計算はすべて $m\times m$ 行列で行うので、メンバー数が少なければ状態次元が大きくても安価です。

コードとの対応：`ETKF(; m=10, inflation=1.0)`、`etkf_weights(Yb, d, Rinv, m)`（[src/methods/enkf.jl](../src/methods/enkf.jl)）。

## 3.6 局所化 ETKF（LETKF）と Gaspari–Cohn 関数

### なぜ局所化が要るか

メンバー数 $m$ が状態次元 $n_x$ より小さいと、標本共分散は階数が $m-1$ 以下で、遠く離れた無関係な成分の間にも
見かけの相関（サンプリング誤差）が生じます。そのため遠くの観測が誤って状態を修正し、解析が悪化します
（[Houtekamer & Mitchell 2001](https://doi.org/10.1175/1520-0493%282001%29129%3C0123%3AASEKFF%3E2.0.CO%3B2)）。

### LETKF

[Hunt et al. (2007)](https://doi.org/10.1016/j.physd.2006.11.008) の LETKF は、状態の成分（格子点）ごとに独立に ETKF を行い、
その格子点に近い観測だけを使います。格子点 $i$ と観測 $l$ の距離を $d_{il}$、局所化半径を $L$ として、
観測誤差の逆行列を距離に応じて重み付けします（R 局所化）。

$$
\left(\mathbf{R}^{-1}_{\text{loc},i}\right)_{ll'} = \sqrt{w_{il}}\,\left(\mathbf{R}^{-1}\right)_{ll'}\,\sqrt{w_{il'}},\qquad
w_{il} = G\!\left(\frac{d_{il}}{L}\right)
$$

この $\mathbf{R}^{-1}_{\text{loc},i}$ を 3.5 節の式の $\mathbf{R}^{-1}$ に代入し、$w_{il} > 0$ の観測だけで重み $\bar{\mathbf{w}}^a_i$、$\mathbf{W}^a_i$ を計算して、
格子点 $i$ の解析値だけを作ります。重みが 0 の観測は、その格子点の解析に効きません。
$L = \infty$ のとき（すべての重みが 1）、LETKF は ETKF と一致します。

Lorenz-96 では成分番号の差を周期的に測ったもの $d_{il} = \min(|i-l|,\ n - |i-l|)$ を距離とします。
空間構造のない Lorenz-63 では、局所化は効果がありません（ノートブックでは $L = \infty$ が最良でした）。
40 変数の Lorenz-96 で 10 メンバーのとき、ETKF の RMSE 4.3 が、LETKF（$L = 4$）で 0.23 になります。

### Gaspari–Cohn 関数

重み関数 $G$ には、ガウス関数に似た形で $r \ge 2$ で厳密に 0 になる、
[Gaspari & Cohn (1999)](https://doi.org/10.1002/qj.49712555417) の 5 次の区分有理関数を使います（$r = d/L$）。

$$
G(r) =
\begin{cases}
1 - \dfrac53 r^2 + \dfrac58 r^3 + \dfrac12 r^4 - \dfrac14 r^5, & 0 \le r \le 1, \\[2mm]
4 - 5r + \dfrac53 r^2 + \dfrac58 r^3 - \dfrac12 r^4 + \dfrac1{12} r^5 - \dfrac{2}{3r}, & 1 < r < 2, \\[2mm]
0, & r \ge 2
\end{cases}
$$

コードとの対応：`LETKF(; m=10, inflation=1.0, loc_radius=Inf)`、`gaspari_cohn(r)`、`cyclic_distance(i, j, n)`（[src/methods/enkf.jl](../src/methods/enkf.jl)）。

## 3.7 手法の比較のまとめ

| 手法 | 誤差共分散 | 接線形・随伴 | 乱数 | 主な調整パラメータ |
|---|---|---|---|---|
| 3D-Var | 一定の $\mathbf{B}$ | 不要 | 不要 | $\mathbf{B}$ の大きさ $\alpha$ |
| 4D-Var | 窓の初めは一定の $\mathbf{B}$、窓内はモデルで暗に発展 | 随伴が必要（または自動微分） | 不要 | $\alpha$、窓の長さ |
| EKF | $\mathbf{P}$ を接線形で予報 | 接線形が必要（または自動微分） | 不要 | $\rho$ |
| EnKF-PO | アンサンブル | 不要 | 摂動観測 | $m$、$\rho$ |
| ETKF | アンサンブル | 不要 | 不要 | $m$、$\rho$ |
| LETKF | アンサンブル＋局所化 | 不要 | 不要 | $m$、$\rho$、$L$ |

EnKF 全般の解説は [Evensen (2009)](https://doi.org/10.1007/978-3-642-03711-5) や [Carrassi et al. (2018)](https://doi.org/10.1002/wcc.535) が詳しいです。

---

参考文献の一覧は [references.md](references.md) にあります。
