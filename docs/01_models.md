# 1. モデル・時間積分・双子実験

この章では、同化手法を試すための「舞台」を数式で説明します。
カオス力学系のモデル（Lorenz-63、Lorenz-96、2 スケール Lorenz-96）、その時間積分（RK4）、
接線形・随伴モデル、双子実験、評価指標の順に扱います。

記号の約束（全章共通）：

| 記号 | 意味 | 次元 |
|---|---|---|
| $\mathbf{x}$ | 状態ベクトル | $n_x$ |
| $\mathbf{y}$ | 観測ベクトル | $n_y$ |
| $\mathcal{M}$, $\mathbf{M}$ | 非線形モデル（1 ステップ）、その接線形行列 | |
| $\mathbf{H}$ | 線形観測演算子 | $n_y\times n_x$ |
| $\mathbf{B}$, $\mathbf{R}$ | 背景誤差共分散、観測誤差共分散 | |
| 上付き $t, b, f, a$ | 真値、第一推定値（背景）、予報、解析 | |

## 1.1 Lorenz-63 モデル

[Lorenz (1963)](https://doi.org/10.1175/1520-0469%281963%29020%3C0130%3ADNF%3E2.0.CO%3B2) が熱対流を 3 変数に縮約して得た常微分方程式です。

$$
\frac{dx}{dt} = \sigma (y - x),\qquad
\frac{dy}{dt} = x(\rho - z) - y,\qquad
\frac{dz}{dt} = xy - \beta z
$$

標準的なパラメータ $\sigma = 10,\ \rho = 28,\ \beta = 8/3$ でカオス的にふるまい、
2 枚の「翼」をもつストレンジアトラクタの上を不規則に行き来します。
最大リアプノフ指数は約 0.9 で、誤差はおよそ $1/0.9 \approx 1.1$ 時間単位で $e$ 倍に増えます。

接線形モデルと随伴モデルに使う右辺のヤコビアン $\mathbf{J}(\mathbf{x}) = \partial \mathbf{f}/\partial \mathbf{x}$ は

$$
\mathbf{J}(\mathbf{x}) =
\begin{pmatrix}
-\sigma & \sigma & 0 \\
\rho - z & -1 & -x \\
y & x & -\beta
\end{pmatrix}
$$

です。

コードとの対応：`Lorenz63(; σ=10.0, ρ=28.0, β=8/3, dt=0.01)`、右辺 `tendency`、ヤコビアン `jacobian`（[src/models/lorenz63.jl](../src/models/lorenz63.jl)）。

## 1.2 Lorenz-96 モデル

[Lorenz (2006)](https://doi.org/10.1017/CBO9780511617652.004)（1996 年の ECMWF セミナーの論文）が導入し、
[Lorenz & Emanuel (1998)](https://doi.org/10.1175/1520-0469%281998%29055%3C0399%3AOSFSWO%3E2.0.CO%3B2) で観測網の設計に使われた、
緯度円上の大気を模したモデルです。

$$
\frac{dx_i}{dt} = (x_{i+1} - x_{i-2})\,x_{i-1} - x_i + F,\qquad i = 1,\dots,n
$$

添字は周期的に扱います（$x_0 = x_n,\ x_{-1} = x_{n-1},\ x_{n+1} = x_1$）。
右辺の 3 項はそれぞれ移流（エネルギーを保存する 2 次の非線形項）、散逸、外力を表します。
既定は $n = 40,\ F = 8,\ \Delta t = 0.05$ で、$\Delta t = 0.05$ は誤差成長の速さから見て大気の約 6 時間に相当します（Lorenz & Emanuel 1998）。

ヤコビアンは帯状で、非ゼロ成分は

$$
\frac{\partial f_i}{\partial x_{i-2}} = -x_{i-1},\quad
\frac{\partial f_i}{\partial x_{i-1}} = x_{i+1} - x_{i-2},\quad
\frac{\partial f_i}{\partial x_{i}} = -1,\quad
\frac{\partial f_i}{\partial x_{i+1}} = x_{i-1}
$$

です。隣り合う成分の間に相関があるので、LETKF の局所化（[3 章](03_kalman.md)）の効果が見えます。

コードとの対応：`Lorenz96(; n=40, F=8.0, dt=0.05)`（[src/models/lorenz96.jl](../src/models/lorenz96.jl)）。

## 1.3 2 スケール Lorenz-96 モデル

同じ Lorenz (2006) が、遅い大規模変数 $X_k$（$k = 1,\dots,K$）と、それぞれに結合した速い小規模変数
$Y_{j,k}$（$j = 1,\dots,J$）からなる 2 スケール版を示しています。

$$
\frac{dX_k}{dt} = (X_{k+1} - X_{k-2})\,X_{k-1} - X_k + F - \frac{hc}{b}\sum_{j=1}^{J} Y_{j,k}
$$

$$
\frac{dY_{j,k}}{dt} = -cb\,Y_{j+1,k}\,(Y_{j+2,k} - Y_{j-1,k}) - c\,Y_{j,k} + \frac{hc}{b} X_k
$$

$h$ は結合の強さ、$c$ は時間スケールの比、$b$ は振幅の比です。
$Y$ は全体で 1 本の周期列 $Y_1,\dots,Y_{KJ}$（$Y_{j,k} = Y_{(k-1)J+j}$）として並べます。
既定値 $K = 8,\ J = 32,\ F = 20,\ h = 1,\ c = b = 10$ は [Arnold et al. (2013)](https://doi.org/10.1098/rsta.2011.0479) の設定です。
速い変数があるので時間刻みは $\Delta t = 0.005$ と小さくしています。

このモデルは「モデル誤差」のある実験に使います。真値を 2 スケールモデルで作り、
遅い変数 $X$ だけを観測し、速い変数の効果を無視した 1 スケールの Lorenz-96（$n = K$）で予報します。
予報モデルからは $-\frac{hc}{b}\sum_j Y_{j,k}$ の項が抜けるので、予報モデルは真値と系統的に異なります。

コードとの対応：`Lorenz96TwoScale(; K=8, J=32, F=20.0, h=1.0, c=10.0, b=10.0, dt=0.005)`、
`make_twin(Lorenz96(n=8, F=20); truth_model=Lorenz96TwoScale(K=8))`（[src/models/lorenz96_2scale.jl](../src/models/lorenz96_2scale.jl)）。

## 1.4 時間積分：固定ステップ RK4

$\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x})$ を時間刻み $\Delta t$ の 4 次ルンゲ・クッタ法で積分します。
1 ステップ $\mathbf{x}_{k+1} = \mathcal{M}(\mathbf{x}_k)$ は

$$
\begin{aligned}
\mathbf{k}_1 &= \mathbf{f}(\mathbf{x}_k), &
\mathbf{k}_2 &= \mathbf{f}\!\left(\mathbf{x}_k + \tfrac{\Delta t}{2}\mathbf{k}_1\right), \\
\mathbf{k}_3 &= \mathbf{f}\!\left(\mathbf{x}_k + \tfrac{\Delta t}{2}\mathbf{k}_2\right), &
\mathbf{k}_4 &= \mathbf{f}\!\left(\mathbf{x}_k + \Delta t\,\mathbf{k}_3\right), \\
\mathbf{x}_{k+1} &= \mathbf{x}_k + \tfrac{\Delta t}{6}\left(\mathbf{k}_1 + 2\mathbf{k}_2 + 2\mathbf{k}_3 + \mathbf{k}_4\right). & &
\end{aligned}
$$

積分は [DifferentialEquations.jl](https://doi.org/10.5334/jors.151)（Rackauckas & Nie 2017）の OrdinaryDiffEq の `RK4()` を、
`adaptive=false, dt=Δt` の固定ステップで使います。固定ステップにするのは、下の手書きの接線形・随伴モデルが
ソルバーの計算と離散的に一致するようにするためです。

## 1.5 接線形モデルと随伴モデル

### 接線形モデル（TL）

初期値の小さな摂動 $\delta\mathbf{x}_k$ の時間発展を 1 次まで近似したものが接線形モデルです。

$$
\delta\mathbf{x}_{k+1} = \mathbf{M}_k\,\delta\mathbf{x}_k,\qquad
\mathbf{M}_k = \left.\frac{\partial \mathcal{M}}{\partial \mathbf{x}}\right|_{\mathbf{x}_k}
$$

ここでは「離散化してから微分する（discretize-then-differentiate）」方針をとり、RK4 の 1 ステップそのものを微分します。
連鎖律より、各段の摂動は

$$
\begin{aligned}
\delta\mathbf{k}_1 &= \mathbf{J}(\mathbf{x}_k)\,\delta\mathbf{x}_k, \\
\delta\mathbf{k}_2 &= \mathbf{J}\!\left(\mathbf{x}_k + \tfrac{\Delta t}{2}\mathbf{k}_1\right)\left(\delta\mathbf{x}_k + \tfrac{\Delta t}{2}\delta\mathbf{k}_1\right), \\
\delta\mathbf{k}_3 &= \mathbf{J}\!\left(\mathbf{x}_k + \tfrac{\Delta t}{2}\mathbf{k}_2\right)\left(\delta\mathbf{x}_k + \tfrac{\Delta t}{2}\delta\mathbf{k}_2\right), \\
\delta\mathbf{k}_4 &= \mathbf{J}\!\left(\mathbf{x}_k + \Delta t\,\mathbf{k}_3\right)\left(\delta\mathbf{x}_k + \Delta t\,\delta\mathbf{k}_3\right), \\
\delta\mathbf{x}_{k+1} &= \delta\mathbf{x}_k + \tfrac{\Delta t}{6}\left(\delta\mathbf{k}_1 + 2\delta\mathbf{k}_2 + 2\delta\mathbf{k}_3 + \delta\mathbf{k}_4\right)
\end{aligned}
$$

となります。$n$ ステップ分は $\mathbf{M}_{0\to n} = \mathbf{M}_{n-1}\cdots\mathbf{M}_1\mathbf{M}_0$ です。

### 随伴モデル（ADJ）

随伴モデルは接線形の転置 $\mathbf{M}_k^\top$ を作用させる計算です。
上の TL の各行を逆順にたどり、各段の転置をとって随伴変数 $\boldsymbol{\lambda}$ に作用させます
（$\boldsymbol{\lambda}_{k_1}$ などは各段に対応する随伴変数）。

$$
\begin{aligned}
&\boldsymbol{\lambda}_{k_1} = \tfrac{\Delta t}{6}\boldsymbol{\lambda},\quad
\boldsymbol{\lambda}_{k_2} = \tfrac{\Delta t}{3}\boldsymbol{\lambda},\quad
\boldsymbol{\lambda}_{k_3} = \tfrac{\Delta t}{3}\boldsymbol{\lambda},\quad
\boldsymbol{\lambda}_{k_4} = \tfrac{\Delta t}{6}\boldsymbol{\lambda},\quad
\boldsymbol{\lambda}_{x} = \boldsymbol{\lambda}, \\
&\mathbf{a}_4 = \mathbf{J}_4^\top\boldsymbol{\lambda}_{k_4}:\quad \boldsymbol{\lambda}_x \mathrel{+}= \mathbf{a}_4,\ \ \boldsymbol{\lambda}_{k_3} \mathrel{+}= \Delta t\,\mathbf{a}_4, \\
&\mathbf{a}_3 = \mathbf{J}_3^\top\boldsymbol{\lambda}_{k_3}:\quad \boldsymbol{\lambda}_x \mathrel{+}= \mathbf{a}_3,\ \ \boldsymbol{\lambda}_{k_2} \mathrel{+}= \tfrac{\Delta t}{2}\mathbf{a}_3, \\
&\mathbf{a}_2 = \mathbf{J}_2^\top\boldsymbol{\lambda}_{k_2}:\quad \boldsymbol{\lambda}_x \mathrel{+}= \mathbf{a}_2,\ \ \boldsymbol{\lambda}_{k_1} \mathrel{+}= \tfrac{\Delta t}{2}\mathbf{a}_2, \\
&\boldsymbol{\lambda}_x \mathrel{+}= \mathbf{J}_1^\top\boldsymbol{\lambda}_{k_1}
\end{aligned}
$$

結果の $\boldsymbol{\lambda}_x$ が $\mathbf{M}_k^\top\boldsymbol{\lambda}$ です（$\mathbf{J}_s$ は第 $s$ 段の評価点でのヤコビアン）。

### 正しさの確認

TL と ADJ は次の 2 つの検定で確認します（[test/](../test/)）。

1. **TL 検定**：$\alpha \to 0$ で
   $\dfrac{\|\mathcal{M}(\mathbf{x} + \alpha\,\delta\mathbf{x}) - \mathcal{M}(\mathbf{x})\|}{\|\alpha\,\mathbf{M}\,\delta\mathbf{x}\|} \to 1$。
2. **随伴検定**：任意の $\delta\mathbf{x}$、$\boldsymbol{\lambda}$ に対し
   $\langle \mathbf{M}\,\delta\mathbf{x},\ \boldsymbol{\lambda}\rangle = \langle \delta\mathbf{x},\ \mathbf{M}^\top\boldsymbol{\lambda}\rangle$
   が丸め誤差の範囲（相対誤差 $10^{-14}$ 程度）で成り立つ。

さらに、ソルバーを通した積分を前進モード自動微分 [ForwardDiff.jl](https://arxiv.org/abs/1607.07892)（Revels et al. 2016）で
微分したヤコビアンとも一致することを確かめています。

コードとの対応：`tl_step`、`adj_step`、`tl_forecast`、`adj_forecast`、`tl_matrix`、`autodiff_matrix`（[src/models/tangent.jl](../src/models/tangent.jl)）。

## 1.6 双子実験

同化手法の性能を真値と比べて評価するため、真値も観測もモデルで作る「双子実験（identical twin experiment）」を使います。

1. 適当な初期値から長く積分してアトラクタに乗せ（スピンアップ）、その点を真値の初期値 $\mathbf{x}^t_0$ とする。
2. 真値の軌道 $\mathbf{x}^t_k = \mathcal{M}(\mathbf{x}^t_{k-1})$ を作る。
3. $\Delta k_{\text{obs}}$ ステップごとに観測を作る：
   $$
   \mathbf{y}_k = \mathbf{H}\mathbf{x}^t_k + \boldsymbol{\varepsilon}_k,\qquad \boldsymbol{\varepsilon}_k \sim \mathcal{N}(\mathbf{0}, \mathbf{R}),\quad \mathbf{R} = \sigma_o^2\mathbf{I}
   $$
4. 初期時刻の第一推定値を $\mathbf{x}^b_0 = \mathbf{x}^t_0 + \sigma_b\boldsymbol{\eta}$（$\boldsymbol{\eta} \sim \mathcal{N}(\mathbf{0},\mathbf{I})$）とする。
5. 同化手法は $\mathbf{x}^b_0$ と観測 $\{\mathbf{y}_k\}$ だけを見て状態を推定し、それを真値と比べる。

予報モデルと真値のモデルが同じなら「完全モデル」の実験、異なる（2 スケール→1 スケール）なら「モデル誤差あり」の実験です。

比較実験の基準設定（[scripts/common.jl](../scripts/common.jl)）は、Lorenz-63 で全成分観測、観測間隔 8 ステップ（$0.08$ 時間単位）、
$\sigma_o = \sqrt{2}$、5000 ステップ、乱数シード 5 通りです。

コードとの対応：`LinearObs(nx; idx, σo)`、`make_twin(model; nsteps, obs_interval, obs, truth_model, σb0, rng)`（[src/twin.jl](../src/twin.jl)）。

## 1.7 評価指標

**RMSE**（各時刻の二乗平均平方根誤差）と、スピンアップの $k_0$ ステップを除いた時間平均：

$$
\mathrm{RMSE}_k = \sqrt{\frac{1}{n_x}\sum_{i=1}^{n_x}\left(x^a_{i,k} - x^t_{i,k}\right)^2},\qquad
\overline{\mathrm{RMSE}} = \frac{1}{K - k_0}\sum_{k=k_0+1}^{K}\mathrm{RMSE}_k
$$

**スプレッド**（アンサンブルのばらつき）：アンサンブル $\{\mathbf{x}^{(j)}\}_{j=1}^m$ の各成分の不偏分散の平均の平方根

$$
\mathrm{spread}_k = \sqrt{\frac{1}{n_x}\sum_{i=1}^{n_x}\frac{1}{m-1}\sum_{j=1}^{m}\left(x^{(j)}_{i,k} - \bar{x}_{i,k}\right)^2}
$$

です。EKF では $\sqrt{\mathrm{tr}(\mathbf{P})/n_x}$、粒子フィルタでは重み付き分散を使います。
フィルタの誤差共分散が正しく見積もられていれば、時間平均でスプレッドと RMSE はほぼ等しくなります。
スプレッドが RMSE よりずっと小さいときは、フィルタが自分の推定を過信している（フィルタ発散の前触れ）と読めます。

コードとの対応：`rmse`、`mean_rmse`、`ensemble_spread`（[src/metrics.jl](../src/metrics.jl)）。

## 1.8 気候学的な背景誤差共分散

変分法（3D-Var、4D-Var）は時間的に一定の背景誤差共分散 $\mathbf{B}$ を使います。
ここではアトラクタ上の長期積分から求めた標本共分散（気候学的共分散）$\mathbf{C}_{\text{clim}}$ に係数 $\alpha$ を掛けて

$$
\mathbf{B} = \alpha\,\mathbf{C}_{\text{clim}},\qquad
\mathbf{C}_{\text{clim}} = \frac{1}{N-1}\sum_{s=1}^{N}\left(\mathbf{x}_s - \bar{\mathbf{x}}\right)\left(\mathbf{x}_s - \bar{\mathbf{x}}\right)^\top
$$

とします。$\alpha$ は実験で調整するパラメータです。実際の予報センターでは、予報の差の統計から $\mathbf{B}$ を推定する NMC 法
（[Parrish & Derber 1992](https://doi.org/10.1175/1520-0493%281992%29120%3C1747%3ATNMCSS%3E2.0.CO%3B2)）などが使われます。

コードとの対応：`climatology_cov(model)`（[src/methods/common.jl](../src/methods/common.jl)）。

---

参考文献の一覧は [references.md](references.md) にあります。
