# 2. 変分法：3D-Var と 4D-Var

変分法は、背景（第一推定値）と観測の両方に最もよく合う状態を、コスト関数の最小化として求める方法です。
ガウス誤差の仮定のもとでは、コスト関数の最小点は事後確率を最大にする状態（MAP 推定値）になります
（[Lorenc 1986](https://doi.org/10.1002/qj.49711247414)）。

## 2.1 ベイズの定理からコスト関数へ

背景 $\mathbf{x}^b$ の誤差と観測 $\mathbf{y}$ の誤差がそれぞれ $\mathcal{N}(\mathbf{0},\mathbf{B})$、$\mathcal{N}(\mathbf{0},\mathbf{R})$ に従い、互いに独立とします。
ベイズの定理

$$
p(\mathbf{x}\mid\mathbf{y}) \propto p(\mathbf{y}\mid\mathbf{x})\,p(\mathbf{x})
\propto \exp\!\left[-\tfrac12(\mathbf{y}-\mathcal{H}(\mathbf{x}))^\top\mathbf{R}^{-1}(\mathbf{y}-\mathcal{H}(\mathbf{x}))\right]
\exp\!\left[-\tfrac12(\mathbf{x}-\mathbf{x}^b)^\top\mathbf{B}^{-1}(\mathbf{x}-\mathbf{x}^b)\right]
$$

の対数をとって符号を反転すると、$-\log p(\mathbf{x}\mid\mathbf{y}) = J(\mathbf{x}) + \text{const}$ となるコスト関数 $J$ が得られます。

## 2.2 3D-Var

### コスト関数

$$
J(\mathbf{x}) = \underbrace{\tfrac12(\mathbf{x}-\mathbf{x}^b)^\top\mathbf{B}^{-1}(\mathbf{x}-\mathbf{x}^b)}_{J_b}
+ \underbrace{\tfrac12(\mathbf{y}-\mathbf{H}\mathbf{x})^\top\mathbf{R}^{-1}(\mathbf{y}-\mathbf{H}\mathbf{x})}_{J_o}
$$

各観測時刻に、その時刻の予報 $\mathbf{x}^f$ を $\mathbf{x}^b$ として最小化し、解析値 $\mathbf{x}^a$ から次の観測時刻まで予報します。
$\mathbf{B}$ は時間的に一定（ここでは [1.8 節](01_models.md#18-気候学的な背景誤差共分散)の $\alpha\,\mathbf{C}_{\text{clim}}$）です。

### 勾配と閉じた解

$$
\nabla J(\mathbf{x}) = \mathbf{B}^{-1}(\mathbf{x}-\mathbf{x}^b) - \mathbf{H}^\top\mathbf{R}^{-1}(\mathbf{y}-\mathbf{H}\mathbf{x})
$$

観測演算子が線形なら $J$ は 2 次式なので、$\nabla J = \mathbf{0}$ を解いて

$$
\mathbf{x}^a = \mathbf{x}^b + \left(\mathbf{B}^{-1} + \mathbf{H}^\top\mathbf{R}^{-1}\mathbf{H}\right)^{-1}\mathbf{H}^\top\mathbf{R}^{-1}(\mathbf{y}-\mathbf{H}\mathbf{x}^b)
= \mathbf{x}^b + \mathbf{K}(\mathbf{y}-\mathbf{H}\mathbf{x}^b),
$$

$$
\mathbf{K} = \mathbf{B}\mathbf{H}^\top\left(\mathbf{H}\mathbf{B}\mathbf{H}^\top + \mathbf{R}\right)^{-1}
$$

が得られます（2 つの形が等しいことは Sherman–Morrison–Woodbury の公式から従います）。
これは最適内挿法（OI）の解析式と同じで、$\mathbf{B}$ を予報誤差共分散 $\mathbf{P}^f$ に置き換えればカルマンフィルタの解析式（[3 章](03_kalman.md)）とも同じ形です。
解析誤差共分散は $\mathbf{A} = (\mathbf{B}^{-1} + \mathbf{H}^\top\mathbf{R}^{-1}\mathbf{H})^{-1} = (\mathbf{I}-\mathbf{K}\mathbf{H})\mathbf{B}$ です。
3D-Var とカルマンフィルタの違いは、$\mathbf{B}$ を時間的に一定とし、予報で更新しない点にあります。

### 数値最小化

実際の数値予報では状態次元が $10^8$ を超え $\mathbf{K}$ を直接作れないので、$J$ を勾配法で最小化します。
教材として `solver=:optim` で同じ $J$ を準ニュートン法 L-BFGS
（[Liu & Nocedal 1989](https://doi.org/10.1007/BF01589116)、実装は [Optim.jl](https://doi.org/10.21105/joss.00615)、Mogensen & Riseth 2018）で最小化でき、
閉じた解と一致することを確かめられます。

コードとの対応：`ThreeDVar(B; solver=:analytic | :optim)`、`var3d_cost`（[src/methods/var3d.jl](../src/methods/var3d.jl)）。

## 2.3 強拘束 4D-Var

### コスト関数

4D-Var は時間幅 $W$ の同化窓 $[t_0, t_0+W]$ に含まれるすべての観測 $\{\mathbf{y}_j\}$ を同時に使い、
窓の初期値 $\mathbf{x}_0$ を推定します。モデルは誤差なく正しいと仮定し（強拘束）、窓内の状態はすべて $\mathbf{x}_0$ からの予報
$\mathbf{x}_k = \mathcal{M}_{0\to k}(\mathbf{x}_0)$ で決まるとします。

$$
J(\mathbf{x}_0) = \tfrac12(\mathbf{x}_0-\mathbf{x}^b_0)^\top\mathbf{B}^{-1}(\mathbf{x}_0-\mathbf{x}^b_0)
+ \tfrac12\sum_{j}\left(\mathbf{y}_j-\mathbf{H}\mathcal{M}_{0\to k_j}(\mathbf{x}_0)\right)^\top\mathbf{R}^{-1}\left(\mathbf{y}_j-\mathbf{H}\mathcal{M}_{0\to k_j}(\mathbf{x}_0)\right)
$$

$k_j$ は観測 $j$ のモデルステップ番号です。窓の終わりの解析軌道の値を、次の窓の第一推定値 $\mathbf{x}^b_0$ にします。
4D-Var の定式化と随伴法による勾配計算は [Le Dimet & Talagrand (1986)](https://doi.org/10.1111/j.1600-0870.1986.tb00459.x)、
[Talagrand & Courtier (1987)](https://doi.org/10.1002/qj.49711347812) によります。

### 随伴法による勾配

$\mathcal{M}$ が非線形なので $J$ は $\mathbf{x}_0$ の 2 次式ではなく、反復的に最小化する必要があります。そのために勾配 $\nabla J$ が要ります。
観測の残差を $\mathbf{d}_k = \mathbf{y}_k - \mathbf{H}\mathbf{x}_k$（観測のないステップでは $\mathbf{0}$）、
窓内のステップ数を $N$、$\mathbf{M}_k$ を $\mathbf{x}_k$ まわりの 1 ステップの接線形行列とします。連鎖律より

$$
\nabla J(\mathbf{x}_0) = \mathbf{B}^{-1}(\mathbf{x}_0-\mathbf{x}^b_0) - \sum_{k=1}^{N}\mathbf{M}_0^\top\mathbf{M}_1^\top\cdots\mathbf{M}_{k-1}^\top\,\mathbf{H}^\top\mathbf{R}^{-1}\mathbf{d}_k
$$

です。この和を末尾からまとめると、随伴変数 $\boldsymbol{\lambda}$ の後ろ向き漸化式

$$
\boldsymbol{\lambda}_N = \mathbf{0},\qquad
\boldsymbol{\lambda}_{k-1} = \mathbf{M}_{k-1}^\top\left(\boldsymbol{\lambda}_k - \mathbf{H}^\top\mathbf{R}^{-1}\mathbf{d}_k\right)\quad(k = N, N-1, \dots, 1)
$$

$$
\nabla J(\mathbf{x}_0) = \mathbf{B}^{-1}(\mathbf{x}_0-\mathbf{x}^b_0) + \boldsymbol{\lambda}_0
$$

が得られます。前向きに非線形モデルを 1 回、後ろ向きに随伴モデルを 1 回積分するだけで、状態次元によらない計算量で勾配が求まります。
これが随伴法の要点です。

同じ結果は、モデル方程式を拘束条件とするラグランジュ関数
$\mathcal{L} = J + \sum_k \boldsymbol{\lambda}_{k}^\top\left(\mathbf{x}_{k+1} - \mathcal{M}(\mathbf{x}_k)\right)$
の停留条件からも導けます（[Talagrand & Courtier 1987](https://doi.org/10.1002/qj.49711347812)）。
離散化したモデルそのものを微分した随伴（離散随伴）を使うと、勾配は $J$ の数値的な勾配と丸め誤差の範囲で一致します。

### 勾配の 3 つの計算方法

このパッケージでは同じ $\nabla J$ を 3 通りで計算でき、結果を比べられます。

| `gradient=` | 方法 | 特徴 |
|---|---|---|
| `:adjoint` | 手書きの離散随伴（[1.5 節](01_models.md#15-接線形モデルと随伴モデル)の `adj_step` を上の漸化式で後ろ向きに適用） | 最速。導出を学ぶ教材 |
| `:forwarddiff` | ソルバーを通した積分を前進モード自動微分（[ForwardDiff.jl](https://arxiv.org/abs/1607.07892)）で微分 | 実装が不要。計算量は状態次元に比例 |
| `:zygote` | SciMLSensitivity.jl + Zygote.jl による逆モード自動微分（連続随伴、[Rackauckas et al. 2020](https://arxiv.org/abs/2001.04385)） | 大規模向け。インストールに時間がかかるので拡張モジュール（現在は Lorenz-63 のみ対応） |

離散随伴と ForwardDiff は相対差 $10^{-15}$ 程度で一致します。連続随伴（`:zygote`）は随伴方程式を別に離散化するので、離散化誤差の分（相対 $10^{-4}$ 程度）だけ異なります。

### 最小化と安全策

$J$ を L-BFGS で最小化します。直線探索の試行点で軌道が発散したときは $J = \infty$ として退け、
最小化が破綻した（$J(\mathbf{x}^a)$ が有限でない、または $J(\mathbf{x}^b_0)$ より大きい）ときは第一推定値をそのまま使います。

### 同化窓の長さと多峰性

窓を長くするほど多くの観測を使えて解析は良くなりますが、カオス系では $J$ が多峰的になり、
局所最小に捕まりやすくなります（[Miller et al. 1994](https://doi.org/10.1175/1520-0469%281994%29051%3C1037%3AADAISN%3E2.0.CO%3B2)、
[Pires et al. 1996](https://doi.org/10.1034/j.1600-0870.1996.00006.x)）。
Pires et al. はこの問題への対策として、窓を少しずつ延ばしながら前の解を初期値にする方法（quasi-static variational assimilation）を提案しています。
ノートブック [01_variational](../notebooks/01_variational.ipynb) では、観測数 4／32／64／96 の窓で $J_o$ を 1 方向に切った断面を描き、
局所最小の数が 1／3／5／41 と増える様子を示しています。

### 実用上の補足

数値予報センターの 4D-Var は、非線形の $J$ を直接最小化する代わりに、接線形近似した 2 次のコスト関数を内側で最小化し、
外側で非線形軌道を更新する「インクリメンタル法」（[Courtier et al. 1994](https://doi.org/10.1002/qj.49712051912)）を使います。
このパッケージは小さなモデルを対象にしているので、非線形の $J$ をそのまま最小化しています。

コードとの対応：`FourDVar(B; window=4, gradient=:adjoint, maxiter=50, g_tol=1e-6)`、
`var4d_cost`、`var4d_gradient_adjoint`、`var4d_gradient`、`minimize_4dvar`（[src/methods/var4d.jl](../src/methods/var4d.jl)）、
`var4d_gradient_zygote`（[ext/DAMethodsSciMLSensitivityExt.jl](../ext/DAMethodsSciMLSensitivityExt.jl)）。

---

参考文献の一覧は [references.md](references.md) にあります。
