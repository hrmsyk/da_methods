# 5. 新しい手法：IEnKF・EnKF-N・ハイブリッド EnVar・局所粒子フィルタ

1〜4 章の 7 手法（3D-Var、4D-Var、EKF、EnKF-PO、ETKF、LETKF、PF）は、1960〜2000 年代に確立した標準的な手法です。
この章では、それらの弱点を補うために 2000 年代以降に提案された手法から、各系統を 1 つずつ選んで説明します。

| 手法 | 系統 | 補う弱点 | 主な文献 |
|---|---|---|---|
| IEnKF | EnKF × 変分法 | EnKF が観測時刻での線形近似しか使わないこと（強い非線形性に弱い） | Sakov et al. 2012; Bocquet & Sakov 2012 |
| EnKF-N | EnKF | インフレーション係数を手で調整しなければならないこと | Bocquet 2011; Bocquet et al. 2015 |
| ハイブリッド EnVar | 変分法 × EnKF | 3D-Var の $\mathbf{B}$ が流れに依存しないこと、少数アンサンブルの共分散が不安定なこと | Hamill & Snyder 2000; Lorenc 2003; Buehner 2005 |
| 局所粒子フィルタ（LPF） | 粒子フィルタ | 高次元で重みが縮退すること（次元の呪い） | Penny & Miyoshi 2016; Poterjoy 2016; Farchi & Bocquet 2018 |

記号は 3 章に合わせ、アンサンブル数を $m$、割らない予報摂動を $\mathbf{X} = [\mathbf{x}^{(1)}-\bar{\mathbf{x}},\dots,\mathbf{x}^{(m)}-\bar{\mathbf{x}}]$、
観測空間の摂動を $\mathbf{Y} = \mathbf{H}\mathbf{X}$、イノベーションを $\mathbf{d} = \mathbf{y} - \mathbf{H}\bar{\mathbf{x}}$ とします。
ETKF（[3.5 節](03_kalman.md#35-アンサンブル変換カルマンフィルタetkf)）は、重み $\mathbf{w}$（$\mathbf{x} = \bar{\mathbf{x}} + \mathbf{X}\mathbf{w}$）についての 2 次のコスト関数

$$
J^{\text{ETKF}}(\mathbf{w}) = \frac{m-1}{2}\|\mathbf{w}\|^2 + \frac12(\mathbf{d} - \mathbf{Y}\mathbf{w})^\top\mathbf{R}^{-1}(\mathbf{d} - \mathbf{Y}\mathbf{w})
$$

を最小化していると見ることができます。以下の IEnKF と EnKF-N は、このコスト関数をそれぞれ別の方向に拡張したものです。

## 5.1 反復型アンサンブルカルマンフィルタ（IEnKF）

### 考え方

EnKF の解析は、観測時刻の予報アンサンブルだけを使う 1 回の線形更新です。観測間隔が長くモデルの非線形性が強いと、
この線形近似が悪くなります。[Sakov et al. (2012)](https://doi.org/10.1175/MWR-D-11-00176.1) の IEnKF は、
**前回の解析時刻** $t_0$ のアンサンブルを出発点にして、次の観測時刻 $t_1$ の観測に合うように $t_0$ の状態を反復的に修正します。
同化窓が観測 1 回分の 4D-Var を、アンサンブル空間でガウス・ニュートン法により解くことに相当します。

### 定式化

$t_0$ の解析アンサンブルの平均を $\bar{\mathbf{x}}_0$、摂動を $\mathbf{X}_0$、$t_0$ から $t_1$ までの非線形モデルを $M$ とします。
$\mathbf{x}_0 = \bar{\mathbf{x}}_0 + \mathbf{X}_0\mathbf{w}$ とおき、

$$
J(\mathbf{w}) = \frac{m-1}{2}\|\mathbf{w}\|^2 + \frac12\left(\mathbf{y} - \mathbf{H}M(\bar{\mathbf{x}}_0 + \mathbf{X}_0\mathbf{w})\right)^\top\mathbf{R}^{-1}\left(\mathbf{y} - \mathbf{H}M(\bar{\mathbf{x}}_0 + \mathbf{X}_0\mathbf{w})\right)
$$

を最小化します。モデルの微分（接線形・随伴）を使わずに、アンサンブルの広がりから感度を推定するのが特徴です。
ここでは変換版（transform variant）を、Bocquet & Sakov (2012) のアンサンブル空間の表記で書きます。
$\mathbf{w} = \mathbf{0}$、$\mathbf{T} = \mathbf{I}$ から始めて、収束するまで次を繰り返します。

1. $t_0$ のアンサンブル $\mathbf{E}_0 = \bar{\mathbf{x}}_0\mathbf{1}^\top + \mathbf{X}_0(\mathbf{w}\mathbf{1}^\top + \mathbf{T})$ を $t_1$ まで積分し、$\mathbf{E}_1 = M(\mathbf{E}_0)$ とする。
2. 観測空間の平均 $\bar{\mathbf{y}}_1$ と、変換 $\mathbf{T}$ を戻した感度 $\mathbf{Y} = (\mathbf{H}\mathbf{E}_1 - \bar{\mathbf{y}}_1\mathbf{1}^\top)\,\mathbf{T}^{-1}$ を求める。
3. 勾配とヘッセ行列（ガウス・ニュートン近似）
   $$
   \nabla J = (m-1)\,\mathbf{w} - \mathbf{Y}^\top\mathbf{R}^{-1}(\mathbf{y} - \bar{\mathbf{y}}_1),\qquad
   \mathcal{H} = (m-1)\,\mathbf{I} + \mathbf{Y}^\top\mathbf{R}^{-1}\mathbf{Y}
   $$
   から $\mathbf{w} \leftarrow \mathbf{w} - \mathcal{H}^{-1}\nabla J$、$\mathbf{T} \leftarrow \left[(m-1)\,\mathcal{H}^{-1}\right]^{1/2}$ と更新する。
4. $\|\Delta\mathbf{w}\|$ が閾値（既定 $10^{-4}$）より小さくなったら終了する。

最後に、得られた $\mathbf{w}$、$\mathbf{T}$ で作った $\mathbf{E}_0$ を $t_1$ まで積分したものを $t_1$ の解析アンサンブルとします。
モデルが線形なら 1 回目の反復で終わり、ETKF と同じ解析になります。
非線形モデルでは、反復ごとにアンサンブルを観測間隔の分だけ積分し直すので、計算量は ETKF の（反復回数 + 1）倍です。
乗算的インフレーションは、$t_0$ の摂動 $\mathbf{X}_0$ を $\sqrt{\rho}$ 倍して入れます。

関連する手法に、同化窓を複数の観測に延ばした反復型アンサンブルカルマンスムーザー（IEnKS, [Bocquet & Sakov 2014](https://doi.org/10.1002/qj.2236)）や、
EnKF-N と組み合わせた IEnKF-N（[Bocquet & Sakov 2012](https://doi.org/10.5194/npg-19-383-2012)）があります。

コードとの対応：`IEnKF(; m=10, inflation=1.0, maxiter=10, tol=1e-4)`（[src/methods/ienkf.jl](../src/methods/ienkf.jl)）。

### 解き直しを 1 回だけ行う LETKF

IEnKF は精度がよい一方で、局所化をしないので Lorenz-96 では多くのメンバーが必要になり、反復の回数だけモデルの計算も増えます。
`ResolveLETKF`（比較実験での名前は LETKF+1）は、IEnKF の反復を 1 回で止め、LETKF の局所化を組み合わせたものです。

1. $t_0$ の解析アンサンブル $\mathbf{E}_0 = \bar{\mathbf{x}}_0\mathbf{1}^\top + \mathbf{X}_0$ を積分し、$\mathbf{E}_1 = M(\mathbf{E}_0)$ とする（普通の予報）。
2. 格子点 $i$ ごとに、LETKF（[3 章](03_kalman.md)）と同じ重みを求める。
   $\tilde{\mathbf{R}}_i^{-1}$ は、格子点 $i$ からの距離に応じて Gaspari–Cohn 関数で重み付けした $\mathbf{R}^{-1}$ です。
   $$
   \tilde{\mathbf{P}}_i = \left[(m-1)\mathbf{I} + \mathbf{Y}^\top\tilde{\mathbf{R}}_i^{-1}\mathbf{Y}\right]^{-1},\qquad
   \mathbf{T}_i = \tilde{\mathbf{P}}_i\mathbf{Y}^\top\tilde{\mathbf{R}}_i^{-1}(\mathbf{y}-\bar{\mathbf{y}}_1)\,\mathbf{1}^\top + \left[(m-1)\tilde{\mathbf{P}}_i\right]^{1/2}
   $$
3. この重みを $t_1$ ではなく **$t_0$ のアンサンブルに**掛けて、出発点を直す：$[\mathbf{E}_0']_i = [\bar{\mathbf{x}}_0]_i\mathbf{1}^\top + [\mathbf{X}_0]_i\mathbf{T}_i$（$[\cdot]_i$ は $i$ 行目）。
4. $\mathbf{E}_0'$ を $t_1$ まで積分し直し、$M(\mathbf{E}_0')$ を $t_1$ の解析アンサンブルとする。摂動を $\sqrt{\rho}$ 倍して次のサイクルに進む。

LETKF は $t_1$ の状態を線形の式で直接動かしますが、この手法は出発点を直して非線形モデルに運ばせます。
線形モデルで局所化しなければ、どちらも同じ解析になります。観測はサイクルごとに 1 回しか使いません。
モデルの計算量は同じメンバー数の LETKF の 2 倍です。局所化しない場合は、インフレーションを除いて `IEnKF(maxiter=1)` と一致します。

同じ考え方の手法に、次のものがあります。

- SIEnKS（[Grudzien & Bocquet 2022](https://doi.org/10.5194/gmd-15-7641-2022)）：過去の状態を直してから予報し直す操作を、1 サイクルに 1 回のアンサンブル予報で行うスムーザーです。複数の観測をまたぐ窓も扱います。局所化は扱っていません。
- LETKF の準アウターループと running in place（[Yang et al. 2012](https://doi.org/10.1175/MWR-D-11-00313.1)）：LETKF の重みで窓の始まりの状態を直して予報し直す方法を、Lorenz-63 で調べています。

**注意**：手順 3 では、$t_1$ の格子点 $i$ で求めた重みを、$t_0$ の同じ格子点に使います。実際には情報は流れに乗って移動するので、
観測間隔が長いほど局所化の範囲がずれます。[Bocquet (2016)](https://doi.org/10.1002/qj.2711) は、局所化の範囲を流れに合わせて動かす方法を提案しています（この実装には入れていません）。

コードとの対応：`ResolveLETKF(; m=10, inflation=1.0, loc_radius=Inf)`（[src/methods/letkf_resolve.jl](../src/methods/letkf_resolve.jl)）。

## 5.2 有限サイズ EnKF（EnKF-N）

### 考え方

EnKF は、$m$ 個のメンバーから求めた平均と共分散を、真の予報分布の平均と共分散であるかのように扱います。
しかし $m$ が有限なので、これらの推定値にも誤差があります。この誤差を無視することが、EnKF でインフレーションが必要になる理由の 1 つです。
[Bocquet (2011)](https://doi.org/10.5194/npg-18-735-2011) の EnKF-N は、真の平均と共分散を未知の量として扱い、
それらについての事前分布（ジェフリーズの事前分布）で積分することで、この誤差をコスト関数に取り込みます。

### 定式化

積分の結果、重み $\mathbf{w}$ の事前分布は正規分布ではなく、裾の重い

$$
p(\mathbf{w}) \propto \left(\varepsilon_m + \|\mathbf{w}\|^2\right)^{-m/2},\qquad \varepsilon_m = 1 + \frac1m
$$

になり、コスト関数は

$$
J(\mathbf{w}) = \frac12(\mathbf{d} - \mathbf{Y}\mathbf{w})^\top\mathbf{R}^{-1}(\mathbf{d} - \mathbf{Y}\mathbf{w}) + \frac{m}{2}\log\!\left(\varepsilon_m + \|\mathbf{w}\|^2\right)
$$

となります。ETKF の事前項 $\frac{m-1}{2}\|\mathbf{w}\|^2$ を対数の項に置き換えたものです。
$\mathbf{w}$ が小さいとき、事前項のヘッセ行列は $m/\varepsilon_m = m^2/(m+1) \approx m-1$ で ETKF とほぼ同じですが、
イノベーションが大きい（予報が観測から外れている）と、事前項が相対的に弱くなり、予報の不確かさを大きく見積もった解析になります。
つまり、どれだけ膨らませるかを観測から自動的に決めるインフレーションとして働きます。

勾配とヘッセ行列は

$$
\nabla J = -\mathbf{Y}^\top\mathbf{R}^{-1}(\mathbf{d} - \mathbf{Y}\mathbf{w}) + \frac{m\,\mathbf{w}}{\varepsilon_m + \|\mathbf{w}\|^2}
$$

$$
\mathcal{H} = \mathbf{Y}^\top\mathbf{R}^{-1}\mathbf{Y} + m\,\frac{(\varepsilon_m + \|\mathbf{w}\|^2)\,\mathbf{I} - 2\,\mathbf{w}\mathbf{w}^\top}{(\varepsilon_m + \|\mathbf{w}\|^2)^2}
$$

です。$J$ を L-BFGS で最小化して $\mathbf{w}^a$ を求め、最小点でのヘッセ行列から解析アンサンブルを

$$
\mathbf{x}^{a(i)} = \bar{\mathbf{x}} + \mathbf{X}\left(\mathbf{w}^a + \mathbf{w}^{(i)}\right),\qquad
\mathbf{W} = \left[(m-1)\,\mathcal{H}^{-1}\right]^{1/2}
$$

と作ります（$\mathbf{w}^{(i)}$ は $\mathbf{W}$ の第 $i$ 列）。
最小点で $\mathcal{H}$ が正定値でない（まれな）ときは、$\mathbf{w}\mathbf{w}^\top$ の項を落とした近似を使います。

EnKF-N は完全モデルの仮定のもとで導かれているので、モデル誤差がある場合には別の扱いが要ります（[Bocquet et al. 2015](https://doi.org/10.5194/npg-22-645-2015)）。
メンバー数が状態の次元より小さい Lorenz-96 では、LETKF と同じ R 局所化を組み合わせた局所 EnKF-N（`loc_radius` を有限にする）を使います。
インフレーションを自動で決める別の方法に、ガウス尺度混合による適応的インフレーション（[Raanes et al. 2019](https://doi.org/10.1002/qj.3386)）があります。

コードとの対応：`EnKF_N(; m=10, loc_radius=Inf)`、`enkfn_weights(Yb, d, Rinv, m)`（[src/methods/enkfn.jl](../src/methods/enkfn.jl)）。

## 5.3 ハイブリッド・アンサンブル変分法（ハイブリッド EnVar）

### 考え方

3D-Var の $\mathbf{B}$ は時間的に一定で、その時の流れに応じた誤差の構造を表せません。
一方、少数のアンサンブルの標本共分散は流れに依存しますが、サンプリング誤差が大きく、階数も $m-1$ 以下です。
[Hamill & Snyder (2000)](https://doi.org/10.1175/1520-0493%282000%29128%3C2905%3AAHEKFV%3E2.0.CO%3B2) は、両者の重み付き和を背景誤差共分散に使うことを提案しました。
[Lorenc (2003)](https://doi.org/10.1256/qj.02.132) と [Buehner (2005)](https://doi.org/10.1256/qj.04.15) は、これを変分法の制御変数として実装する方法を示し、
現在では多くの数値予報センターの現業システムで使われています。

### 定式化

$$
\mathbf{B}_{\text{hyb}} = (1-\beta)\,\mathbf{B} + \beta\,(\boldsymbol{\rho}\circ\mathbf{P}^e),\qquad
\mathbf{P}^e = \frac{1}{m-1}\mathbf{X}\mathbf{X}^\top
$$

$\beta \in [0,1]$ はアンサンブル共分散の重み、$\boldsymbol{\rho}\circ$ は Gaspari–Cohn 関数による局所化（成分ごとの積、シューア積）です。
解析平均は、この $\mathbf{B}_{\text{hyb}}$ を使った 3D-Var のコスト関数

$$
J(\mathbf{x}) = \frac12(\mathbf{x} - \bar{\mathbf{x}}^f)^\top\mathbf{B}_{\text{hyb}}^{-1}(\mathbf{x} - \bar{\mathbf{x}}^f) + \frac12(\mathbf{y} - \mathbf{H}\mathbf{x})^\top\mathbf{R}^{-1}(\mathbf{y} - \mathbf{H}\mathbf{x})
$$

の最小点です。観測演算子が線形なので、[2.2 節](02_variational.md#22-3d-var) と同じく閉じた形

$$
\bar{\mathbf{x}}^a = \bar{\mathbf{x}}^f + \mathbf{B}_{\text{hyb}}\mathbf{H}^\top\left(\mathbf{H}\mathbf{B}_{\text{hyb}}\mathbf{H}^\top + \mathbf{R}\right)^{-1}(\mathbf{y} - \mathbf{H}\bar{\mathbf{x}}^f)
$$

で求めます。実際の現業システムでは状態の次元が大きいので、アンサンブル部分を「拡張制御変数」$\boldsymbol{\alpha}$ で表し（$\delta\mathbf{x} = \delta\mathbf{x}_B + \sum_k \boldsymbol{\alpha}_k\circ\mathbf{x}'_k$）、
同じ最小点を反復法で求めます（Lorenc 2003）。$\boldsymbol{\alpha}$ の共分散に局所化を入れると、上の $\boldsymbol{\rho}\circ\mathbf{P}^e$ と等価になります。

アンサンブルの摂動は ETKF（局所化するときは LETKF）の変換で更新し、ハイブリッドの解析平均に付け替えます。
これは [Wang et al. (2008)](https://doi.org/10.1175/2008MWR2444.1) の hybrid ETKF–3DVAR と同じ構成です。
$\beta = 0$ なら一定の $\mathbf{B}$ を使う 3D-Var、$\beta = 1$ かつ局所化なしなら ETKF と一致します（テストで確認しています）。
同化窓内の時間発展もアンサンブルで表す 4DEnVar（[Liu et al. 2008](https://doi.org/10.1175/2008MWR2312.1)）は、[7 章](07_extended_methods.md)で扱います。

コードとの対応：`HybridEnVar(B; β=0.5, m=10, inflation=1.0, loc_radius=Inf)`（[src/methods/hybrid.jl](../src/methods/hybrid.jl)）。

## 5.4 局所粒子フィルタ（LPF）

### 考え方

[4.5 節](04_particle_filter.md#45-次元の呪い)で見たように、粒子フィルタは観測の次元が大きいと重みが 1 粒子に集中します。
EnKF が局所化で高次元に対応したのと同じ発想で、重みを状態の成分（格子点）ごとに、近くの観測だけで計算するのが局所粒子フィルタです
（[Penny & Miyoshi 2016](https://doi.org/10.5194/npg-23-391-2016)、[Poterjoy 2016](https://doi.org/10.1175/MWR-D-15-0163.1)）。
局所的に見れば観測の次元は小さいので、重みの縮退が起こりにくくなります。

### 定式化

ここでは [Farchi & Bocquet (2018)](https://doi.org/10.5194/npg-25-765-2018) が整理した、状態の成分ごとに独立にリサンプリングする方式（LPF$^x$）を実装しています。
格子点 $i$ と観測 $l$ の距離 $d_{il}$、局所化半径 $L$ から LETKF と同じ重み $w_{il} = G(d_{il}/L)$ を作り、粒子 $j$ の局所的な対数尤度を

$$
\ell_{ij} = -\frac12\left(\mathbf{y} - \mathbf{H}\mathbf{x}^{(j)}\right)^\top\mathbf{R}^{-1}_{\text{loc},i}\left(\mathbf{y} - \mathbf{H}\mathbf{x}^{(j)}\right),\qquad
\left(\mathbf{R}^{-1}_{\text{loc},i}\right)_{ll'} = \sqrt{w_{il}}\,(\mathbf{R}^{-1})_{ll'}\,\sqrt{w_{il'}}
$$

とします。格子点ごとに正規化した重み $\omega_{ij} \propto e^{\ell_{ij}}$ で系統リサンプリング（[4.3 節](04_particle_filter.md#43-有効粒子数とリサンプリング)）を行い、
選ばれた粒子番号 $k_i(j)$ を使って、成分 $i$ の値だけを $x^{(j)}_i \leftarrow x^{(k_i(j))}_i$ と選び直します。

格子点ごとに別の粒子を選ぶと、隣り合う成分が別の粒子から来て、物理的に不自然な状態になることがあります。
それを和らげるため、すべての格子点で系統リサンプリングに同じ一様乱数 $u_0$ を使い、重みが似ている隣の格子点では同じ粒子が選ばれやすいようにしています。
毎回の解析で必ずリサンプリングし、そのあとジッター（[4.4 節](04_particle_filter.md#44-ジッター粒子の若返り)）を加えます。
局所化しない（$L = \infty$）ときは、すべての格子点の重みが同じになるので、毎回リサンプリングする通常の SIR 粒子フィルタと一致します（テストで確認しています）。

Poterjoy (2016) の LPF は、観測を 1 つずつ逐次に同化し、リサンプリングした粒子と元の粒子を局所化の重みで混ぜることで、この不連続を抑えます。
その現業規模への応用は [Poterjoy et al. (2019)](https://doi.org/10.1175/MWR-D-17-0344.1)、高次元の粒子フィルタ全般の解説は
[van Leeuwen et al. (2019)](https://doi.org/10.1002/qj.3551) にあります。

コードとの対応：`LocalParticleFilter(; n=100, loc_radius=Inf, jitter=0.1)`（[src/methods/lpf.jl](../src/methods/lpf.jl)）。

## 5.5 比較の結果

比較実験の設定と結果は [README の「比較実験」](../README.md#比較実験) にあります。

---

参考文献の一覧は [references.md](references.md) にあります。
