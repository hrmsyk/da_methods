# 4. 粒子フィルタ

粒子フィルタは、状態の確率分布を重み付きの粒子（サンプル）の集まりで表し、ベイズの定理を近似なしに（粒子数が無限なら厳密に）適用する方法です。
カルマンフィルタ系と違ってガウス分布も線形性も仮定しないので、非ガウスで多峰的な分布も表せます。

## 4.1 逐次ベイズ推定

観測 $\mathbf{y}_{1:k} = \{\mathbf{y}_1,\dots,\mathbf{y}_k\}$ が得られたときの状態の分布（フィルタ分布）は、次の 2 段階で更新されます。

**予報（チャップマン・コルモゴロフ方程式）**

$$
p(\mathbf{x}_k\mid\mathbf{y}_{1:k-1}) = \int p(\mathbf{x}_k\mid\mathbf{x}_{k-1})\,p(\mathbf{x}_{k-1}\mid\mathbf{y}_{1:k-1})\,d\mathbf{x}_{k-1}
$$

**解析（ベイズの定理）**

$$
p(\mathbf{x}_k\mid\mathbf{y}_{1:k}) = \frac{p(\mathbf{y}_k\mid\mathbf{x}_k)\,p(\mathbf{x}_k\mid\mathbf{y}_{1:k-1})}{\int p(\mathbf{y}_k\mid\mathbf{x})\,p(\mathbf{x}\mid\mathbf{y}_{1:k-1})\,d\mathbf{x}}
$$

線形・ガウスの場合はこの更新がカルマンフィルタ（[3.1 節](03_kalman.md#31-カルマンフィルタ線形の場合)）になります。
一般の場合は積分を解析的に計算できないので、モンテカルロ法で近似します。

## 4.2 SIR 粒子フィルタ

[Gordon et al. (1993)](https://doi.org/10.1049/ip-f-2.1993.0015) のブートストラップフィルタ、
[Kitagawa (1996)](https://doi.org/10.1080/10618600.1996.10474692) のモンテカルロフィルタに基づく SIR（sampling importance resampling）フィルタを使います。
フィルタ分布を $N$ 個の粒子 $\mathbf{x}^{(i)}$ と重み $w^{(i)}$（$\sum_i w^{(i)} = 1$）で

$$
p(\mathbf{x}_k\mid\mathbf{y}_{1:k}) \approx \sum_{i=1}^{N} w_k^{(i)}\,\delta\!\left(\mathbf{x}_k - \mathbf{x}_k^{(i)}\right)
$$

と表します。

**予報**：各粒子を非線形モデルで積分します（重みは変わりません）。

$$
\mathbf{x}_k^{(i)} = \mathcal{M}_{k-1\to k}\!\left(\mathbf{x}_{k-1}^{(i)}\right)
$$

**解析（重みの更新）**：観測誤差がガウス分布なら尤度は

$$
p(\mathbf{y}_k\mid\mathbf{x}_k^{(i)}) \propto \exp\!\left[-\tfrac12\left(\mathbf{y}_k - \mathbf{H}\mathbf{x}_k^{(i)}\right)^\top\mathbf{R}^{-1}\left(\mathbf{y}_k - \mathbf{H}\mathbf{x}_k^{(i)}\right)\right]
$$

で、重みを尤度に比例して更新し、正規化します。

$$
w_k^{(i)} = \frac{w_{k-1}^{(i)}\,p(\mathbf{y}_k\mid\mathbf{x}_k^{(i)})}{\sum_{j} w_{k-1}^{(j)}\,p(\mathbf{y}_k\mid\mathbf{x}_k^{(j)})}
$$

尤度は桁あふれ・桁落ちしやすいので、実装では対数重み $\ell^{(i)} = \log w^{(i)}$ で計算し、最大値を引いてから正規化します
（$\ell^{(i)} \leftarrow \ell^{(i)} - \max_j \ell^{(j)}$、$\ell^{(i)} \leftarrow \ell^{(i)} - \log\sum_j e^{\ell^{(j)}}$）。

推定値は重み付き平均 $\hat{\mathbf{x}}_k = \sum_i w_k^{(i)}\mathbf{x}_k^{(i)}$ です。

## 4.3 有効粒子数とリサンプリング

重みの更新を繰り返すと、少数の粒子に重みが集中し、他の粒子の重みはほぼ 0 になります（重みの退化）。
退化の程度は有効粒子数（ESS）

$$
N_{\text{eff}} = \frac{1}{\sum_{i=1}^{N}\left(w^{(i)}\right)^2}
$$

で測ります。重みが均等なら $N_{\text{eff}} = N$、1 粒子に集中すれば $N_{\text{eff}} = 1$ です。
$N_{\text{eff}} < \theta N$（既定 $\theta = 0.5$）になったら、重みに比例した確率で粒子を選び直し（リサンプリング）、重みを $1/N$ に戻します。

**系統リサンプリング**（systematic resampling、[Carpenter et al. 1999](https://doi.org/10.1049/ip-rsn%3A19990255)、Kitagawa 1996）では、
一様乱数 $u_0 \sim \mathcal{U}[0, 1/N)$ を 1 つだけ引き、

$$
u_i = u_0 + \frac{i-1}{N},\qquad i = 1,\dots,N
$$

に対して、累積重み $c_j = \sum_{l\le j} w^{(l)}$ が $c_{j-1} < u_i \le c_j$ となる粒子 $j$ を選びます。
粒子を独立に $N$ 回引く多項リサンプリングより、選び直しによるばらつきが小さく済みます。

## 4.4 ジッター（粒子の若返り）

完全モデル（モデルにノイズがない）では、リサンプリングで複製された同じ粒子は予報しても同じ軌道をたどり、粒子の多様性が失われます。
そこでリサンプリング後に小さなガウス摂動を加えます。

$$
\mathbf{x}^{(i)} \leftarrow \mathbf{x}^{(i)} + \sigma_{\text{jit}}\,\boldsymbol{\xi}^{(i)},\qquad \boldsymbol{\xi}^{(i)} \sim \mathcal{N}(\mathbf{0},\mathbf{I})
$$

既定は $\sigma_{\text{jit}} = 0.1$ です。これは事後分布を少し広げる近似で、EnKF の乗算的インフレーションと同じく、
フィルタが自分の推定を過信するのを防ぐ役割を果たします。

コードとの対応：`ParticleFilter(; n=100, resample_threshold=0.5, jitter=0.1)`、
`systematic_resample(w, rng)`、`effective_sample_size(w)`（[src/methods/pf.jl](../src/methods/pf.jl)）。

## 4.5 次元の呪い

粒子フィルタの弱点は、状態や観測の次元が大きくなると必要な粒子数が指数関数的に増えることです。
[Snyder et al. (2008)](https://doi.org/10.1175/2008MWR2529.1) は、対数尤度の分散を $\tau^2$ とすると、
重みの退化を避けるには粒子数をおおむね $\log N \propto \tau^2$ の割合で増やす必要があることを示しました
（$\tau^2$ は観測の次元にほぼ比例します）。
3 変数の Lorenz-63 では 100 粒子程度で ETKF と同程度の精度が出ますが、40 変数の Lorenz-96 を全成分観測すると、同じ程度の粒子数では重みがほぼ 1 粒子に集中してしまうと予想されます。
高次元系向けの改良（提案分布の工夫など）は [van Leeuwen (2009)](https://doi.org/10.1175/2009MWR2835.1) のレビューにまとめられています。

ノートブック [03_particle_filter](../notebooks/03_particle_filter.ipynb) では、リサンプリングの直前に ESS が 200 から数個まで落ちる様子と、
粒子数・ジッターによる精度の変化を示しています。

---

参考文献の一覧は [references.md](references.md) にあります。
