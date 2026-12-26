# 7. 条件を外した手法：スムーザー・非ガウス・モデル誤差・ノイズのある学習データ

1〜6 章の比較は、「その時刻までの観測だけを使う」「観測は線形」「予報モデルは正しい」「学習データに誤差がない」という条件が中心でした。
この章の手法は、これらの条件を 1 つずつ外したときのためのものです。

| 外す条件 | 手法 | 実装 | 節 |
|---|---|---|---|
| 過去の観測だけを使う | EnKS、IEnKS（スムーザー） | `EnKS`, `IEnKS` | 7.1 |
| 観測は線形、分布はガウス | RHF（ランクヒストグラムフィルタ）、比較用の EAKF | `RHF`, `EAKF`, `NonlinearObs` | 7.2 |
| 予報モデルは正しい | 弱拘束 4D-Var | `WeakFourDVar` | 7.3 |
| 随伴モデルがある | 4DEnVar | `FourDEnVar` | 7.4 |
| 学習データに誤差がない | 同化と学習の反復、RAFDA | `train_forecaster_iterative`, `train_forecaster_rafda` | 7.5 |
| 物理モデルかデータの一方だけを使う | ハイブリッド予測 | `train_forecaster(...; physics=...)` | 7.6 |

## 7.1 アンサンブルスムーザー

**フィルタ**は時刻 $t$ の状態を $t$ までの観測で推定し、**スムーザー**は $t$ より後の観測も使って推定し直します。再解析のように、後から過去を推定する場面で使います。

**EnKS**（[Evensen & van Leeuwen 2000](https://doi.org/10.1175/1520-0493%282000%29128%3C1852%3AAEKSFN%3E2.0.CO%3B2)）：ETKF の解析は、予報アンサンブルに $m\times m$ の行列を右から掛ける操作です。

$$
\mathbf{E}^a_k = \bar{\mathbf{x}}_k\mathbf{1}^\top + \mathbf{X}_k\,\mathbf{T}_k,\qquad \mathbf{T}_k = \mathbf{w}^a\mathbf{1}^\top + \mathbf{W}^a
$$

同じ $\mathbf{T}_k$ を過去の時刻 $l < k$ のアンサンブルにも掛けると、時刻間の標本共分散を通して、新しい観測の情報が過去に伝わります。

$$
\mathbf{E}_l \leftarrow \bar{\mathbf{x}}_l\mathbf{1}^\top + \mathbf{X}_l\,\mathbf{T}_k
$$

モデルの再積分は要らず、現在の推定は ETKF と変わりません。局所化するときは、格子点ごとの $\mathbf{T}_k$ を同じ格子点の過去に掛けます。

**IEnKS**（[Bocquet & Sakov 2014](https://doi.org/10.1002/qj.2236)）：[IEnKF](05_new_methods.md) の出発時刻を、観測 $L$ 回分前まで延ばします。

$$
J(\mathbf{w}) = \frac{m-1}{2}\|\mathbf{w}\|^2 + \frac{1}{2}\left\|\mathbf{y}_k - H M_{k-L\to k}(\bar{\mathbf{x}}_{k-L} + \mathbf{X}_{k-L}\mathbf{w})\right\|^2_{\mathbf{R}^{-1}}
$$

各観測は 1 回だけ使い、解析のたびに窓を観測 1 回分ずらします（SDA 方式）。それより前の観測の情報は、すでに $\bar{\mathbf{x}}_{k-L}$ と $\mathbf{X}_{k-L}$ に入っています。
非線形モデルを窓の始まりから積分し直すので、過去だけでなく現在の推定（フィルタとしての精度）もよくなります。$L=1$ で IEnKF と一致します。
窓が長すぎると、4D-Var と同じく $J$ が多峰的になって不安定になります。

この実装の IEnKS は局所化をしないので、Lorenz-96 では不安定・中立な方向の数（$F=8$ で 14）より多いメンバーが必要です。

`DAResult.xa` は平滑化した推定、`info[:filter]` はフィルタとしての推定です。**フィルタの RMSE と比べるときは `info[:filter]` を使ってください。**
4D-Var と 4DEnVar の `xa` も、窓の中の後の観測を使った推定です。

コードとの対応：[src/methods/smoother.jl](../src/methods/smoother.jl)、`iterative_analysis`（[src/methods/ienkf.jl](../src/methods/ienkf.jl)）。

## 7.2 非線形な観測と、ランクヒストグラムフィルタ

**非線形な観測**：`NonlinearObs(f, nx; idx, σo)` は、成分ごとに $y_l = f(x_{i_l}) + \varepsilon$ とする観測です。
アンサンブル手法は $\mathbf{H}\mathbf{X}$ の代わりに、各メンバーを $f$ で写した値の摂動を使います。EKF と 4D-Var は $f$ の微分（ForwardDiff）を使います。

**観測を 1 つずつ同化する**：観測誤差が無相関なら、観測は 1 つずつ同化できます。1 つの観測の同化は 2 段階に分かれます。

1. 観測に相当する予報値 $z_j = h(\mathbf{x}_j)$（スカラー）を、解析値 $z_j + \Delta z_j$ に直す
2. 線形回帰で状態の各成分に配る：$\Delta x_{ij} = \rho_i\,\dfrac{\mathrm{cov}(x_i, z)}{\mathrm{var}(z)}\,\Delta z_j$

**EAKF**（[Anderson 2001](https://doi.org/10.1175/1520-0493%282001%29129%3C2884%3AAEAKFF%3E2.0.CO%3B2)）は、1 段階目で $z$ を正規分布とみなし、平均と分散をカルマンフィルタの式に合わせます。局所化しなければ ETKF と同じ平均・共分散になります。

**RHF**（[Anderson 2010](https://doi.org/10.1175/2010MWR3253.1)）は、正規分布を仮定しません。

- $m$ 個の $z_j$ を小さい順に並べると、数直線が $m+1$ 個の区間に分かれます。真値がどの区間に入る確率も等しいとみなし、各区間に $1/(m+1)$ を置きます。
- 内側の区間では密度を一定、両端では正規分布の裾とします。
- 各区間の確率に尤度を掛けて正規化し、$i$ 番目のメンバーを、できた事後分布の $i/(m+1)$ 分位点へ動かします。

二峰性の分布でも、観測に合わない峰のメンバーを観測に合う峰へ移せます。ただし、2 段階目は EAKF と同じ線形回帰なので、非ガウス性を扱えるのは観測に相当する量についてだけです。

コードとの対応：[src/methods/serial.jl](../src/methods/serial.jl)、`NonlinearObs`（[src/twin.jl](../src/twin.jl)）。

## 7.3 弱拘束 4D-Var

[2 章](02_variational.md)の強拘束 4D-Var は、窓の中でモデルが完全に正しいとみなします。
弱拘束 4D-Var（[Trémolet 2006](https://doi.org/10.1256/qj.05.224)）は、観測間隔ごとにモデル誤差 $\boldsymbol{\eta}_k$ が加わると考え、初期値と一緒に推定します。

$$
\mathbf{x}_k = M(\mathbf{x}_{k-1}) + \boldsymbol{\eta}_k
$$

$$
J(\mathbf{x}_0, \boldsymbol{\eta}) = \frac{1}{2}\|\mathbf{x}_0 - \mathbf{x}_b\|^2_{\mathbf{B}^{-1}} + \frac{1}{2}\sum_k\|\boldsymbol{\eta}_k\|^2_{\mathbf{Q}^{-1}} + \frac{1}{2}\sum_k\|\mathbf{y}_k - H(\mathbf{x}_k)\|^2_{\mathbf{R}^{-1}}
$$

$\boldsymbol{\eta}_k$ は $\mathbf{x}_k$ にそのまま足されるので、$\boldsymbol{\eta}_k$ についての勾配は、随伴変数 $\boldsymbol{\lambda}_k$ に $\mathbf{Q}^{-1}\boldsymbol{\eta}_k$ を足すだけで求まります。
実装では $\mathbf{x}_0 = \mathbf{x}_b + \mathbf{L}_B\mathbf{v}_0$、$\boldsymbol{\eta}_k = \mathbf{L}_Q\mathbf{v}_k$ と変数変換し、最小化の条件をよくしています。$\mathbf{Q}\to 0$ で強拘束 4D-Var と一致します。

難しいのは $\mathbf{Q}$ の決め方です。このパッケージでは $\mathbf{Q} = q\,\mathbf{B}_c$（気候学的共分散の定数倍）とし、$q$ を調整します。

コードとの対応：[src/methods/wvar4d.jl](../src/methods/wvar4d.jl)。

## 7.4 4DEnVar

4DEnVar（[Liu et al. 2008](https://doi.org/10.1175/2008MWR2312.1)）は、窓の中の各時刻の摂動 $\mathbf{X}_t$ を、アンサンブルを非線形モデルで積分して用意します。修正量は

$$
\delta\mathbf{x}_t = \left(\boldsymbol{\rho}\circ\frac{\mathbf{X}_t\mathbf{Y}^\top}{m-1}\right)\left(\boldsymbol{\rho}\circ\frac{\mathbf{Y}\mathbf{Y}^\top}{m-1} + \mathbf{R}\right)^{-1}\mathbf{d}
$$

です。$\mathbf{Y}$ と $\mathbf{d}$ は、窓内の全観測の摂動と「観測 − 予報」を縦に並べたもの、$\boldsymbol{\rho}$ は空間の局所化です。
4D-Var が随伴モデルで計算する時間方向の共分散を標本共分散で置き換えるので、接線形・随伴モデルが要りません。
一方、修正量はアンサンブルの線形結合なので、窓が長くなり誤差の成長が非線形になると精度が落ちます。
摂動は、窓内の全観測を使う ETKF（局所化するときは LETKF）で更新します。気候学的な $\mathbf{B}$ とのハイブリッドは実装していません。

コードとの対応：[src/methods/envar4d.jl](../src/methods/envar4d.jl)。

## 7.5 ノイズのある観測からの学習

観測 $\mathbf{y} = \mathbf{x} + \boldsymbol{\varepsilon}$ をそのまま教師データにすると、入力にも、1 ステップの変化量にも誤差が入ります。
時間幅が短いほど変化量は小さいので、誤差の影響が相対的に大きくなります。そこで、データ同化で誤差を減らしながら学習します。

**反復学習**（[Brajard et al. 2020](https://doi.org/10.1016/j.jocs.2020.101171)、[Bocquet et al. 2020](https://doi.org/10.3934/fods.2020004)）：

1. 観測をそのまま使って予測モデルを学習する
2. その予測モデルを予報に使うアンサンブルスムーザー（7.1 節の EnKS）で、観測から状態を推定し直す
3. 推定した状態で予測モデルを学習し直し、2 に戻る

RC、NVAR など、どの予測手法とも組み合わせられます。予測モデルの誤差は乗算的インフレーションで扱います。

**RAFDA**（[Gottwald & Reich 2021](https://doi.org/10.1016/j.physd.2021.132911)）：ランダム特徴写像

$$
\Delta\mathbf{x} = \mathbf{C}\,\boldsymbol{\phi}(\mathbf{x}),\qquad \boldsymbol{\phi}(\mathbf{x}) = \left[1;\ \mathbf{x};\ \tanh(\mathbf{W}_\text{in}\mathbf{x} + \mathbf{b})\right]
$$

の重み $\mathbf{C}$ を状態に並べた拡張状態を EnKF（摂動観測法）で推定し、観測が来るたびに重みも更新します。観測されるのは $\mathbf{x}$ だけですが、アンサンブルの中の $\mathbf{x}$ と $\mathbf{C}$ の相関を通して重みが直ります。
元の論文と違い、次の状態ではなく 1 ステップの変化量を学習し、特徴に定数項と入力そのものを加えています。

どちらも、全成分を 1 ステップごとに観測し、誤差の大きさ $\sigma_o$ が分かっていることを仮定しています。Brajard らのような部分観測からの学習には対応していません。

コードとの対応：[src/forecast/noisy.jl](../src/forecast/noisy.jl)。

## 7.6 物理モデルとデータのハイブリッド予測

予報モデル $M$ に誤差があるとき、その予報を捨てずに、学習する予測モデルの入力に加えます（[Pathak et al. 2018](https://doi.org/10.1063/1.5028373)）。

$$
\Delta\mathbf{x}(k) = \mathbf{W}_\text{out}\left[1;\ \mathbf{u}(k);\ \Delta_M(k);\ \mathbf{r}(k)\right],\qquad \Delta_M(k) = M(\mathbf{x}(k)) - \mathbf{x}(k)
$$

リザバーにも $\Delta_M$ を入力します。学習は「物理モデルの予報をデータで補正する写像」を求めることに当たり、物理モデルが正しければ $\Delta_M$ の係数が 1 になります。
`train_forecaster(ESN(), X, dt; physics=model)` のように使い、RC 以外の手法（AR を除く）とも組み合わせられます。`ForecasterETKF` で同化にも使えます。

コードとの対応：`append_physics`（[src/forecast/common.jl](../src/forecast/common.jl)）。

## 7.7 比較の結果

実験の設定と結果は [README の「条件を外した比較」](../README.md#条件を外した比較) にあります。

---

参考文献の一覧は [references.md](references.md) にあります。
