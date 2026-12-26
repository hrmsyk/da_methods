# da_methods

Lorenz-63、Lorenz-96、2 スケール Lorenz-96 モデルを対象に、各種データ同化手法と、データから学習する予測手法（リザバーコンピューティング、時系列解析、機械学習）を Julia で実装・比較するパッケージ（`DAMethods.jl`）です。
全球大気モデル SpeedyWeather.jl での同化（LETKF、4D-Var）も試せます。

[![CI](https://github.com/hrmsyk/da_methods/actions/workflows/CI.yml/badge.svg)](https://github.com/hrmsyk/da_methods/actions/workflows/CI.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hrmsyk/da_methods/blob/main/notebooks/00_quickstart.ipynb)

## 目的

- 手法ごとの精度（RMSE）と計算コストの比較
- 理論と実装を対応させた教材（Google Colab で実行可能）
- 研究用の土台コード
- 論文・講義資料に使える図

## 計画

| ステップ | 内容 | 状況 |
|---|---|---|
| 1 | 土台：L63 モデル（OrdinaryDiffEq.jl）、手書きの接線形・随伴、自動微分との一致テスト、双子実験の枠組み | 完了 |
| 2 | 手法：3D-Var、4D-Var、EKF、EnKF（PO 法・ETKF・LETKF）、粒子フィルタ | 完了 |
| 3 | 比較実験：観測密度・観測誤差・アンサンブル数・同化窓長などを変えた精度とコストの比較、図の作成 | 完了 |
| 4 | 教材：Jupyter ノートブック（Colab 対応）と日本語解説 | 完了 |

## 教材（Google Colab で実行可能）

各ノートブックは、Colab で開いて「ランタイムのタイプを変更」で Julia を選べばそのまま実行できます（初回のインストールに数分かかります）。理論の解説は日本語、図のラベルは英語です。

| ノートブック | 内容 | |
|---|---|---|
| [00_quickstart](notebooks/00_quickstart.ipynb) | クイックスタート：L63 モデル、接線形・随伴と自動微分の一致、双子実験 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hrmsyk/da_methods/blob/main/notebooks/00_quickstart.ipynb) |
| [01_variational](notebooks/01_variational.ipynb) | 変分法：3D-Var（コスト関数と最適内挿、B の調整）、4D-Var（随伴による勾配、自動微分・差分との比較、同化窓とコスト関数の多峰性）、弱拘束 4D-Var（モデル誤差）、4DEnVar | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hrmsyk/da_methods/blob/main/notebooks/01_variational.ipynb) |
| [02_kalman_filters](notebooks/02_kalman_filters.ipynb) | カルマンフィルタ系：EKF とインフレーション、EnKF（PO 法）、ETKF、LETKF と局所化（Lorenz-96 で効果を確認）、IEnKF（観測間隔と非線形性）、EnKF-N（インフレーションの自動調整）、ハイブリッド EnVar（β の効果）、スムーザー（EnKS・IEnKS）、非線形な観測と RHF | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hrmsyk/da_methods/blob/main/notebooks/02_kalman_filters.ipynb) |
| [03_particle_filter](notebooks/03_particle_filter.ipynb) | 粒子フィルタ：重み付き粒子、重みの縮退と有効粒子数、リサンプリングと jitter、粒子数、局所粒子フィルタ（Lorenz-96） | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hrmsyk/da_methods/blob/main/notebooks/03_particle_filter.ipynb) |
| [04_reservoir_computing](notebooks/04_reservoir_computing.ipynb) | リザバーコンピューティング：リザバーの同期条件、リザバー観測器、RC による予測、学習データの長さ、ETKF への組み込み、ノイズのある観測からの学習、不完全な物理モデルとのハイブリッド予測、低周波と高周波に分けた学習 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hrmsyk/da_methods/blob/main/notebooks/04_reservoir_computing.ipynb) |
| [05_time_series](notebooks/05_time_series.ipynb) | 時系列解析：AR・VAR・アナログ法・NVAR による予測、学習データの長さ、ETKF への組み込み | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hrmsyk/da_methods/blob/main/notebooks/05_time_series.ipynb) |
| [06_machine_learning](notebooks/06_machine_learning.ipynb) | 機械学習：多層ニューラルネット（MLP）と LSTM による予測、ETKF への組み込み | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hrmsyk/da_methods/blob/main/notebooks/06_machine_learning.ipynb) |
| [07_attractor](notebooks/07_attractor.ipynb) | アトラクタの制約を使う手法：リヤプノフ指数とアトラクタの次元、不安定部分空間での同化（EKF-AUS）と必要なアンサンブル数、アトラクタへの射影、オートエンコーダ | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hrmsyk/da_methods/blob/main/notebooks/07_attractor.ipynb) |
| [08_speedyweather](notebooks/08_speedyweather.ipynb) | 大気モデルでの同化：全球大気モデル SpeedyWeather.jl（約 10 万変数）の双子実験、球面上の LETKF、局所化・観測密度の影響、自動微分による 4D-Var の結果 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hrmsyk/da_methods/blob/main/notebooks/08_speedyweather.ipynb) |
| [09_comparison](notebooks/09_comparison.ipynb) | 手法の比較：同じ条件での比較、調整済み比較実験の図（同化手法と、データから学習する手法）、手法の特徴のまとめ | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hrmsyk/da_methods/blob/main/notebooks/09_comparison.ipynb) |

## 解説ドキュメント

各モデルと同化手法の元になる数式と参考文献は [docs/](docs/README.md) にまとめています（[モデルと双子実験](docs/01_models.md)、[変分法](docs/02_variational.md)、[カルマンフィルタ系](docs/03_kalman.md)、[粒子フィルタ](docs/04_particle_filter.md)、[新しい手法](docs/05_new_methods.md)、[データから学習する手法](docs/06_data_driven.md)、[条件を外した手法](docs/07_extended_methods.md)、[アトラクタの制約を使う手法](docs/08_attractor.md)、[低周波と高周波に分けて学習する](docs/09_frequency_bands.md)、[大気モデルでの同化](docs/10_speedyweather.md)、[参考文献](docs/references.md)）。

## インストール

```julia
using Pkg
Pkg.add(url="https://github.com/hrmsyk/da_methods")
```

Google Colab では「ランタイムのタイプを変更」で Julia を選んでから上のコードを実行してください。

## 使い方の例

```julia
using DAMethods

m  = Lorenz63()                          # σ=10, ρ=28, β=8/3, dt=0.01
x0 = forecast(m, [1.0, 3.0, 5.0], 1000)  # 固定ステップ RK4 で積分

# 接線形（手書き）と自動微分（ForwardDiff）の伝播行列
tl_matrix(m, x0, 50) ≈ autodiff_matrix(m, x0, 50)   # true

# 双子実験
exp = make_twin(m; nsteps=2000, obs_interval=8, obs=LinearObs(3; σo=1.0))
res = assimilate(FreeRun(), exp)
mean_rmse(res, exp)
```

## モデル

| モデル | コンストラクタ | 状態次元 | 主なパラメータ |
|---|---|---|---|
| Lorenz-63 | `Lorenz63(; σ=10, ρ=28, β=8/3, dt=0.01)` | 3 | |
| Lorenz-96 | `Lorenz96(; n=40, F=8, dt=0.05)` | `n` | `F`：外力（F ≳ 8 でカオス的） |
| 2 スケール Lorenz-96 | `Lorenz96TwoScale(; K=8, J=32, F=20, h=1, c=10, b=10, dt=0.005)` | K + K·J | `c`：時間スケール比、`h`：結合の強さ |

どのモデルも同じ関数（`forecast`, `trajectory`, `tl_forecast`, `adj_forecast`, `make_twin`, 全同化手法）で扱えます。
新しいモデルは `AbstractModel` のサブタイプとして `state_dim`, `params`, `rhs`, `jacobian`, `to_state`, `default_x0` を定義すれば使えます（`src/models/common.jl` 参照）。

真値を 2 スケールモデルで作り、遅い変数だけを観測して 1 スケールの L96 で予報する「モデル誤差のある」双子実験：

```julia
truth = Lorenz96TwoScale(K=8, J=32, F=20.0)       # dt=0.005
model = Lorenz96(n=8, F=20.0, dt=0.05)             # 予報モデル（速い変数を無視）
exp = make_twin(model; truth_model=truth, nsteps=400, obs_interval=1, obs=LinearObs(8; σo=1.0))
exp.xt        # 予報モデルの空間（X のみ）での真値
exp.xt_full   # 速い変数 Y も含む真値
```

## 同化手法

| 手法 | コンストラクタ | 主なパラメータ |
|---|---|---|
| 3D-Var | `ThreeDVar(B; solver=:analytic)` | `B`：背景誤差共分散、`solver=:optim` で L-BFGS 最小化 |
| 4D-Var（強拘束） | `FourDVar(B; window=4, gradient=:adjoint)` | `window`：同化窓（観測間隔の倍数）、`gradient`：`:adjoint`（手書き随伴）/ `:forwarddiff` / `:zygote` |
| EKF | `EKF(; inflation=1.0, jac=:tl)` | `jac=:autodiff` で接線形を ForwardDiff で計算 |
| EnKF（PO 法） | `EnKF_PO(; m=10, inflation=1.0)` | `m`：アンサンブル数 |
| ETKF | `ETKF(; m=10, inflation=1.0)` | |
| LETKF | `LETKF(; m=10, inflation=1.0, loc_radius=Inf)` | `loc_radius`：局所化半径（成分番号の差で測る） |
| 粒子フィルタ（SIR） | `ParticleFilter(; n=100, resample_threshold=0.5, jitter=0.1)` | `n`：粒子数 |
| IEnKF（反復型 EnKF） | `IEnKF(; m=10, inflation=1.0, maxiter=10, tol=1e-4)` | 前回の解析時刻から反復的に解き直す（Sakov et al. 2012） |
| LETKF＋解き直し 1 回 | `ResolveLETKF(; m=10, inflation=1.0, loc_radius=Inf)` | 観測で前回の解析時刻のアンサンブルを直し、予報し直す。IEnKF の反復を 1 回で止めて局所化したもの（Bocquet & Sakov 2012; Grudzien & Bocquet 2022 と同じ考え方）。モデルの計算量は LETKF の 2 倍 |
| EnKF-N（有限サイズ EnKF） | `EnKF_N(; m=10, loc_radius=Inf)` | インフレーション不要（Bocquet 2011）。`loc_radius` で局所化 |
| ハイブリッド EnVar | `HybridEnVar(B; β=0.5, m=10, inflation=1.0, loc_radius=Inf)` | `β`：アンサンブル共分散の重み（Hamill & Snyder 2000; Lorenc 2003） |
| 局所粒子フィルタ | `LocalParticleFilter(; n=100, loc_radius=Inf, jitter=0.1)` | 重みを格子点ごとに局所化（Penny & Miyoshi 2016; Farchi & Bocquet 2018） |
| リザバー観測器（RC-obs） | `ReservoirObserver(; n=300, spectral_radius=0.9, input_scale=0.3, ridge=1e-7, loc_radius=Inf)` | 観測の履歴から状態を直接推定する（Lu et al. 2017）。実行時に予報モデルを使わない |
| EnKS（アンサンブルスムーザー） | `EnKS(; m=10, inflation=1.0, lag=5, loc_radius=Inf)` | 後の観測で過去の推定も直す（Evensen & van Leeuwen 2000）。`lag`：さかのぼる観測の数 |
| IEnKS（反復型アンサンブルスムーザー） | `IEnKS(; m=10, inflation=1.0, lag=5)` | IEnKF の窓を観測 `lag` 回分に延ばす（Bocquet & Sakov 2014） |
| EAKF | `EAKF(; m=10, inflation=1.0, loc_radius=Inf)` | 観測を 1 つずつ同化する EnKF（Anderson 2001） |
| ランクヒストグラムフィルタ（RHF） | `RHF(; m=10, inflation=1.0, loc_radius=Inf)` | 観測に相当する量に正規分布を仮定しない（Anderson 2010） |
| 弱拘束 4D-Var | `WeakFourDVar(B, Q; window=4)` | モデル誤差（共分散 `Q`）も推定する（Trémolet 2006） |
| 4DEnVar | `FourDEnVar(; m=10, inflation=1.0, window=4, loc_radius=Inf)` | 随伴モデルを使わない 4 次元同化（Liu et al. 2008） |

EnKS と IEnKS の結果は、`xa` が後の観測も使った推定、`info[:filter]` がその時刻までの観測だけを使った推定です。

観測は、線形の `LinearObs` のほかに、成分ごとの非線形関数を通した `NonlinearObs(f, nx; idx, σo)` も使えます（例：`NonlinearObs(abs, 40; σo=1.0)`）。

```julia
Bc  = climatology_cov(m)                       # 気候学的共分散
for meth in (ThreeDVar(0.05Bc), FourDVar(0.05Bc), EKF(inflation=1.01),
             EnKF_PO(m=10, inflation=1.05), ETKF(m=10, inflation=1.05),
             LETKF(m=10, inflation=1.05, loc_radius=1.0), ParticleFilter(n=200))
    r = assimilate(meth, exp)
    println(r.method, ": RMSE = ", mean_rmse(r, exp; skip=500))
end
```

`gradient=:zygote` を使うときは、先に `using SciMLSensitivity, Zygote` を実行してください（拡張モジュールとして読み込まれます）。
SciMLSensitivity はインストールとプリコンパイルに 10 分程度かかるので、Colab で使わない場合は読み込む必要はありません。

大気モデル SpeedyWeather.jl では、`using DAMethods, SpeedyWeather` としたうえで次の 2 つを使います（使い方は[解説](docs/10_speedyweather.md)）。

| 手法 | コンストラクタ | 主なパラメータ |
|---|---|---|
| 球面上の LETKF | `SphereLETKF(; loc_h=1000.0, loc_v=0.5, inflation=1.0, rtps=0.0)` | `loc_h`：水平の局所化半径（km）、`loc_v`：鉛直の局所化半径（気圧の対数の差） |
| 4D-Var | `SpeedyFourDVar(B; window=4, maxiter=15)` | `B`：`SpectralB` で作る背景誤差共分散。`using Enzyme` も必要 |

## データから学習する予測手法

方程式を使わず、時系列データだけから 1 ステップ先を学習し、繰り返して先まで予測します。

| 手法 | コンストラクタ | 分類 |
|---|---|---|
| 自己回帰（AR） | `AR(; p=10)` | 時系列解析 |
| ベクトル自己回帰（VAR） | `VAR(; p=2)` | 時系列解析 |
| アナログ法 | `Analog(; k=20, local_linear=true)` | 時系列解析 |
| 非線形ベクトル自己回帰（NVAR） | `NVAR(; p=2, degree=2)` | 時系列解析と RC の中間 |
| リザバーコンピューティング（RC） | `ESN(; n=300, spectral_radius=0.9, input_scale=0.3)` | 機械学習 |
| 多層ニューラルネット（MLP） | `MLP(; hidden=(64, 64), iterations=10000)` | 深層学習 |
| LSTM | `LSTM(; hidden=48, iterations=3000)` | 深層学習 |

```julia
f = train_forecaster(ESN(), m; ntrain=10000)       # モデルの軌道から学習（行列 X と時間幅 dt を渡せば手持ちのデータでも可）
H = trajectory(m, x0, 200)                          # 現在までの履歴
P = forecast(f, H, 500)                             # 500 ステップ先まで予測

# 予報モデルの代わりに ETKF の予報に使う
res = assimilate(ForecasterETKF(f; m=10, inflation=1.05), exp)

# Lorenz-96 では、両側 2 個までの近傍だけを使う共通の規則として学習する（stencil）
f96 = train_forecaster(LSTM(), Lorenz96(); ntrain=3000, stencil=2)
```

観測にノイズがあるときの学習と、不完全な物理モデルとの組み合わせ：

```julia
# 同化と学習を交互に繰り返す（Y はノイズのある観測、σo はその標準偏差）
f = train_forecaster_iterative(ESN(n=200, ridge=1e-6), Y, dt; σo=0.45, inflation=1.2)
# ランダム特徴写像の重みを EnKF で逐次学習する（RAFDA）
f = train_forecaster_rafda(RandomFeatures(ridge=1e-6), Y, dt; σo=0.45, γ=0.1, inflation=1.02)
# 物理モデルの予報を入力に加えるハイブリッド予測
f = train_forecaster(ESN(), X, dt; physics=Lorenz63(ρ=29.4))
```

低周波と高周波に分けて学習する（分割には各時刻までの値だけを使う）：

```julia
w = window_fft_weights(40, 20)                                        # 直近 40 個、周期 20 ステップで分ける
f = train_forecaster(BandSplit(ESN(); weights=w), X, dt)              # 両帯域をまとめて入力
f = train_band_forecaster(ESN(), X, dt; weights=w)                    # 帯域ごとに予測して足す
f = train_lowpass_forecaster(ESN(ridge=1e-4), Y, dt; cutoff=10)       # 高周波を捨てる
```

ニューラルネットは Flux.jl などを使わずに書いてあるので、Colab でも追加のインストールは要りません。

## アトラクタの制約を使う手法

カオス系の解は、状態空間のごく一部（アトラクタ）にしか存在しません。このことを明示的に使う手法です（[解説](docs/08_attractor.md)）。

| 手法 | コンストラクタ | 内容 |
|---|---|---|
| EKF-AUS | `EKF_AUS(; m=2, inflation=1.0)` | 誤差が成長する `m` 本の方向だけで解析する EKF（Trevisan & Palatella 2011）。`m` の目安は `lyapunov_spectrum(model)` の非負の指数の数 |
| 解析値の射影 | `ProjectedDA(method, lib)` | 解析値を、過去の軌道の標本 `lib = AttractorLibrary(model)` から作る局所的な接平面へ引き戻す |
| 予測値の射影 | `ProjectedForecaster(f, lib)` | 学習した予測モデル `f` の予測値を 1 ステップごとに引き戻す |
| 低次元の座標での ETKF | `LatentETKF(ae; m=10, inflation=1.0)` | オートエンコーダ `ae = train_autoencoder(Autoencoder(latent=2), model)` で圧縮した座標の中で解析する（Peyron et al. 2021） |

```julia
λ = lyapunov_spectrum(Lorenz96())              # リヤプノフ指数（正のものが 13 本、ほぼ 0 が 1 本）
kaplan_yorke_dimension(λ)                       # アトラクタの次元（約 27）

lib = AttractorLibrary(m; nsamples=20000)      # Lorenz-63 のアトラクタの標本
res = assimilate(ProjectedDA(ThreeDVar(0.02climatology_cov(m)), lib), exp)
```

![AUS](figures/fig_attractor_aus.png)

**図**：Lorenz-96 のリヤプノフ指数（左）と、使う方向の数を変えたときの調整済み RMSE（中：EKF-AUS、右：ETKF、5 シード平均、観測誤差で割った値）。破線は、誤差が成長する方向 13 本と中立な方向 1 本を合わせた 14。

- 同化に必要な方向の数は、状態の次元（40）ではなく、誤差が成長する方向と中立な方向の数（14）でほぼ決まる。観測誤差が 0.01 のとき、EKF-AUS は 14 方向、ETKF は 15 メンバーで安定した。観測誤差が 1 では、EKF と同じ精度になるのに 20 方向が必要だった。
- 解析値のアトラクタへの射影は、ほとんど効果がない（3D-Var で RMSE が最大約 1% 下がるだけで、ETKF では改善しない）。アトラクタに垂直な誤差はモデル自身が消すので、取り除けるものが残っていないためである。学習データが短いアナログ法の予測では、発散を防げる。
- オートエンコーダは Lorenz-63 を 2 個の数に圧縮できる（復元誤差 0.22、PCA は 1.68）が、その座標での ETKF は、もとの空間の ETKF より誤差が大きい（0.52 対 0.26）。Lorenz-96 では、アトラクタの次元に近い 28 次元でも大きな復元誤差が残る。

## 比較実験

```sh
julia --project=scripts -e 'using Pkg; Pkg.instantiate()'
julia --project=scripts -t auto scripts/experiments.jl   # 約 40 分（4 スレッド、Lorenz-96 を含む）。results/*.csv を出力
julia --project=scripts -t auto scripts/forecast_experiments.jl   # 約 30 分（4 スレッド）。予測手法の比較（図 7, 8）
julia --project=scripts -t auto scripts/extended_experiments.jl  # 条件を外した比較（図 9〜13）
julia --project=scripts scripts/figures.jl               # figures/*.png を出力（FIG_FORMAT=pdf で PDF）
julia --project=scripts -t auto scripts/attractor_experiments.jl   # 約 25 分（4 スレッド）。アトラクタの制約を使う手法の比較
julia --project=scripts scripts/attractor_figures.jl     # figures/fig_attractor_*.png を出力
julia --project=scripts scripts/band_experiments.jl      # 約 1 時間半（4 プロセス）。低周波と高周波に分けた学習の比較
julia --project=scripts scripts/band_figures.jl          # figures/fig_bands*.png を出力
```

**設定**：dt = 0.01、観測間隔 8 ステップ（0.08 時間単位）、x, y, z をすべて観測、観測誤差 σₒ = √2、
5000 ステップ同化して先頭 500 ステップを除いた RMSE の時間平均、真値と観測を変えた 5 シード。
各手法はパラメータ（3D-Var/4D-Var は B = α × 気候学的共分散の α、EKF/EnKF はインフレーション係数、
LETKF は局所化半径も、PF は jitter、ハイブリッド EnVar は α・β・インフレーション、LPF は jitter と局所化半径、
RC-obs はスペクトル半径・入力の大きさ・正則化係数（Lorenz-96 では正則化係数の代わりに局所化半径）、EnKF-N は調整なし）を格子で走査し、5 シード平均 RMSE が最小のものを用いています
（調整と評価に同じシードを使っているので、値はやや楽観的です）。
Lorenz-96 の比較（図 6）は、40 変数をすべて毎ステップ観測（σₒ = 1）、2000 ステップのうち先頭 500 を除いた RMSE、5 シード、
アンサンブル 10 メンバー・粒子 100 個です。

![時系列](figures/fig1_timeseries.png)

**図 1**：シード 1 の x 成分（上）と、1 時間単位の移動平均 RMSE（下、対数軸）。破線は観測誤差 σₒ。

![基準設定](figures/fig2_base_rmse.png)

**図 2**：基準設定での調整済み RMSE。点は各シード（n = 5）、横線はその平均、白丸はアンサンブルスプレッド
（EKF は √(tr P / 3)）。EnKS と IEnKS は後の観測（ラグ 8 回分まで）も使った推定で、4D-Var 系と 4DEnVar も窓の中の後の観測を使っています。

![感度](figures/fig3_sensitivity.png)

**図 3**：観測間隔（左）、観測誤差（中）、観測する変数（右）を変えたときの調整済み RMSE（5 シード平均、対数軸）。
ほかの条件は基準設定のまま。

![アンサンブル数と同化窓](figures/fig4_ensemble_window.png)

**図 4**：左はアンサンブル数（EnKF 系）と粒子数（PF）、右は 4D-Var の同化窓の長さ（誤差棒は 5 シードの標準偏差）。

![計算コスト](figures/fig5_cost.png)

**図 5**：5000 ステップの同化にかかった時間（1 スレッド、コンパイル時間を除く、5 シード平均）と RMSE。RC-obs は学習（1 秒程度）の時間を含みません。

![Lorenz-96](figures/fig6_l96.png)

**図 6**：Lorenz-96（40 変数）での調整済み RMSE（対数軸）。点は各シード（n = 5）、横線はその平均、破線は観測誤差。
アンサンブルは 10 メンバーで、局所化を使える手法（LETKF、EnKF-N、ハイブリッド EnVar、LPF、EnKS、EAKF、RHF、4DEnVar）は局所化半径も走査しています。

![予測手法](figures/fig7_forecast.png)

**図 7**：データから学習する手法の予測精度。左は 10000 ステップで学習したときのリード時間ごとの RMSE（灰色の破線は気候値、点線は持続予報、5 シードの幾何平均）。
右は学習データの長さと有効予測時間（誤差が気候学的なばらつきの 40% を超えるまでの時間、リヤプノフ時間単位。誤差棒は 5 シードの標準偏差）。AR と VAR はほぼ重なっています。

![予測手法を使った同化](figures/fig8_forecast_da.png)

**図 8**：学習した予測モデルを予報に使ったときの同化の RMSE（インフレーションは調整済み）。色は図 7 と同じ。左は Lorenz-63 の ETKF（黒の実線は正しい予報モデルを使った場合、破線は観測誤差）、
右は Lorenz-96 の LETKF（10000 ステップで学習、局所化半径 4 に固定、点は各シード、横線は平均）。

学習データは誤差のないモデル軌道です。各手法の設定（遅れの長さ、ノード数、学習の繰り返し回数など）は、評価と別のシードの予備実験で手で選びました。
アナログ法の事例数は 10000 が上限です。設定は `scripts/forecast_experiments.jl` にあります。

**主な結果**

- 流れに依存する誤差共分散を使う手法は、ほぼすべての条件で 3D-Var より精度が高い（観測間隔 24 では EKF と 3D-Var がほぼ同じ）（図 2, 3）。
- 基準設定では、スムーザーを除くと IEnKF（反復型 EnKF）が最も精度が高く（RMSE 0.22）、4D-Var（窓 0.32、0.25）、ETKF と LPF（0.26）、EnKF-N（0.27）が続く（図 2）。
- IEnKF は観測間隔を広げても誤差の増え方が小さく、観測間隔 24 では全手法で最良（0.42）。観測誤差が大きい（σₒ = 4）ときや x だけを観測するときは、非ガウス性に強い PF が最良で、4D-Var が続く（図 3）。
- EnKF-N はインフレーションを調整しなくても、調整済み ETKF に近い精度（0.27 対 0.26）になる。ただし 3 メンバーでは発散した（図 4）。
- ハイブリッド EnVar は、L63 では気候学的共分散を混ぜる効果が小さく、ETKF より劣る（0.37）。最良の β は走査範囲の上端 0.75 で、β = 1 は ETKF に一致する。
- Lorenz-63 には空間構造がないため、LETKF と LPF は局所化半径 ∞ が常に最良だった（LETKF は ETKF と、LPF は毎回リサンプリングする PF と同じ）。
- PF は 300 粒子以上で EnKF を上回るが、計算時間は ETKF の約 8 倍（100 粒子時点）。IEnKF は ETKF の約 1.8 倍。EnKF-PO は少数メンバーで劣化し、ETKF は 3 メンバーでも安定（図 4, 5）。
- 4D-Var は窓を長くすると精度が上がるが、窓が長く B が小さすぎるとコスト関数の多峰性により局所解に落ちるシードが現れる（Pires, Vautard & Talagrand, 1996, Tellus A で知られた問題）。
- Lorenz-96（40 変数、10 メンバー）では、局所化しない EnKF 系（EnKF-PO、ETKF、IEnKF）は観測誤差を超える誤差になり、PF も 100 粒子では足りない。局所化した LETKF と EnKF-N（0.21〜0.22）、EKF（0.21）が最良で、ハイブリッド EnVar（0.29）、LPF（0.35）がそれに続く。LPF は PF の誤差を約 3.5 分の 1 にした（図 6）。局所化した EnKS（ラグ 8）は後の観測も使って 0.14 まで下がるが、局所化しない IEnKS は 10 メンバーでは発散する。
- リザバー観測器（RC-obs）は、実行時に予報モデルを使わないのに、Lorenz-63 のすべての条件で 3D-Var より精度が高い（基準設定で 0.57 対 0.72）。ただしアンサンブル手法や 4D-Var には及ばない（図 2, 3）。Lorenz-96 では 0.51 で、3D-Var（0.41）より悪い（図 6）。
- 予測では、Lorenz-63 は RC（9.6 リヤプノフ時間）と NVAR（7.3）、Lorenz-96 は LSTM（3.0）と RC（2.7）が長く予測できた。線形の AR・VAR はどちらでも 0.5 未満だった（図 7、学習 10000 ステップ）。ただし、RC は Lorenz-96 で、アナログ法は Lorenz-63 で、有効予測時間を過ぎたあとに予測値が発散することがある。
- NVAR は 2 次の多項式で書ける Lorenz-63 に特に有利な手法である。MLP と LSTM は小さなネットワークを短時間学習しただけなので、深層学習の上限を示すものではない。
- 学習した予測モデルを ETKF に組み込むと、Lorenz-63 では RC と NVAR が 1000 ステップの学習だけで正しい予報モデルと同じ精度（0.26）になった。Lorenz-96 では LSTM（0.26）と RC（0.29）が正しいモデル（0.23）に近い。AR・VAR を使うと観測誤差と同程度か、それより悪い（図 8）。

### 条件を外した比較

ここまでの比較は、主に「観測は線形」「予報モデルは正しい」「学習データに誤差がない」という条件でした。
`scripts/extended_experiments.jl`（約 2 時間、4 スレッド）で、条件を 1 つずつ外して比べた結果です。パラメータの選び方とシードの数は上と同じです
（図 12 の学習の設定だけは、別の予備実験で手で選びました）。

![スムーザー](figures/fig9_smoother.png)

**図 9**：スムーザーのラグ、または同化窓の長さと RMSE（対数軸、誤差棒は 5 シードの標準偏差）。実線は後の観測も使った推定、破線はその時刻までの観測だけを使った推定。
4D-Var は窓 16、Lorenz-96 の IEnKS はラグ 16 までを計算しています。

![非線形な観測](figures/fig10_nonlinear_obs.png)

**図 10**：(a) 観測間隔（Lorenz-63、EnKF 系は 40 メンバー、PF は 300 粒子）、(b) 観測演算子（Lorenz-96、全変数を毎ステップ観測、20 メンバー、LPF は 100 粒子）。
(b) の観測誤差は 1（exp だけ 0.5）です。

![モデル誤差](figures/fig11_model_error.png)

**図 11**：2 スケール Lorenz-96（K = 8）を真値、1 スケールの Lorenz-96 を予報モデルとしたときの RMSE（対数軸、アンサンブルは 20 メンバー）。

![ノイズのある学習データとハイブリッド予測](figures/fig12_learning.png)

**図 12**：(a) ノイズのある観測から学習した予測の有効予測時間（Lorenz-63、dt = 0.02、4000 ステップで学習）。RF はランダム特徴写像、+DA は同化と学習の反復、点線は誤差のないデータで学習した場合。
(b)(c) 不完全な物理モデルと RC のハイブリッド予測。(c) は遅い変数だけを学習し、時間は 1 スケールモデルのリヤプノフ時間に換算しています。

**主な結果**

- スムーザーは、ラグを長くするほど過去の推定がよくなる。ラグ 16 で、Lorenz-63 では EnKS が 0.13、IEnKS が 0.10（ETKF は 0.26）。IEnKS は後の観測を使わない現在の推定でも ETKF より高精度（最良で 0.19）（図 9）。
- 4DEnVar は随伴モデルなしで、短い窓では 4D-Var より高精度だが、局所化しない場合、Lorenz-63 では窓 8、Lorenz-96 では窓 4 から破綻する（図 9）。局所化すると、Lorenz-96 の窓 4・10 メンバーでも 0.21 になる（図 6）。
- RHF は、観測間隔を延ばした Lorenz-63 で EnKF 系より高精度（間隔 25 で 0.73、ETKF は 1.00）。ただし PF（0.51）には及ばない。全変数を毎ステップ観測する Lorenz-96 では、非線形な観測でも LETKF・EAKF より誤差が 1〜2 割大きく、利点は見られなかった（図 10）。
- 予報モデルに誤差があると、強拘束 4D-Var は窓を 2 から 8 に延ばすと 0.48 から 0.71 に悪化する。弱拘束 4D-Var は 0.45 から 0.39 によくなる。IEnKS と 4DEnVar は長い窓でモデル誤差の影響を強く受ける（図 11）。
- モデル誤差がない基準設定では、弱拘束 4D-Var は強拘束と同じ精度で、利点はない（図 2, 6）。
- 観測誤差 0.45 のデータでそのまま学習すると、RC の有効予測時間は 4.4 から 2.4 リヤプノフ時間に縮む。同化と学習の反復で 3.3 まで回復する。RAFDA は、同じランダム特徴写像をそのまま学習するより長く予測できるが、反復学習には及ばない（図 12a）。
- ハイブリッド予測は、Lorenz-63 で 10.3 リヤプノフ時間（RC だけで 7.8、物理モデルだけで 0.9）、2 スケール Lorenz-96 で 6.1（同 4.9、1.3）（学習 10000 ステップ、図 12b, c）。同化に組み込むと、2 スケール Lorenz-96 の RMSE は物理モデルを使う ETKF の 0.63 から 0.31 に下がる（`results/hybrid_da.csv`）。

どの実験も、全変数を観測し、観測誤差の大きさが正しく分かっている理想的な条件です。図 10b の LETKF・EAKF・EnKF-N と、図 11 の 4DEnVar の長い窓では、最良のパラメータが走査範囲の端にありました。

### LETKF に解き直しを 1 回加える

観測で前回の解析時刻のアンサンブルを直し、そこから予報し直す `ResolveLETKF`（図では LETKF+1、[解説](docs/05_new_methods.md#解き直しを-1-回だけ行う-letkf)）を、観測間隔を変えて比べました。
モデルの計算量が 2 倍になるので、メンバー数を 2 倍（20）にした LETKF とも比べています。

![解き直しを加えた LETKF](figures/fig13_resolve.png)

**図 13**：観測間隔と調整済み RMSE（全変数を観測、観測 1000 回分以上、誤差棒は 5 シードの標準偏差）。Lorenz-63 では局所化していないので、LETKF は ETKF と同じです。

- Lorenz-96 では、観測間隔 4 で RMSE が 0.470 から 0.397 に、間隔 6 で 0.652 から 0.575 に下がる。計算量が同じ 20 メンバーの LETKF（0.437、0.613）よりもよい。
- 観測間隔が短いと利点はない。間隔 2 では 20 メンバーの LETKF と同程度（0.275 と 0.272）で、毎ステップ観測するときはメンバー数を増やす方がよい（0.196 と 0.183）。
- Lorenz-63 では、間隔 16 まで、収束するまで反復する IEnKF と同じ精度になる（間隔 16 で 0.320 と 0.316、LETKF は 0.511）。間隔 24 では 1 回では足りず、シードによって大きく崩れる（0.88 ± 0.34、IEnKF は 0.41）。

最良のパラメータが走査範囲の端にあったのは、Lorenz-96 の間隔 6 の LETKF と LETKF+1（インフレーション 1.5）、間隔 1 と 2 の 20 メンバーの LETKF（局所化半径 12）、Lorenz-63 の一部（インフレーション 1.0）です。

### 低周波と高周波に分けた学習

観測を低周波と高周波に分けてから学習すると予測がよくなるかを、2 スケール Lorenz-96 で調べました（[解説](docs/09_frequency_bands.md)）。

![帯域に分けた学習](figures/fig_bands.png)

**図**：有効予測時間（モデル時間、長いほどよい。10 シード、パラメータは別のシードで調整）。左から、ノイズなし、速い変数を 1 つ加えた観測、標準偏差の約 3 割のノイズ。

- 両帯域の入力、帯域ごとの予測、高周波の除去のどれも、RC と LSTM のどちらでも、分割なしを確実には上回らなかった。多くの条件では予測できる時間が短くなった。
- ノイズがあるときの LSTM では、両帯域の入力で平均 7% 伸びた（信頼区間は 0 を含む）が、周波数で分けずに過去の値を足すだけのほうが伸びた（12%）。
- 分けるときに予測開始後の値も使ってしまうと、比べた 8 通りのすべてで精度が見かけ上よくなった。

### 大気モデルでの同化

格子点値で約 10 万変数の全球大気モデル [SpeedyWeather.jl](https://github.com/SpeedyWeather/SpeedyWeather.jl) を使った双子実験です（[解説](docs/10_speedyweather.md)、[ノートブック](notebooks/08_speedyweather.ipynb)）。
地形や海陸のない「水惑星」の設定で、286 か所の観測所から 6 時間ごとに観測します。現実の地球を再現するものではありません。

![大気モデルでの同化](figures/fig_speedy_series.png)

**図**：全球の RMSE（太い線は 3 通りの初期値の平均、破線は LETKF のスプレッド、点線は観測誤差）。

- 20 メンバーの LETKF で、σ = 0.60 の東西風の誤差は、同化なしの 4.69 m/s から 0.23 m/s に下がった（10〜20 日目の平均）。局所化しないと、同化なしより悪くなる。
- 自動微分（Enzyme）で、物理過程を含むモデルの 24 時間分の勾配を正しく計算できた（差分との相対差は 10⁻⁵ 以下）。
- その勾配を使った 4D-Var（24 時間の窓）では、東西風の誤差は 0.37 m/s だった（6〜10 日目の平均。同じ期間の LETKF は 0.25 m/s）。背景誤差共分散が簡単なもの（変数どうしの相関なし）なので、手法の優劣を示すものではない。

```bash
julia --project=scripts/speedy -e 'using Pkg; Pkg.instantiate()'
julia -t 4 --project=scripts/speedy scripts/speedy/letkf_experiments.jl   # 約 1 時間半（4 スレッド）
julia --project=scripts/speedy scripts/speedy/var4d_experiments.jl        # 約 3 時間。最初のコンパイルに 10 分以上かかる
julia --project=scripts/speedy scripts/speedy/figures.jl
```

## 可視化と比較

### 作図関数（Plots.jl）

`using Plots` すると作図関数が使えるようになります（拡張モジュール。本体の依存には入れていません）。
どのモデル・どの手法の結果にも同じ関数で使えます。手法ごとの色は固定です（`method_color`）。

```julia
using DAMethods, Plots
m   = Lorenz96()
exp = make_twin(m; nsteps=600, obs_interval=1, obs=LinearObs(40; idx=1:2:40, σo=1.0))
Bc  = climatology_cov(m)
res = compare(exp, [FreeRun(), ThreeDVar(0.1Bc), EKF(inflation=1.05),
                    ETKF(m=20, inflation=1.08), LETKF(m=20, inflation=1.05, loc_radius=4.0)])

summary_table(exp, res; skip=100)                 # 平均 RMSE・スプレッド・計算時間
plot_timeseries(exp, res; vars=[1, 2], tspan=(0, 10))   # 変数ごとの時系列（真値・観測・推定値）
plot_error(exp, res; window=5, logscale=true)      # RMSE（実線）とスプレッド（破線）の時間変化
plot_phase(exp, res; vars=(1, 3))                  # 相平面（L63 ならバタフライ）
plot_hovmoller(exp, res[end]; kind=:error)         # 時間×変数のヒートマップ（:truth, :estimate, :error）
plot_summary(exp, res; skip=100)                   # 精度と計算時間の棒グラフ
plot_dashboard(exp, res; skip=100)                 # 上の図を 1 枚にまとめたもの
```

ラベルは英語が既定です（Plots の GR バックエンドの既定フォントには日本語の字形がないため）。
日本語フォントを使える環境では `set_plot_language(:ja)` で日本語にできます。

### 比較ビューア（ブラウザ）

`viz/index.html` は、モデル・パラメータ・変数・手法を切り替えて結果を見比べるページです。
時系列、RMSE の時間変化、精度と計算時間、パラメータを変えたときの平均 RMSE、Hovmöller 図（L63 は相平面）、数値の表を表示します。
データは次のスクリプトで作ります（3 モデル × 約 30 設定 × 8 手法、2 分程度）。

```bash
julia --project=. scripts/viz/export_viz.jl      # viz/data/ に JSON を書き出す
cd viz && python3 -m http.server 8000            # http://localhost:8000 を開く
```

設定や手法のパラメータは `scripts/viz/export_viz.jl` の先頭のシナリオ定義で変えられます。
手法のパラメータは手で選んだ値で、1 シードの結果です。調整済み・多数シードでの比較は上の「比較実験」を参照してください。

## 構成

```
src/
  DAMethods.jl         モジュール本体
  models/common.jl     モデル共通の時間積分（OrdinaryDiffEq.jl、既定は固定ステップ RK4）
  models/lorenz63.jl   Lorenz-63 モデル
  models/lorenz96.jl   Lorenz-96 モデル
  models/lorenz96_2scale.jl  2 スケール Lorenz-96 モデル
  models/tangent.jl    接線形・随伴モデル（RK4 を離散的に微分）と自動微分による伝播行列
  viz.jl               比較の補助関数と作図関数の宣言
  twin.jl              双子実験（真値・観測の生成）と同化手法の共通インターフェース
  metrics.jl           RMSE・スプレッド
  methods/             同化手法
  forecast/            データから学習する予測手法（時系列解析、RC、ニューラルネット）と ETKF への組み込み
  attractor/           アトラクタの制約を使う手法（リヤプノフ指数、AUS、射影、オートエンコーダ）
  atmosphere/          大気モデル（SpeedyWeather.jl）での双子実験と、球面上の LETKF
ext/                   拡張モジュール：SciMLSensitivity + Zygote による 4D-Var 勾配（L63 のみ）、Plots による作図関数、
                       SpeedyWeather.jl との接続、SpeedyWeather.jl + Enzyme による 4D-Var
scripts/               比較実験（experiments.jl、forecast_experiments.jl、extended_experiments.jl）と作図（figures.jl）。Plots.jl を使う別環境
scripts/speedy/        大気モデルの実験と作図（SpeedyWeather.jl を使う別環境）
scripts/viz/           比較ビューアのデータを作るスクリプト
results/               実験結果の CSV
figures/               図
viz/index.html         比較ビューア
test/runtests.jl       テスト（test_ext.jl, test_plots.jl, test_speedy.jl, test_speedy_var4d.jl は拡張のテスト）
notebooks/             Colab 対応ノートブック
docs/                  解説ドキュメント（数式と参考文献）
```

## 設計メモ

- 時間積分は依存を軽くするため `DifferentialEquations.jl` 本体ではなく、そのサブパッケージ `OrdinaryDiffEqLowOrderRK`（RK4）と `OrdinaryDiffEqTsit5`（適応ステップ）を使っています。
- 手書きの接線形・随伴と自動微分が丸め誤差の範囲で一致するよう、既定は固定ステップ RK4 です。`forecast(m, x, n; alg=Tsit5())` で適応ステップにも切り替えられます。
- 新しい同化手法は `DAMethod` のサブタイプを定義し、`assimilate(method, exp::TwinExperiment)` が `DAResult` を返すように実装します。

## テスト

```julia
using Pkg; Pkg.test("DAMethods")
```
