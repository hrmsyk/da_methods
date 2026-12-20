# da_methods

Lorenz-63 モデルを対象に、各種データ同化手法を Julia で実装・比較するパッケージ（`DAMethods.jl`）です。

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
| 3 | 比較実験：観測密度・観測誤差・アンサンブル数・同化窓長などを変えた精度とコストの比較、図の作成 | 実装済み |
| 4 | 教材：Jupyter ノートブック（Colab 対応）と日本語解説 | 未着手 |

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

## 比較実験

```sh
julia --project=scripts -e 'using Pkg; Pkg.instantiate()'
julia --project=scripts -t auto scripts/experiments.jl   # 約 15 分（4 スレッド）。results/*.csv を出力
julia --project=scripts scripts/figures.jl               # figures/*.png を出力（FIG_FORMAT=pdf で PDF）
```

**設定**：dt = 0.01、観測間隔 8 ステップ（0.08 時間単位）、x, y, z をすべて観測、観測誤差 σₒ = √2、
5000 ステップ同化して先頭 500 ステップを除いた RMSE の時間平均、真値と観測を変えた 5 シード。
各手法はパラメータ（3D-Var/4D-Var は B = α × 気候学的共分散の α、EKF/EnKF はインフレーション係数、
LETKF は局所化半径も、PF は jitter）を格子で走査し、5 シード平均 RMSE が最小のものを用いています
（調整と評価に同じシードを使っているので、値はやや楽観的です）。

![時系列](figures/fig1_timeseries.png)

**図 1**：シード 1 の x 成分（上）と、1 時間単位の移動平均 RMSE（下、対数軸）。破線は観測誤差 σₒ。

![基準設定](figures/fig2_base_rmse.png)

**図 2**：基準設定での調整済み RMSE。点は各シード（n = 5）、横線はその平均、白丸はアンサンブルスプレッド
（EKF は √(tr P / 3)）。

![感度](figures/fig3_sensitivity.png)

**図 3**：観測間隔（左）、観測誤差（中）、観測する変数（右）を変えたときの調整済み RMSE（5 シード平均、対数軸）。
ほかの条件は基準設定のまま。

![アンサンブル数と同化窓](figures/fig4_ensemble_window.png)

**図 4**：左はアンサンブル数（EnKF 系）と粒子数（PF）、右は 4D-Var の同化窓の長さ（誤差棒は 5 シードの標準偏差）。

![計算コスト](figures/fig5_cost.png)

**図 5**：5000 ステップの同化にかかった時間（1 スレッド、コンパイル時間を除く、5 シード平均）と RMSE。

**主な結果**

- 流れに依存する誤差共分散を使う手法（4D-Var、EKF、EnKF、PF）は、ほぼすべての条件で 3D-Var より精度が高い（観測間隔 24 では EKF と 3D-Var がほぼ同じ）（図 2, 3）。
- 基準設定では 4D-Var（窓 0.32）が最も精度が高く、ETKF、EnKF-PO / PF、EKF が続く。
- 観測が疎・雑音が大きい・一部の変数しか観測しないといった厳しい条件ほど、非ガウス性に強い PF が最も精度が高く、4D-Var が続く（図 3）。
- Lorenz-63 には空間構造がないため、LETKF は局所化半径 ∞（= ETKF）が常に最良だった。
- PF は 300 粒子以上で EnKF を上回るが、計算時間は ETKF の約 7 倍（100 粒子時点）。EnKF-PO は少数メンバーで劣化し、ETKF は 3 メンバーでも安定（図 4, 5）。
- 4D-Var は窓を長くすると精度が上がるが、窓が長く B が小さすぎるとコスト関数の多峰性により局所解に落ちるシードが現れる（Pires, Vautard & Talagrand, 1996, Tellus A で知られた問題）。

## 構成

```
src/
  DAMethods.jl         モジュール本体
  models/lorenz63.jl   Lorenz-63 モデル（OrdinaryDiffEq.jl で積分、既定は固定ステップ RK4）
  models/tangent.jl    接線形・随伴モデル（RK4 を離散的に微分）と自動微分による伝播行列
  twin.jl              双子実験（真値・観測の生成）と同化手法の共通インターフェース
  metrics.jl           RMSE・スプレッド
  methods/             同化手法（common, var3d, var4d, ekf, enkf, pf）
scripts/               比較実験（experiments.jl）と作図（figures.jl）。Plots.jl を使う別環境
results/               実験結果の CSV
figures/               図
ext/                   SciMLSensitivity + Zygote による 4D-Var 勾配（拡張モジュール）
test/runtests.jl       テスト（test_ext.jl は拡張のテスト）
notebooks/             Colab 対応ノートブック
```

## 設計メモ

- 時間積分は依存を軽くするため `DifferentialEquations.jl` 本体ではなく、そのサブパッケージ `OrdinaryDiffEqLowOrderRK`（RK4）と `OrdinaryDiffEqTsit5`（適応ステップ）を使っています。
- 手書きの接線形・随伴と自動微分が丸め誤差の範囲で一致するよう、既定は固定ステップ RK4 です。`forecast(m, x, n; alg=Tsit5())` で適応ステップにも切り替えられます。
- 新しい同化手法は `DAMethod` のサブタイプを定義し、`assimilate(method, exp::TwinExperiment)` が `DAResult` を返すように実装します。

## テスト

```julia
using Pkg; Pkg.test("DAMethods")
```
