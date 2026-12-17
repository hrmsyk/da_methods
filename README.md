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
| 1 | 土台：L63 モデル（OrdinaryDiffEq.jl）、手書きの接線形・随伴、自動微分との一致テスト、双子実験の枠組み | 実装済み |
| 2 | 手法：3D-Var、4D-Var、EKF、EnKF（PO 法・ETKF・LETKF）、粒子フィルタ | 未着手 |
| 3 | 比較実験：観測密度・観測誤差・アンサンブル数・同化窓長などを変えた精度とコストの比較、図の作成 | 未着手 |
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

## 構成

```
src/
  DAMethods.jl         モジュール本体
  models/lorenz63.jl   Lorenz-63 モデル（OrdinaryDiffEq.jl で積分、既定は固定ステップ RK4）
  models/tangent.jl    接線形・随伴モデル（RK4 を離散的に微分）と自動微分による伝播行列
  twin.jl              双子実験（真値・観測の生成）と同化手法の共通インターフェース
  metrics.jl           RMSE・スプレッド
test/runtests.jl       テスト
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
