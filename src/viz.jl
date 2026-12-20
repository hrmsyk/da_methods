# 可視化・比較のための補助関数
#
# 作図関数そのもの（plot_timeseries など）は Plots.jl を読み込んだときだけ有効になる
# 拡張モジュール（ext/DAMethodsPlotsExt.jl）で実装する。ここでは本体側の宣言と、
# 作図に依存しない比較用の関数を置く。

"""
    compare(exp, methods; rng_seed=1)

双子実験 `exp` に複数の手法を適用し、`DAResult` のベクトルを返す。
`methods` は `DAMethod` のコレクション（`FreeRun()` を含めてもよい）。
"""
compare(exp::TwinExperiment, methods; rng_seed::Integer=1) =
    [assimilate(meth, exp; rng=Xoshiro(rng_seed)) for meth in methods]

"""
    summary_table(exp, results; skip=0)

各手法の平均 RMSE・平均スプレッド・計算時間を NamedTuple のベクトルで返す。
"""
function summary_table(exp::TwinExperiment, results; skip::Integer=0)
    map(results) do r
        sp = isempty(r.spread) ? NaN : mean(r.spread[skip+1:end])
        (method=r.method, rmse=mean_rmse(r, exp; skip), spread=sp, time=r.elapsed)
    end
end

"""
    observed_vars(exp)

観測されている状態変数の番号（観測演算子の各行が主に見ている成分）。
"""
observed_vars(exp::TwinExperiment) = [argmax(abs.(row)) for row in eachrow(exp.obs.H)]

"""
    obs_times(exp)

観測時刻（モデル時間）。
"""
obs_times(exp::TwinExperiment) = exp.obs_steps .* exp.model.dt

"""
    model_times(exp)

各モデルステップの時刻（0, dt, …, nsteps·dt）。
"""
model_times(exp::TwinExperiment) = (0:exp.nsteps) .* exp.model.dt

# ---- 作図関数（Plots 拡張で実装） ----
const _NEED_PLOTS = "作図関数を使うには `using Plots` を実行してください（拡張モジュールとして読み込まれます）。"

"""
    plot_timeseries(exp, results; vars=1:min(3, nx), tspan=nothing, obs=true)

状態変数ごとの時系列（真値・観測・各手法の推定値）。`vars` で変数を選ぶ。
"""
function plot_timeseries end

"""
    plot_error(exp, results; spread=true, logscale=false, window=1)

各手法の RMSE の時間変化（`spread=true` なら破線でスプレッドも重ねる）。
`window` > 1 なら移動平均で平滑化する。
"""
function plot_error end

"""
    plot_phase(exp, results; vars=(1, 3), tspan=nothing)

2 変数の相平面（L63 ならバタフライ）に真値と推定値の軌道を描く。
"""
function plot_phase end

"""
    plot_hovmoller(exp, result=nothing; kind=:error, tspan=nothing)

時間×変数のヒートマップ。`kind` は `:truth`（真値）、`:estimate`（推定値）、`:error`（推定値 − 真値）。
L96 のように空間構造のあるモデル向け。
"""
function plot_hovmoller end

"""
    plot_summary(exp, results; skip=0)

手法ごとの平均 RMSE（とスプレッド）と計算時間の棒グラフ。
"""
function plot_summary end

"""
    plot_dashboard(exp, results; skip=0, vars=..., tspan=nothing)

時系列・誤差・相平面（または Hovmöller 図）・まとめを 1 枚にまとめた図。
"""
function plot_dashboard end

"""
    method_color(name)

手法名に対応する固定の色（図の間で色をそろえるため）。
"""
function method_color end

"""
    set_plot_language(lang)

作図関数のラベルの言語（`:en` または `:ja`）。既定は `:en`。
Plots の GR バックエンドの既定フォントには日本語の字形がないため、`:ja` は日本語フォントを
使えるバックエンドや設定のときに使う。
"""
function set_plot_language end
