# Plots.jl による作図関数
#
# `using DAMethods, Plots` としたときだけ読み込まれる拡張モジュール。
# どのモデル（Lorenz63, Lorenz96, …）・どの手法の結果にも同じ関数で使える。
module DAMethodsPlotsExt

using DAMethods
using DAMethods: TwinExperiment, DAResult, observed_vars, obs_times, model_times,
                 summary_table, var_names, model_name, model_params, state_dim, rmse
using Plots
using Statistics

# 手法ごとの固定色（Okabe–Ito パレットを基本にした色覚に配慮した配色）
const METHOD_COLORS = Dict(
    "FreeRun" => RGB(0.55, 0.55, 0.55),
    "3D-Var"  => RGB(0.90, 0.62, 0.00),
    "4D-Var"  => RGB(0.84, 0.37, 0.00),
    "EKF"     => RGB(0.00, 0.45, 0.70),
    "EnKF-PO" => RGB(0.34, 0.71, 0.91),
    "ETKF"    => RGB(0.00, 0.62, 0.45),
    "LETKF"   => RGB(0.47, 0.75, 0.25),
    "PF"      => RGB(0.80, 0.47, 0.65),
    # 追加した手法（Paul Tol の muted パレットから）
    "IEnKF"        => RGB(0.07, 0.47, 0.20),   # #117733
    "EnKF-N"       => RGB(0.20, 0.13, 0.53),   # #332288
    "Hybrid-EnVar" => RGB(0.53, 0.13, 0.33),   # #882255
    "LPF"          => RGB(0.60, 0.60, 0.20),   # #999933
    "RC-obs"       => RGB(0.47, 0.37, 0.94),   # #785EF0
    "LETKF+1"      => RGB(0.76, 0.09, 0.36),   # #C2185B
    "EnKS"         => RGB(0.27, 0.67, 0.60),   # #44AA99
    "IEnKS"        => RGB(0.04, 0.24, 0.12),   # #0B3D1E
    "EAKF"         => RGB(0.40, 0.60, 0.80),   # #6699CC
    "RHF"          => RGB(0.80, 0.20, 0.07),   # #CC3311
    "Weak 4D-Var"  => RGB(0.55, 0.32, 0.04),   # #8C510A
    "4DEnVar"      => RGB(0.67, 0.27, 0.60),   # #AA4499
)
const EXTRA_COLORS = [RGB(0.35, 0.20, 0.60), RGB(0.60, 0.35, 0.15), RGB(0.15, 0.15, 0.45)]
# ラベルの言語。GR バックエンドの既定フォントには日本語の字形がないので英語を既定にする。
# 日本語フォントの使える環境（例：PythonPlot / PGFPlotsX バックエンド）では
# `DAMethods.set_plot_language(:ja)` で日本語ラベルにできる。
const LABELS = Dict(
    :en => Dict(:truth => "truth", :obs => "obs", :time => "time", :sigma_o => "obs error σo",
                :rmse => "RMSE", :mean_rmse => "mean RMSE", :mean_spread => "mean spread",
                :cost => "wall time [s]", :accuracy => "accuracy", :costtitle => "cost",
                :var_index => "variable index", :truth_t => "truth", :est_t => "estimate",
                :err_t => "error (estimate − truth)"),
    :ja => Dict(:truth => "真値", :obs => "観測", :time => "時間", :sigma_o => "観測誤差 σo",
                :rmse => "RMSE", :mean_rmse => "平均 RMSE", :mean_spread => "平均スプレッド",
                :cost => "計算時間 [s]", :accuracy => "精度", :costtitle => "計算コスト",
                :var_index => "変数番号", :truth_t => "真値", :est_t => "推定値",
                :err_t => "誤差 推定値−真値"),
)
const LANG = Ref(:en)
L(k) = LABELS[LANG[]][k]
DAMethods.set_plot_language(lang::Symbol) =
    (haskey(LABELS, lang) || throw(ArgumentError("lang は :en か :ja")); LANG[] = lang)

const TRUTH_COLOR = RGB(0.1, 0.1, 0.1)
const OBS_COLOR = RGB(0.85, 0.10, 0.10)

DAMethods.method_color(name::AbstractString) =
    get(METHOD_COLORS, name, EXTRA_COLORS[mod1(hash(name) % 3 + 1, 3)])

_title(exp) = string(model_name(exp.model), "  ",
                     join(("$k=$(v isa Integer ? v : round(v; sigdigits=3))" for (k, v) in pairs(model_params(exp.model))), ", "))

_results(r::DAResult) = [r]
_results(rs) = collect(rs)

"""時間範囲 tspan（モデル時間）に含まれるステップ番号（1 始まりの列番号）。"""
function _steprange(exp, tspan)
    t = model_times(exp)
    tspan === nothing && return 1:length(t)
    return findall(x -> tspan[1] <= x <= tspan[2], t)
end

function DAMethods.plot_timeseries(exp::TwinExperiment, results=DAResult[];
                                   vars=1:min(3, state_dim(exp.model)), tspan=nothing,
                                   obs::Bool=true, size=(900, 220 * length(vars)), kwargs...)
    rs = _results(results)
    t = model_times(exp)
    idx = _steprange(exp, tspan)
    names = var_names(exp.model)
    ovars = observed_vars(exp)
    to = obs_times(exp)
    oidx = findall(x -> t[first(idx)] <= x <= t[last(idx)], to)
    panels = map(enumerate(vars)) do (k, v)
        p = plot(t[idx], exp.xt[v, idx]; color=TRUTH_COLOR, lw=2, label=k == 1 ? L(:truth) : "",
                 ylabel=names[v], legend=k == 1 ? :outertopright : false)
        for r in rs
            plot!(p, t[idx], r.xa[v, idx]; color=DAMethods.method_color(r.method), lw=1.3,
                  label=k == 1 ? r.method : "")
        end
        j = findfirst(==(v), ovars)
        # 非線形な観測は状態変数と単位が違うので、重ねて描かない
        if obs && j !== nothing && !isempty(oidx) && exp.obs isa DAMethods.LinearObs
            scatter!(p, to[oidx], exp.yo[j, oidx]; color=OBS_COLOR, ms=2.5, msw=0,
                     label=k == 1 ? L(:obs) : "")
        end
        p
    end
    xlabel!(panels[end], L(:time))
    plot(panels...; layout=(length(vars), 1), size, plot_title=_title(exp),
         plot_titlefontsize=10, left_margin=4Plots.mm, kwargs...)
end

_movmean(x, w) = w <= 1 ? x : [mean(@view x[max(1, i - w + 1):i]) for i in eachindex(x)]

function DAMethods.plot_error(exp::TwinExperiment, results; spread::Bool=true, logscale::Bool=false,
                              window::Integer=1, tspan=nothing, size=(900, 320), kwargs...)
    rs = _results(results)
    t = model_times(exp)
    idx = _steprange(exp, tspan)
    p = plot(; xlabel=L(:time), ylabel=L(:rmse), size, legend=:outertopright,
             yscale=logscale ? :log10 : :identity, title=_title(exp), titlefontsize=10, kwargs...)
    σo = sqrt(mean(diag_(exp.obs.R)))
    hline!(p, [σo]; color=OBS_COLOR, ls=:dot, label=L(:sigma_o))
    for r in rs
        c = DAMethods.method_color(r.method)
        e = _movmean(rmse(r.xa, exp.xt), window)
        plot!(p, t[idx], e[idx]; color=c, lw=1.4, label=r.method)
        if spread && !isempty(r.spread) && all(isfinite, r.spread)
            plot!(p, t[idx], _movmean(r.spread, window)[idx]; color=c, ls=:dash, lw=1, label="")
        end
    end
    p
end
diag_(A) = [A[i, i] for i in 1:minimum(size(A))]

function DAMethods.plot_phase(exp::TwinExperiment, results=DAResult[]; vars=(1, 3), tspan=nothing,
                              size=(450, 420), kwargs...)
    rs = _results(results)
    idx = _steprange(exp, tspan)
    names = var_names(exp.model)
    i, j = vars
    p = plot(exp.xt[i, idx], exp.xt[j, idx]; color=TRUTH_COLOR, lw=1.5, label=L(:truth),
             xlabel=names[i], ylabel=names[j], size, aspect_ratio=:auto, kwargs...)
    for r in rs
        plot!(p, r.xa[i, idx], r.xa[j, idx]; color=DAMethods.method_color(r.method), lw=1,
              alpha=0.8, label=r.method)
    end
    p
end

function DAMethods.plot_hovmoller(exp::TwinExperiment, result::Union{Nothing,DAResult}=nothing;
                                  kind::Symbol=:error, tspan=nothing, clim=nothing,
                                  size=(800, 320), kwargs...)
    t = model_times(exp)
    idx = _steprange(exp, tspan)
    nx = state_dim(exp.model)
    Z, ttl, cmap = if kind === :truth || result === nothing
        exp.xt[:, idx], L(:truth_t), :viridis
    elseif kind === :estimate
        result.xa[:, idx], "$(L(:est_t)) ($(result.method))", :viridis
    elseif kind === :error
        result.xa[:, idx] .- exp.xt[:, idx], "$(L(:err_t)) ($(result.method))", :balance
    else
        throw(ArgumentError("kind は :truth, :estimate, :error のいずれか"))
    end
    if clim === nothing && kind === :error
        a = maximum(abs, Z); clim = (-a, a)
    end
    heatmap(t[idx], 1:nx, Z; xlabel=L(:time), ylabel=L(:var_index), title=ttl, titlefontsize=10,
            c=cmap, clims=something(clim, :auto), size, kwargs...)
end

function DAMethods.plot_summary(exp::TwinExperiment, results; skip::Integer=0, size=(900, 300), kwargs...)
    tab = summary_table(exp, _results(results); skip)
    names = [r.method for r in tab]
    cols = permutedims(DAMethods.method_color.(names))
    x = 1:length(tab)
    p1 = bar(x, [r.rmse for r in tab]; color=vec(cols), label="", ylabel=L(:mean_rmse),
             xticks=(x, names), xrotation=30, title=L(:accuracy), titlefontsize=10)
    sp = [r.spread for r in tab]
    any(isfinite, sp) && scatter!(p1, x, sp; color=:black, marker=:diamond, ms=5, label=L(:mean_spread))
    hline!(p1, [sqrt(mean(diag_(exp.obs.R)))]; color=OBS_COLOR, ls=:dot, label="σo")
    p2 = bar(x, [r.time for r in tab]; color=vec(cols), label="", ylabel=L(:cost),
             xticks=(x, names), xrotation=30, yscale=:log10, title=L(:costtitle), titlefontsize=10)
    plot(p1, p2; layout=(1, 2), size, bottom_margin=6Plots.mm, left_margin=4Plots.mm, kwargs...)
end

function DAMethods.plot_dashboard(exp::TwinExperiment, results; skip::Integer=0,
                                  vars=1:min(3, state_dim(exp.model)), tspan=nothing,
                                  size=(1100, 1000), kwargs...)
    rs = _results(results)
    nx = state_dim(exp.model)
    p_ts = DAMethods.plot_timeseries(exp, rs; vars=first(vars, 2), tspan)
    p_err = DAMethods.plot_error(exp, rs; tspan, window=5, title="")
    best = rs[argmin([DAMethods.mean_rmse(r, exp; skip) for r in rs])]
    p_3 = nx <= 3 ? DAMethods.plot_phase(exp, rs; tspan) :
          DAMethods.plot_hovmoller(exp, best; kind=:error, tspan)
    p_sum = DAMethods.plot_summary(exp, rs; skip)
    plot(p_ts, p_err, p_3, p_sum; layout=@layout([a{0.38h}; b{0.2h}; c{0.22h}; d]), size, kwargs...)
end

end
