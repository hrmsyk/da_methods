# results/*.csv から図を作り、figures/ に保存する。
#
#   julia --project=scripts scripts/figures.jl          # PNG（既定）
#   FIG_FORMAT=pdf julia --project=scripts scripts/figures.jl   # PDF（論文用のベクター形式）
#
# 図の幅は論文の 2 段組全幅（7.2 in）または 1 段幅（3.5 in）に合わせ、
# 最小の文字が印刷時に 7 pt 以上になるようにしている。
include(joinpath(@__DIR__, "common.jl"))
ENV["GKSwstype"] = "100"
using Plots

const RES = joinpath(@__DIR__, "..", "results")
const FIG = joinpath(@__DIR__, "..", "figures")
const FMT = get(ENV, "FIG_FORMAT", "png")
mkpath(FIG)

# 手法ごとの色（Okabe–Ito 系の配色、色覚多様性に配慮）と記号。全図で共通。
const METHOD_COLORS = Dict(
    "3D-Var" => colorant"#E69F00", "4D-Var" => colorant"#D55E00", "EKF" => colorant"#0072B2",
    "EnKF-PO" => colorant"#56B4E9", "ETKF" => colorant"#009E73", "LETKF" => colorant"#78BF40",
    "PF" => colorant"#CC79A7",
    # 追加した手法（Paul Tol の muted パレットから）
    "IEnKF" => colorant"#117733", "EnKF-N" => colorant"#332288", "Hybrid-EnVar" => colorant"#882255",
    "LPF" => colorant"#999933", "RC-obs" => colorant"#785EF0")
const METHOD_MARKERS = Dict(
    "3D-Var" => :circle, "4D-Var" => :diamond, "EKF" => :utriangle, "EnKF-PO" => :square,
    "ETKF" => :pentagon, "LETKF" => :dtriangle, "PF" => :star5,
    "IEnKF" => :hexagon, "EnKF-N" => :rtriangle, "Hybrid-EnVar" => :ltriangle, "LPF" => :star4, "RC-obs" => :hexagon)

# 1 in = 100 px として size を指定し、dpi で解像度を決める
inch(w, h) = (round(Int, 100w), round(Int, 100h))
default(fontfamily="sans-serif", titlefontsize=9, guidefontsize=9, legendfontsize=8,
        tickfontsize=7, titlelocation=:left, framestyle=:axes, grid=false,
        legend_foreground_color=nothing, legend_background_color=nothing, dpi=400,
        markerstrokewidth=0.5, linewidth=1.2)

savefig_fmt(p, name) = (path = joinpath(FIG, "$name.$FMT"); savefig(p, path); @info "saved $path"; path)

"""
    best_summary(d) -> Dict((value, method) => (param, mean, sd, spread_mean, time_mean, rmse_vec))

各設定・手法について、シード平均 RMSE が最小のパラメータの統計量。
"""
function best_summary(d)
    out = Dict{Any,Any}()
    groups = Dict{Any,Vector{Int}}()
    for i in eachindex(d["method"])
        push!(get!(groups, (d["value"][i], d["method"][i], d["param"][i]), Int[]), i)
    end
    for ((v, name, par), idx) in groups
        r = Float64.(d["rmse"][idx])
        sc = any(isnan, r) ? Inf : mean(r)
        key = (v, name)
        if !haskey(out, key) || sc < out[key][2]
            out[key] = (par, sc, any(isnan, r) ? NaN : std(r), mean(Float64.(d["spread"][idx])),
                        mean(Float64.(d["time"][idx])), r)
        end
    end
    return out
end

methods_in(s) = [n for n in METHOD_ORDER if any(k -> k[2] == n, keys(s))]

"""LETKF の最良値がすべての設定で ETKF と一致するか（L63 では局所化半径 ∞ が最良になる）。"""
letkf_equals_etkf(s) = all(k -> k[2] != "LETKF" || (haskey(s, (k[1], "ETKF")) &&
                                 isapprox(s[k][2], s[(k[1], "ETKF")][2]; rtol=1e-6)), keys(s))

"""図に描く手法と凡例名。LETKF が ETKF と一致するときは 1 本にまとめる。"""
function plotted_methods(s, names)
    if letkf_equals_etkf(s) && "LETKF" in names && "ETKF" in names
        return [(n, n == "ETKF" ? "ETKF = LETKF" : n) for n in names if n != "LETKF"]
    end
    return [(n, n) for n in names]
end

# 図 1 は講義向けなので、もとの 7 手法だけを描く（11 本では見分けにくい）
const ORIGINAL_METHODS = [n for n in METHOD_ORDER if !(n in NEW_METHODS)]

# ------------------------------------------------------------------
# 図 1：時系列（講義向け）
# ------------------------------------------------------------------
function fig_timeseries(base)
    e = twin(1)
    picks = ["3D-Var", "4D-Var", "ETKF", "PF"]
    t = (0:e.nsteps) .* MODEL.dt
    win = findall(x -> 20 <= x <= 28, t)
    p1 = plot(t[win], e.xt[1, win]; color=:gray55, lw=2.5, label="truth",
              ylabel="x", title="Analyses track the truth between observations (seed 1)")
    ow = findall(s -> 20 <= s * MODEL.dt <= 28, e.obs_steps)
    scatter!(p1, e.obs_steps[ow] .* MODEL.dt, e.yo[1, ow]; color=:white, markerstrokecolor=:black,
             ms=3, label="observation")
    res = Dict{String,Any}()
    for name in ORIGINAL_METHODS
        par = base[(0, name)][1]
        meth = Dict(method_grid(name))[par]
        res[name] = assimilate(meth, e; rng=Xoshiro(1001))
    end
    for name in picks
        plot!(p1, t[win], res[name].xa[1, win]; color=METHOD_COLORS[name], lw=1, label=name)
    end
    plot!(p1; legend=:outerright, xlabel="time (model time units)")

    # 1 時間単位の移動平均した RMSE
    k = round(Int, 1 / MODEL.dt)
    movavg(v) = [mean(v[max(1, i - k + 1):i]) for i in eachindex(v)]
    p2 = plot(; yscale=:log10, ylabel="RMSE (1-unit moving mean)", xlabel="time (model time units)",
              title="Error stays below observation error after spin-up", legend=:outerright)
    for name in ORIGINAL_METHODS
        plot!(p2, t[k:end], movavg(rmse(res[name].xa, e.xt))[k:end]; color=METHOD_COLORS[name],
              lw=0.8, label=name)
    end
    hline!(p2, [BASE.σo]; color=:gray40, ls=:dash, lw=0.8, label="obs. error σₒ")
    plot!(p2; yticks=([0.03, 0.1, 0.3, 1, 3, 10], ["0.03", "0.1", "0.3", "1", "3", "10"]), ylims=(0.03, 20))
    p = plot(p1, p2; layout=(2, 1), size=inch(7.2, 5.0), left_margin=3Plots.mm, bottom_margin=2Plots.mm)
    savefig_fmt(p, "fig1_timeseries")
end

# ------------------------------------------------------------------
# 図 2：基準設定での RMSE とスプレッド
# ------------------------------------------------------------------
function fig_base(base)
    names = methods_in(base)
    p = plot(; size=inch(7.2, 2.8), ylabel="time-mean RMSE", legend=:topright,
             title="Flow-dependent methods beat 3D-Var; IEnKF is the most accurate",
             xticks=(1:length(names), names), xrotation=35, xlims=(0.4, length(names) + 0.6))
    for (j, name) in enumerate(names)
        par, m, sd, sp, _, r = base[(0, name)]
        x = j .+ 0.08 .* (range(-1, 1; length=length(r)))
        scatter!(p, x, r; color=METHOD_COLORS[name], marker=METHOD_MARKERS[name], ms=3,
                 markerstrokecolor=METHOD_COLORS[name], alpha=0.6, label="")
        plot!(p, [j - 0.25, j + 0.25], [m, m]; color=:black, lw=1.5, label="")
        isnan(sp) || scatter!(p, [j + 0.32], [sp]; color=:white, markerstrokecolor=:black,
                              marker=:circle, ms=3, label="")
    end
    # 凡例用のダミー
    plot!(p, [NaN], [NaN]; color=:black, lw=1.5, label="mean of 5 seeds")
    scatter!(p, [NaN], [NaN]; color=:white, markerstrokecolor=:black, ms=3, label="ensemble spread")
    plot!(p; ylims=(0, 0.85), bottom_margin=2Plots.mm)
    savefig_fmt(p, "fig2_base_rmse")
end

# ------------------------------------------------------------------
# 図 3：観測条件への感度
# ------------------------------------------------------------------
function sens_panel(s, xs; xlabel, title, xticks=nothing, legend=false, xscale=:identity)
    p = plot(; xlabel, title, legend, yscale=:log10, xscale)
    for (name, lab) in plotted_methods(s, METHOD_ORDER)
        ys = [get(s, (x, name), (nothing, NaN))[2] for x in xs]
        all(isnan, ys) && continue
        xpos = xticks === nothing ? xs : 1:length(xs)
        plot!(p, xpos, replace(ys, Inf => NaN); color=METHOD_COLORS[name], marker=METHOD_MARKERS[name],
              ms=3.5, markerstrokecolor=METHOD_COLORS[name], label=lab)
    end
    xticks === nothing || plot!(p; xticks=(1:length(xs), xticks), xlims=(0.7, length(xs) + 0.3))
    return p
end

const LOGTICKS = ([0.05, 0.1, 0.2, 0.5, 1, 2, 5], ["0.05", "0.1", "0.2", "0.5", "1", "2", "5"])

function fig_sensitivity(si, ss, sp)
    p1 = sens_panel(si, [4, 8, 16, 24]; xlabel="observation interval (steps of 0.01)",
                    title="Sparser observations")
    plot!(p1; ylabel="best-tuned RMSE", xticks=[4, 8, 16, 24])
    sig = sort(unique(k[1] for k in keys(ss)))
    p2 = sens_panel(ss, sig; xlabel="observation error σₒ", title="Noisier observations",
                    xscale=:log10)
    plot!(p2; xticks=(sig, [@sprintf("%.2g", v) for v in sig]))
    p3 = sens_panel(sp, ["xyz", "xz", "x"]; xlabel="observed variables", title="Fewer observed variables",
                    xticks=["x, y, z", "x, z", "x only"], legend=:outerright)
    for q in (p1, p2, p3)
        plot!(q; yticks=LOGTICKS, ylims=(0.05, 8))
    end
    p = plot(p1, p2, p3; layout=grid(1, 3; widths=[0.29, 0.29, 0.42]), size=inch(7.2, 2.6),
             left_margin=3Plots.mm, bottom_margin=4Plots.mm)
    savefig_fmt(p, "fig3_sensitivity")
end

# ------------------------------------------------------------------
# 図 4：アンサンブル数と 4D-Var の同化窓
# ------------------------------------------------------------------
function fig_ensemble_window(se, sw)
    ms = sort(unique(k[1] for k in keys(se)))
    p1 = plot(; xscale=:log10, yscale=:log10, xlabel="ensemble members / particles",
              ylabel="best-tuned RMSE", title="PF overtakes EnKF beyond ~300 particles", legend=:topright)
    for (name, lab) in plotted_methods(se, ["EnKF-PO", "ETKF", "LETKF", "IEnKF", "EnKF-N", "Hybrid-EnVar", "PF"])
        xs = [x for x in ms if haskey(se, (x, name))]
        ys = [se[(x, name)][2] for x in xs]
        plot!(p1, xs, replace(ys, Inf => NaN); color=METHOD_COLORS[name], marker=METHOD_MARKERS[name], ms=3.5,
              markerstrokecolor=METHOD_COLORS[name], label=lab)
    end
    plot!(p1; xticks=([3, 10, 30, 100, 300, 1000], ["3", "10", "30", "100", "300", "1k"]),
          yticks=([0.2, 0.5, 1, 2], ["0.2", "0.5", "1", "2"]), ylims=(0.15, 3))
    ws = sort(unique(k[1] for k in keys(sw)))
    ys = [sw[(w, "4D-Var")][2] for w in ws]
    sds = [sw[(w, "4D-Var")][3] for w in ws]
    p2 = plot(ws .* BASE.obs_interval .* MODEL.dt, ys; yerror=sds, color=METHOD_COLORS["4D-Var"],
              marker=METHOD_MARKERS["4D-Var"], ms=3.5, markerstrokecolor=METHOD_COLORS["4D-Var"],
              label="4D-Var", xlabel="assimilation window (model time units)", ylabel="best-tuned RMSE",
              title="Longer windows improve 4D-Var", legend=false)
    plot!(p2; ylims=(0, maximum(ys .+ sds) * 1.15))
    p = plot(p1, p2; layout=(1, 2), size=inch(7.2, 2.6), left_margin=3Plots.mm, bottom_margin=4Plots.mm)
    savefig_fmt(p, "fig4_ensemble_window")
end

# ------------------------------------------------------------------
# 図 5：計算コストと精度
# ------------------------------------------------------------------
# 文字の位置（時間の倍率, RMSE のずらし幅, 揃え）。点が近い手法の文字が重ならないようにする
const COST_LABEL_POS = Dict("4D-Var" => (0.8, 0.0, :right), "EnKF-PO" => (0.8, 0.0, :right),
                            "ETKF" => (1.0, -0.09, :center), "LETKF" => (1.3, 0.0, :left),
                            "EnKF-N" => (1.3, 0.05, :left), "IEnKF" => (1.3, -0.04, :left))
# 淡い色の文字は濃くして読みやすくする
label_color(name::AbstractString) = get(Dict("3D-Var" => colorant"#9A6A00", "LETKF" => colorant"#3F7A16",
                                             "EnKF-PO" => colorant"#2B7FB0", "PF" => colorant"#A8487F"),
                                        name, METHOD_COLORS[name])

function fig_cost(sc)
    names = methods_in(sc)
    p = plot(; xscale=:log10, xlabel="wall time for 5000 steps (s, 1 thread)", ylabel="time-mean RMSE",
             title="Accuracy versus cost", legend=false, size=inch(3.5, 2.8))
    for name in names
        _, m, sd, _, tm, _ = sc[(0, name)]
        scatter!(p, [tm], [m]; yerror=[sd], color=METHOD_COLORS[name], marker=METHOD_MARKERS[name],
                 ms=4.5, markerstrokecolor=METHOD_COLORS[name])
        fx, dy, al = get(COST_LABEL_POS, name, (1.25, 0.0, :left))
        annotate!(p, tm * fx, m + dy, text(name, 8, al, label_color(name)))
    end
    ts = [sc[(0, n)][5] for n in names]
    plot!(p; xlims=(minimum(ts) / 2, maximum(ts) * 6), ylims=(0, 0.85),
          xticks=([0.01, 0.03, 0.1, 0.3, 1], ["0.01", "0.03", "0.1", "0.3", "1"]))
    savefig_fmt(p, "fig5_cost")
end

# ------------------------------------------------------------------
# 図 6：Lorenz-96（40 変数）での比較
# ------------------------------------------------------------------
function fig_l96(s)
    names = methods_in(s)
    p = plot(; size=inch(7.2, 2.8), ylabel="time-mean RMSE", legend=:bottomleft, yscale=:log10,
             title="Lorenz-96 (40 variables, m = 10): global ensemble filters diverge without localization",
             xticks=(1:length(names), names), xrotation=35, xlims=(0.4, length(names) + 0.6))
    for (j, name) in enumerate(names)
        par, m, sd, sp, _, r = s[(0, name)]
        rr = replace(r, NaN => 20.0)
        x = j .+ 0.08 .* (range(-1, 1; length=length(rr)))
        scatter!(p, x, rr; color=METHOD_COLORS[name], marker=METHOD_MARKERS[name], ms=3,
                 markerstrokecolor=METHOD_COLORS[name], alpha=0.6, label="")
        isfinite(m) && plot!(p, [j - 0.25, j + 0.25], [m, m]; color=:black, lw=1.5, label="")
    end
    hline!(p, [1.0]; color=:gray, ls=:dash, lw=1, label="observation error σₒ = 1")
    plot!(p, [NaN], [NaN]; color=:black, lw=1.5, label="mean of 5 seeds")
    plot!(p; yticks=([0.05, 0.1, 0.2, 0.5, 1, 2, 5], ["0.05", "0.1", "0.2", "0.5", "1", "2", "5"]), ylims=(0.05, 8),
          bottom_margin=4Plots.mm, left_margin=3Plots.mm)
    savefig_fmt(p, "fig6_l96")
end

# ------------------------------------------------------------------
# 図 7・8：データから学習する予測手法（forecast_experiments.jl の結果）
# ------------------------------------------------------------------
const FORECAST_ORDER = ["AR", "VAR", "Analog", "NVAR", "RC", "MLP", "LSTM"]
const FORECAST_COLORS = Dict("AR" => colorant"#56B4E9", "VAR" => colorant"#0072B2", "Analog" => colorant"#E69F00",
                             "NVAR" => colorant"#009E73", "RC" => colorant"#785EF0", "MLP" => colorant"#CC79A7",
                             "LSTM" => colorant"#D55E00")
const FORECAST_MARKERS = Dict("AR" => :circle, "VAR" => :square, "Analog" => :diamond, "NVAR" => :pentagon,
                              "RC" => :hexagon, "MLP" => :utriangle, "LSTM" => :dtriangle)

function read_table(name)
    data, header = readdlm(joinpath(RES, "$name.csv"), ','; header=true)
    return Dict(String(h) => data[:, j] for (j, h) in enumerate(vec(header)))
end
rows_where(d; kw...) = [i for i in eachindex(d["method"]) if all(((k, v),) -> d[String(k)][i] == v, pairs(kw))]

function fig_forecast()
    panels = Any[]
    for (case, lab, ymin) in (("l63", "Lorenz-63", 1e-4), ("l96", "Lorenz-96", 1e-2))
        c, v = read_table("forecast_curve_$case"), read_table("forecast_valid_$case")
        p = plot(; yscale=:log10, xlabel="lead time (model time units)", ylabel="forecast RMSE",
                 title="$lab: error growth", legend=false, ylims=(ymin, 20))
        curve(m, n) = (ls = sort(unique(c["lead"][rows_where(c; method=m, ntrain=n)]));
                       (ls, [exp(mean(log.(max.(Float64.(c["rmse"][rows_where(c; method=m, ntrain=n, lead=l)]), 1e-12)))) for l in ls]))
        for (m, st, w) in (("Climatology", :dash, 0.8), ("Persistence", :dot, 1.2))
            ls, y = curve(m, 0)
            plot!(p, ls[2:end], y[2:end]; color=:gray50, ls=st, lw=w, label="")
        end
        for m in FORECAST_ORDER
            ls, y = curve(m, 10000)
            keep = 2:something(findfirst(x -> !(x < 1e3), y), length(y) + 1)-1
            plot!(p, ls[keep], y[keep]; color=FORECAST_COLORS[m], lw=1.3, label="")
        end
        q = plot(; xscale=:log10, xlabel="training length (steps)", ylabel="valid time (Lyapunov times)",
                 title="$lab: forecast range vs data", legend=:outerright)
        ns = sort(unique(v["ntrain"]))
        for m in FORECAST_ORDER
            ys = [Float64.(v["valid_lyapunov"][rows_where(v; method=m, ntrain=n)]) for n in ns]
            plot!(q, ns, mean.(ys); yerror=std.(ys), color=FORECAST_COLORS[m], marker=FORECAST_MARKERS[m], ms=3.5,
                  markerstrokecolor=FORECAST_COLORS[m], label=m)
        end
        plot!(q; xticks=(ns, [n >= 1000 ? "$(n ÷ 1000)k" : "$n" for n in ns]), ylims=(0, :auto),
              xlims=(minimum(ns) / 1.3, maximum(ns) * 1.3))
        push!(panels, p, q)
    end
    p = plot(panels...; layout=grid(2, 2; widths=[0.45, 0.55]), size=inch(7.2, 5.4), left_margin=3Plots.mm, bottom_margin=3Plots.mm)
    savefig_fmt(p, "fig7_forecast")
end

"""手法・学習データの長さごとに、シード平均 RMSE が最小のインフレーションでの RMSE（シードごと）。"""
function best_da(d, method, n)
    score(ρ) = (v = Float64.(d["rmse"][rows_where(d; method, ntrain=n, inflation=ρ)]); any(isnan, v) ? Inf : mean(v))
    ρs = unique(d["inflation"])
    ρ = ρs[argmin(score.(ρs))]
    return Float64.(d["rmse"][rows_where(d; method, ntrain=n, inflation=ρ)]), ρ
end

function fig_forecast_da()
    d = read_table("forecast_da_l63")
    p1 = plot(; xscale=:log10, yscale=:log10, xlabel="training length (steps)", ylabel="best-tuned RMSE",
              title="Lorenz-63: ETKF with learned models", legend=false)
    ns = sort(filter(>(0), unique(d["ntrain"])))
    hline!(p1, [mean(best_da(d, "True model", 0)[1])]; color=:gray30, lw=1.5)
    hline!(p1, [BASE.σo]; color=:gray50, ls=:dash, lw=0.8)
    for m in FORECAST_ORDER
        ys = [mean(best_da(d, m, n)[1]) for n in ns]
        plot!(p1, ns, ys; color=FORECAST_COLORS[m], marker=FORECAST_MARKERS[m], ms=3.5,
              markerstrokecolor=FORECAST_COLORS[m])
    end
    ticks = ([0.2, 0.3, 0.5, 1, 2], ["0.2", "0.3", "0.5", "1", "2"])
    plot!(p1; xticks=(ns, ["$(n ÷ 1000)k" for n in ns]), yticks=ticks, xlims=(minimum(ns) / 1.3, maximum(ns) * 1.3), ylims=(0.18, 3.5))
    d = read_table("forecast_da_l96")
    names = vcat("True model", FORECAST_ORDER)
    p2 = plot(; yscale=:log10, title="Lorenz-96: LETKF with learned models", legend=:topright, ylims=(0.18, 1.8),
              xticks=(1:length(names), names), xrotation=35, xlims=(0.4, length(names) + 0.6),
              yticks=(ticks[1][1:4], ticks[2][1:4]))
    hline!(p2, [1.0]; color=:gray50, ls=:dash, lw=0.8, label="obs. error σₒ")
    for (j, m) in enumerate(names)
        r, _ = best_da(d, m, m == "True model" ? 0 : 10000)
        col = get(FORECAST_COLORS, m, colorant"#4D4D4D")
        scatter!(p2, j .+ 0.08 .* range(-1, 1; length=length(r)), r; color=col, ms=3, markerstrokecolor=col,
                 marker=get(FORECAST_MARKERS, m, :circle), alpha=0.7, label="")
        plot!(p2, [j - 0.25, j + 0.25], fill(mean(r), 2); color=:black, lw=1.5, label="")
    end
    p = plot(p1, p2; layout=(1, 2), size=inch(7.2, 3.0), left_margin=3Plots.mm, bottom_margin=5Plots.mm)
    savefig_fmt(p, "fig8_forecast_da")
end

# ------------------------------------------------------------------
load(name) = best_summary(load_rows(joinpath(RES, "$name.csv")))
base = load("base")
fig_timeseries(base)
fig_base(base)
isfile(joinpath(RES, "interval.csv")) && fig_sensitivity(load("interval"), load("sigma"), load("partial"))
isfile(joinpath(RES, "window.csv")) && fig_ensemble_window(load("ensemble"), load("window"))
isfile(joinpath(RES, "cost.csv")) && fig_cost(load("cost"))
isfile(joinpath(RES, "l96.csv")) && fig_l96(load("l96"))
isfile(joinpath(RES, "forecast_valid_l96.csv")) && fig_forecast()
isfile(joinpath(RES, "forecast_da_l96.csv")) && fig_forecast_da()
