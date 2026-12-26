# アトラクタの制約を使う手法の図（attractor_experiments.jl の結果から作る）
#
#   julia --project=scripts scripts/attractor_figures.jl          # PNG（既定）
#   FIG_FORMAT=pdf julia --project=scripts scripts/attractor_figures.jl
using DAMethods, DelimitedFiles, LinearAlgebra, Random, Statistics
ENV["GKSwstype"] = "100"
using Plots

const RES = joinpath(@__DIR__, "..", "results")
const FIG = joinpath(@__DIR__, "..", "figures")
const FMT = get(ENV, "FIG_FORMAT", "png")
inch(w, h) = (round(Int, 100w), round(Int, 100h))
default(fontfamily="sans-serif", titlefontsize=9, guidefontsize=9, legendfontsize=8, tickfontsize=7,
        titlelocation=:left, framestyle=:axes, grid=false, legend_foreground_color=nothing,
        legend_background_color=nothing, dpi=400, markerstrokewidth=0.5, linewidth=1.2)
savefig_fmt(p, name) = (path = joinpath(FIG, "$name.$FMT"); savefig(p, path); @info "saved $path")

# Okabe–Ito 系の配色（scripts/figures.jl と同じ系統）
const BLUE, ORANGE, GREEN, PURPLE, GRAY = colorant"#0072B2", colorant"#D55E00", colorant"#009E73", colorant"#785EF0", colorant"#7F7F7F"

function read_table(name)
    data, header = readdlm(joinpath(RES, "attractor_$name.csv"), ','; header=true)
    return Dict(String(h) => data[:, j] for (j, h) in enumerate(vec(header)))
end
rows_where(d; kw...) = [i for i in eachindex(first(values(d))) if all(((k, v),) -> d[String(k)][i] == v, pairs(kw))]
column(d, col; kw...) = Float64.(d[col][rows_where(d; kw...)])

"""シード平均 RMSE が最小のパラメータでの、シードごとの RMSE。どのパラメータでも発散するシードがあれば NaN。"""
function best(d, par; kw...)
    idx = rows_where(d; kw...)
    groups = [Float64[d["rmse"][i] for i in idx if d[par][i] == p] for p in unique(d[par][idx])]
    score(v) = any(isnan, v) ? Inf : mean(v)
    g = groups[argmin(score.(groups))]
    return isfinite(score(g)) ? g : fill(NaN, length(g))
end

# ------------------------------------------------------------------
# AUS：リヤプノフ指数と、必要な方向の数
# ------------------------------------------------------------------
function fig_aus()
    λ, a = read_table("lyapunov"), read_table("aus")
    l = column(λ, "exponent"; model="Lorenz-96")
    p1 = plot(; xlabel="index", ylabel="Lyapunov exponent", title="Lorenz-96 exponents", legend=:topright, ylims=(-5.2, 4))
    vspan!(p1, [0, 14.5]; color=:gray90, label="", lw=0)
    hline!(p1, [0]; color=:gray50, lw=0.8, label="")
    scatter!(p1, 1:14, l[1:14]; color=ORANGE, ms=3, markerstrokecolor=ORANGE, label="growing or neutral (14)")
    scatter!(p1, 15:40, l[15:40]; color=GRAY, ms=3, markerstrokecolor=GRAY, label="decaying (26)")
    plot!(p1; xlims=(0, 41))
    panels = Any[p1]
    ks = sort(unique(a["directions"][rows_where(a; model="Lorenz-96")]))
    for (name, lab) in (("EKF-AUS", "EKF-AUS: directions m"), ("ETKF", "ETKF: members − 1"))
        p = plot(; yscale=:log10, xlabel=lab, ylabel="RMSE / σₒ", title=name, legend=name == "ETKF" ? :topright : false,
                 ylims=(0.1, 1000), yticks=([0.1, 1, 10, 100, 1000], ["0.1", "1", "10", "100", "1000"]))
        vline!(p, [14]; color=:gray50, ls=:dash, lw=0.8, label="")
        for (σ, c, mk) in ((0.01, BLUE, :circle), (0.1, GREEN, :square), (1.0, ORANGE, :diamond))
            y = [mean(best(a, "inflation"; model="Lorenz-96", method=name, sigma_o=σ, directions=k)) / σ for k in ks]
            plot!(p, ks, y; color=c, marker=mk, ms=3, markerstrokecolor=c, label="σₒ = $σ")
        end
        push!(panels, p)
    end
    p = plot(panels...; layout=(1, 3), size=inch(7.2, 2.6), left_margin=3Plots.mm, bottom_margin=4Plots.mm)
    savefig_fmt(p, "fig_attractor_aus")
end

# ------------------------------------------------------------------
# 射影：標本の密度、解析値の射影、予測値の射影
# ------------------------------------------------------------------
function fig_projection()
    L, D, F = read_table("library"), read_table("projda"), read_table("projfc")
    p1 = plot(; xscale=:log10, yscale=:log10, xlabel="number of library states", ylabel="distance / spread of attractor",
              title="Distance to nearest library state", legend=:bottomleft, ylims=(3e-3, 2),
              yticks=([0.01, 0.1, 1], ["0.01", "0.1", "1"]))
    ns = sort(unique(L["nsamples"]))
    for (m, c, mk) in (("Lorenz-63", BLUE, :circle), ("Lorenz-96", ORANGE, :diamond))
        plot!(p1, ns, [mean(column(L, "distance"; model=m, nsamples=n)) for n in ns]; color=c, marker=mk, ms=3.5,
              markerstrokecolor=c, label=m)
    end
    conds = ["base", "x only", "interval 24", "sigma 4"]
    p2 = plot(; yscale=:log10, ylabel="best-tuned RMSE", title="Projecting analyses (Lorenz-63)", legend=:topleft,
              xticks=(1:4, ["base", "x only", "interval 24", "σₒ = 4"]), xlims=(0.5, 4.5), ylims=(0.18, 6),
              yticks=([0.2, 0.5, 1, 2], ["0.2", "0.5", "1", "2"]))
    for (name, c, dx) in (("3D-Var", ORANGE, -0.17), ("ETKF", GREEN, 0.17))
        for (tol, fill, lab, ddx) in ((-1.0, c, name, -0.07), (0.0, :white, "$name + projection", 0.07))
            r = [best(D, "param"; condition=cd, method=name, tol) for cd in conds]
            scatter!(p2, (1:4) .+ dx .+ ddx, mean.(r); yerror=std.(r), color=fill, markerstrokecolor=c, markerstrokewidth=1.2,
                     ms=4, label=lab)
        end
    end
    methods = ["VAR", "Analog", "NVAR", "RC", "MLP"]
    panels = Any[p1, p2]
    for (col, yl, tt) in (("valid_lyapunov", "valid time (Lyapunov times)", "Forecast range (10k training steps)"),
                          ("off_attractor", "forecasts off the attractor (%)", "After 20–30 time units (1k training steps)"))
        n, sc = col == "valid_lyapunov" ? (10000, 1) : (1000, 100)
        p = plot(; ylabel=yl, title=tt, legend=col == "valid_lyapunov" ? :topleft : false, xticks=(1:5, methods), xlims=(0.5, 5.5),
                 ylims=col == "valid_lyapunov" ? (-0.3, 14) : (-5, 60))
        for (tol, c, mk, lab, dx) in ((-1.0, GRAY, :circle, "no projection", -0.2), (0.0, PURPLE, :diamond, "project every step", 0.0),
                                      (1.0, BLUE, :square, "only if farther than 1", 0.2))
            r = [sc .* column(F, col; method=m, ntrain=n, tol) for m in methods]
            scatter!(p, (1:5) .+ dx, mean.(r); yerror=std.(r), color=c, marker=mk, ms=4, markerstrokecolor=c, label=lab)
        end
        push!(panels, p)
    end
    p = plot(panels...; layout=(2, 2), size=inch(7.2, 5.2), left_margin=3Plots.mm, bottom_margin=3Plots.mm)
    savefig_fmt(p, "fig_attractor_projection")
end

# ------------------------------------------------------------------
# オートエンコーダ：復元誤差と、低次元の座標の中での同化
# ------------------------------------------------------------------
function fig_autoencoder()
    R, D = read_table("recon"), read_table("latent")
    m = Lorenz63()
    X = trajectory(m, spinup_state(m), 60000)[:, 1:3:end]
    ae = train_autoencoder(Autoencoder(latent=2), X)
    Xt = trajectory(m, forecast(m, [2.0, 1.0, 20.0], 1500), 6000)
    k = 1:3:size(Xt, 2)
    pca = train_autoencoder(Autoencoder(latent=2, hidden=()), X)
    p1 = plot(; xlabel="x", ylabel="z", title="Lorenz-63 rebuilt from 2 numbers", legend=:bottomright, ylims=(-12, 50))
    for (Y, c, lab) in ((Xt, :gray75, "truth"), (reconstruct(pca, Xt), ORANGE, "PCA"), (reconstruct(ae, Xt), BLUE, "autoencoder"))
        scatter!(p1, Y[1, k], Y[3, k]; color=c, ms=lab == "truth" ? 2.5 : 1, markerstrokewidth=0, label=lab)
    end
    p2 = plot(; xlabel="latent dimension", ylabel="reconstruction RMSE / std. dev.", title="Lorenz-96: no sharp drop near 27",
              legend=:topright, ylims=(0, 0.75))
    vline!(p2, [27.05]; color=:gray50, ls=:dash, lw=0.8, label="attractor dimension")
    ds = sort(unique(R["latent"][rows_where(R; model="Lorenz-96")]))
    for (kind, c, mk) in (("PCA", ORANGE, :diamond), ("Autoencoder", BLUE, :circle))
        y = [mean(column(R, "rmse"; model="Lorenz-96", kind, latent=d) ./ column(R, "sd"; model="Lorenz-96", kind, latent=d)) for d in ds]
        plot!(p2, ds, y; color=c, marker=mk, ms=3.5, markerstrokecolor=c, label=kind)
    end
    panels = Any[p1, p2]
    for (model, names, σo) in (("Lorenz-63", ["ETKF", "PCA d=2", "AE d=2", "AE d=3", "AE d=3 + RC"], sqrt(2.0)),
                               ("Lorenz-96", ["ETKF", "AE d=28", "AE d=36"], 1.0))
        p = plot(; yscale=:log10, ylabel="best-tuned RMSE", title="$model: ETKF in latent space", legend=:topright,
                 xticks=(1:length(names), names), xrotation=20, xlims=(0.5, length(names) + 0.5), ylims=(0.1, 12),
                 yticks=([0.1, 0.2, 0.5, 1, 2, 5, 10], ["0.1", "0.2", "0.5", "1", "2", "5", "10"]))
        hline!(p, [σo]; color=:gray50, ls=:dash, lw=0.8, label="observation error σₒ")
        for (j, name) in enumerate(names)
            r = best(D, "inflation"; model, method=name)
            c = name == "ETKF" ? GREEN : startswith(name, "PCA") ? ORANGE : BLUE
            scatter!(p, j .+ 0.08 .* range(-1, 1; length=length(r)), r; color=c, ms=3, markerstrokecolor=c, alpha=0.7, label="")
            plot!(p, [j - 0.25, j + 0.25], fill(mean(r), 2); color=:black, lw=1.5, label="")
        end
        push!(panels, p)
    end
    p = plot(panels...; layout=(2, 2), size=inch(7.2, 5.4), left_margin=3Plots.mm, bottom_margin=3Plots.mm)
    savefig_fmt(p, "fig_attractor_autoencoder")
end

const FIGS = Dict("aus" => fig_aus, "projection" => fig_projection, "autoencoder" => fig_autoencoder)
foreach(n -> FIGS[n](), isempty(ARGS) ? ["aus", "projection", "autoencoder"] : ARGS)
