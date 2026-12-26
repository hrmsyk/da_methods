# 低周波と高周波に分けて学習する実験の図（band_experiments.jl の結果から作る）
#
#   julia --project=scripts scripts/band_figures.jl          # PNG（既定）
#   FIG_FORMAT=pdf julia --project=scripts scripts/band_figures.jl
using DelimitedFiles, Statistics
ENV["GKSwstype"] = "100"
using Plots

const RES = joinpath(@__DIR__, "..", "results")
const FIG = joinpath(@__DIR__, "..", "figures")
const FMT = get(ENV, "FIG_FORMAT", "png")
inch(w, h) = (round(Int, 100w), round(Int, 100h))
default(fontfamily="sans-serif", titlefontsize=10, guidefontsize=10, legendfontsize=9, tickfontsize=9,
        titlelocation=:left, framestyle=:axes, grid=false, legend_foreground_color=nothing,
        legend_background_color=nothing, dpi=300, markerstrokewidth=0.5, linewidth=1.2)
savefig_fmt(p, name) = (path = joinpath(FIG, "$name.$FMT"); savefig(p, path); @info "saved $path")

const CONDS = [("clean", "no noise"), ("mixed", "fast variable added"), ("noisy", "noise 30%")]
const ARMS = [("none", "no split", colorant"#4D4D4D", :circle), ("delay", "no split + past value", colorant"#A0A0A0", :rect),
              ("joint", "both bands as input", colorant"#0072B2", :diamond), ("sum", "bands predicted separately", colorant"#D55E00", :utriangle),
              ("lowpass", "high band discarded", colorant"#009E73", :dtriangle)]

table(name) = readdlm(joinpath(RES, "bands_$name.csv"), ','; header=true)[1]
"""シードごとの有効予測時間（シード順）。"""
function valid(d, cond, method, arm; leak=nothing)
    r = [d[i, :] for i in axes(d, 1) if d[i, 1] == cond && d[i, 2] == method && d[i, 3] == arm && (leak === nothing || d[i, 9] == leak)]
    return Float64[x[end] for x in sort(r; by=x -> x[8])]
end

function strip!(p, x, v, c, mk, lab)
    scatter!(p, x .+ 0.05 .* range(-1, 1; length=length(v)), v; color=c, marker=mk, ms=2.8, markerstrokewidth=0, alpha=0.6, label=lab)
    plot!(p, [x - 0.075, x + 0.075], fill(mean(v), 2); color=:black, lw=2, label="")
end

function fig_bands()
    d = table("test")
    panels = map(("RC", "LSTM")) do method
        p = plot(; title=method, ylabel="valid prediction time (MTU)", xticks=(1:3, last.(CONDS)), xlims=(0.5, 3.5), ylims=(0, 1.9),
                 legend=method == "RC" ? :outertop : false, legend_columns=3)
        for (k, (cond, _)) in enumerate(CONDS), (j, (arm, lab, c, mk)) in enumerate(ARMS)
            strip!(p, k + 0.17 * (j - 3), valid(d, cond, method, arm), c, mk, k == 1 ? lab : "")
        end
        p
    end
    savefig_fmt(plot(panels...; layout=grid(2, 1; heights=[0.54, 0.46]), size=inch(7.2, 6), left_margin=3Plots.mm, bottom_margin=2Plots.mm), "fig_bands")
end

function fig_leak()
    d = table("leak")
    panels = map((("sum", "Bands predicted separately"), ("lowpass", "High band discarded"))) do (arm, title)
        p = plot(; title, ylabel="valid prediction time (MTU)", xticks=(1:4, ["RC\nno noise", "RC\nnoise 30%", "LSTM\nno noise", "LSTM\nnoise 30%"]),
                 xlims=(0.5, 4.5), ylims=(0, 2.1), legend=arm == "sum" ? :topleft : false)
        for (k, (method, cond)) in enumerate((("RC", "clean"), ("RC", "noisy"), ("LSTM", "clean"), ("LSTM", "noisy")))
            for (leak, dx, c, mk, lab) in ((false, -0.15, colorant"#0072B2", :circle, "past data only"),
                                           (true, 0.15, colorant"#D55E00", :diamond, "split uses future data"))
                strip!(p, k + dx, valid(d, cond, method, arm; leak), c, mk, k == 1 ? lab : "")
            end
        end
        p
    end
    savefig_fmt(plot(panels...; layout=(1, 2), size=inch(7.2, 3.4), left_margin=3Plots.mm, bottom_margin=5Plots.mm), "fig_bands_leak")
end

const FIGS = Dict("bands" => fig_bands, "leak" => fig_leak)
foreach(n -> FIGS[n](), isempty(ARGS) ? ["bands", "leak"] : ARGS)
