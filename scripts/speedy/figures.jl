# SpeedyWeather.jl の実験の図（letkf_experiments.jl と var4d_experiments.jl の結果から作る）
#
#   julia --project=scripts/speedy scripts/speedy/figures.jl
using DelimitedFiles, Statistics
ENV["GKSwstype"] = "100"
using Plots

const RES = get(ENV, "RESULTS", joinpath(@__DIR__, "..", "..", "results"))
const FIG = get(ENV, "FIGURES", joinpath(@__DIR__, "..", "..", "figures"))
default(fontfamily="sans-serif", titlefontsize=10, guidefontsize=10, legendfontsize=9, tickfontsize=9,
        titlelocation=:left, framestyle=:axes, grid=false, legend_foreground_color=nothing,
        legend_background_color=nothing, dpi=300, markerstrokewidth=0.5, linewidth=1.2)
save(p, name) = (path = joinpath(FIG, "$name.png"); savefig(p, path); @info "saved $path")
inch(w, h) = (round(Int, 100w), round(Int, 100h))
const GRAY, BLUE, ORANGE, GREEN = colorant"#4D4D4D", colorant"#0072B2", colorant"#D55E00", colorant"#009E73"
table(name) = ((d, h) = readdlm(joinpath(RES, name), ','; header=true); (d, Dict(String(k) => i for (i, k) in enumerate(vec(h)))))

# 誤差の時系列。実線：RMSE、破線：LETKF のスプレッド、点線：観測誤差
function fig_series()
    d, c = table("speedy_series.csv")
    seeds = sort(unique(d[:, c["seed"]]))
    get_(m, v, k, s, col) = (r = (d[:, c["method"]] .== m) .& (d[:, c["var"]] .== v) .& (d[:, c["level"]] .== k) .& (d[:, c["seed"]] .== s);
                             (Float64.(d[r, c["hour"]]) ./ 24, Float64.(d[r, c[col]])))
    panels = map((("u", 5, 1.0, "Zonal wind, σ = 0.60 (m/s)", 1), ("T", 5, 1.0, "Temperature, σ = 0.60 (K)", 1),
                  ("q", 7, 1.0, "Specific humidity, σ = 0.92 (g/kg)", 1e3), ("ps", 1, 1.0, "Surface pressure (hPa)", 1))) do (v, k, σo, title, f)
        p = plot(; title, xlabel="day", ylabel="RMSE", yscale=:log10, legend=v == "u" ? (0.42, 0.82) : false, legendfontsize=8,
                 yticks=([0.1, 0.2, 0.5, 1, 2, 5], ["0.1", "0.2", "0.5", "1", "2", "5"]), ylims=(0.05, 9))
        hline!(p, [σo]; color=:black, ls=:dot, lw=1, label="observation error")
        for (m, col, lab) in (("free", GRAY, "no assimilation"), ("letkf", BLUE, "LETKF"))
            foreach(s -> ((t, y) = get_(m, v, k, s, "rmse_a"); plot!(p, t, f .* y; color=col, alpha=0.35, lw=0.8, label="")), seeds)
            t, _ = get_(m, v, k, seeds[1], "rmse_a")
            plot!(p, t, f .* mean(get_(m, v, k, s, "rmse_a")[2] for s in seeds); color=col, lw=2, label=lab)
            m == "letkf" && plot!(p, t, f .* mean(get_(m, v, k, s, "spread_a")[2] for s in seeds); color=col, lw=1.5, ls=:dash, label="LETKF spread")
        end
        p
    end
    save(plot(panels...; layout=(2, 2), size=inch(8, 6), left_margin=3Plots.mm, bottom_margin=3Plots.mm), "fig_speedy_series")
end

# 20 日後の東西風：真値と、アンサンブル平均の誤差
function fig_map()
    d, c = table("speedy_map.csv")
    lon, lat = Float64.(d[:, c["lon"]]), Float64.(d[:, c["lat"]])
    x = Dict(k => Float64.(d[:, c[k]]) for k in ("truth", "free", "letkf"))
    st = d[:, c["station"]] .== 1
    # 緯度ごとに経度の数が違う格子なので、緯度の帯ごとに等間隔の経度へ内挿して描く
    lats, lons = sort(unique(lat)), 0:4:360
    function regular(z)
        out = zeros(length(lats), length(lons))
        for (i, φ) in enumerate(lats)
            r = findall(==(φ), lat); r = r[sortperm(lon[r])]
            xs, zs = [lon[r]; lon[r[1]] + 360], [z[r]; z[r[1]]]
            for (j, λ) in enumerate(lons)
                λ < xs[1] && (λ += 360)
                n = clamp(searchsortedlast(xs, λ), 1, length(xs) - 1)
                a = (λ - xs[n]) / (xs[n + 1] - xs[n])
                out[i, j] = (1 - a) * zs[n] + a * zs[n + 1]
            end
        end
        return out
    end
    function panel(z, title, lim; stations=false, xlabel="")
        p = heatmap(collect(lons), lats, regular(z); c=cgrad(:RdBu; rev=true), clims=(-lim, lim), title, xlabel, ylabel="latitude",
                    xlims=(0, 360), ylims=(-88, 88), xticks=0:60:360, yticks=-60:30:60, right_margin=4Plots.mm)
        stations && scatter!(p, lon[st], lat[st]; ms=1.3, color=:black, markerstrokewidth=0, label="")
        p
    end
    save(plot(panel(x["truth"], "Truth: zonal wind at σ = 0.60 on day 20 (m/s)", 30),
              panel(x["free"] .- x["truth"], "Error without assimilation (m/s)", 12),
              panel(x["letkf"] .- x["truth"], "Error with LETKF (m/s, color scale 10x finer; dots: stations)", 1.2; stations=true, xlabel="longitude");
              layout=(3, 1), size=inch(7, 9), left_margin=4Plots.mm), "fig_speedy_map")
end

# 設定を変えたときの、5〜10 日目の平均誤差
function fig_sensitivity()
    d, c = table("speedy_letkf.csv")
    base = Dict("m" => 20, "loc_h" => 1000, "loc_v" => 0.5, "inflation" => 1.05, "spacing" => 1000)
    num(x) = x isa Number ? Float64(x) : parse(Float64, string(x))
    sel(; kw...) = (want = merge(base, Dict(string(k) => v for (k, v) in kw));
        (d[:, c["method"]] .== "letkf") .& (d[:, c["var"]] .== "u") .& (d[:, c["level"]] .== 5) .& (d[:, c["days"]] .== "5-10") .&
        [all(num(d[i, c[k]]) == v for (k, v) in want) for i in axes(d, 1)])
    groups = [("Localization radius (km)", [(string(Int(r)), (; loc_h=r)) for r in (500, 1000, 2000)]..., ("none", (loc_h=Inf, loc_v=Inf))),
              ("Ensemble size", [(string(m), (; m)) for m in (10, 20, 40)]...),
              ("Inflation", [(string(ρ), (; inflation=ρ)) for ρ in (1.0, 1.05)]...),
              ("Station spacing (km)", [(string(s), (; spacing=s)) for s in (1000, 2000)]...)]
    free = mean(d[(d[:, c["method"]] .== "free") .& (d[:, c["var"]] .== "u") .& (d[:, c["level"]] .== 5) .& (d[:, c["days"]] .== "5-10"), c["rmse_a"]])
    panels = map(groups) do g
        p = plot(; title=g[1], ylabel="RMSE of u, σ = 0.60 (m/s)", yscale=:log10, xticks=(1:(length(g) - 1), first.(g[2:end])), xlims=(0.5, length(g) - 0.5),
                 yticks=([0.1, 0.2, 0.5, 1, 2, 5], ["0.1", "0.2", "0.5", "1", "2", "5"]), ylims=(0.08, 9), legend=g[1] == "Ensemble size" ? (0.5, 0.8) : false)
        hline!(p, [free]; color=GRAY, lw=1.5, label="no assimilation")
        for (i, (_, kw)) in enumerate(g[2:end])
            r = sel(; kw...)
            isbase = all(get(base, string(k), nothing) == v for (k, v) in pairs(kw))
            scatter!(p, i .+ 0.06 .* ((1:count(r)) .- (count(r) + 1) / 2), Float64.(d[r, c["rmse_a"]]); color=isbase ? ORANGE : BLUE, ms=4, markerstrokewidth=0,
                     label=isbase && i == 2 ? "LETKF, base setting" : i == 1 ? "LETKF" : "")
        end
        p
    end
    save(plot(panels...; layout=(2, 2), size=inch(8, 6), left_margin=3Plots.mm, bottom_margin=2Plots.mm), "fig_speedy_sensitivity")
end

# 4D-Var：左は各窓の最小化でのコスト関数の減り方、右は東西風の誤差の時系列
function fig_var4d()
    d, c = table("speedy_var4d_cost.csv")
    d = d[d[:, c["stage"]] .== "test", :]
    p1 = plot(; title="Cost function in each 24-h window", xlabel="L-BFGS iteration", ylabel="2J / number of observations", yscale=:log10,
              yticks=([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"]))
    for s in unique(d[:, c["seed"]]), w in unique(d[:, c["window"]])
        r = (d[:, c["seed"]] .== s) .& (d[:, c["window"]] .== w)
        first_ = w == 1
        plot!(p1, Float64.(d[r, c["iteration"]]), 2 .* Float64.(d[r, c["J"]]) ./ Float64.(d[r, c["nobs"]]);
              color=first_ ? ORANGE : GRAY, alpha=first_ ? 1 : 0.35, lw=first_ ? 1.5 : 0.8,
              label=s == 1 && w == 1 ? "first window" : s == 1 && w == 2 ? "later windows" : "")
    end
    hline!(p1, [1.0]; color=:black, ls=:dot, lw=1, label="expected if B and R are correct")

    d, c = table("speedy_var4d.csv")
    e, k = table("speedy_series.csv")
    p2 = plot(; title="Zonal wind, σ = 0.60 (m/s)", xlabel="day", ylabel="RMSE", yscale=:log10, xlims=(0, 10), ylims=(0.1, 9),
              yticks=([0.1, 0.2, 0.5, 1, 2, 5], ["0.1", "0.2", "0.5", "1", "2", "5"]), legend=:right)
    for (m, col, lab) in (("free", GRAY, "no assimilation"), ("letkf", BLUE, "LETKF"))
        y = [Float64.(e[(e[:, k["method"]] .== m) .& (e[:, k["var"]] .== "u") .& (e[:, k["level"]] .== 5) .& (e[:, k["seed"]] .== s) .& (e[:, k["hour"]] .<= 240), k["rmse_a"]]) for s in 1:3]
        foreach(yi -> plot!(p2, (0:40) ./ 4, yi; color=col, alpha=0.35, lw=0.8, label=""), y)
        plot!(p2, (0:40) ./ 4, mean(y); color=col, lw=2, label=lab)
    end
    sel = (d[:, c["stage"]] .== "test") .& (d[:, c["var"]] .== "u") .& (d[:, c["level"]] .== 5) .& (d[:, c["window_end"]] .== 1)
    y = [Float64.(d[sel .& (d[:, c["seed"]] .== s), c["rmse"]]) for s in 1:3]
    foreach(yi -> plot!(p2, 1:10, yi; color=GREEN, alpha=0.35, lw=0.8, label=""), y)
    plot!(p2, 1:10, mean(y); color=GREEN, lw=2, marker=:circle, ms=4, markerstrokewidth=0, label="4D-Var (end of each window)")
    save(plot(p1, p2; layout=(1, 2), size=inch(9, 4), left_margin=4Plots.mm, bottom_margin=5Plots.mm), "fig_speedy_var4d")
end

fig_series()
fig_map()
fig_sensitivity()
fig_var4d()
