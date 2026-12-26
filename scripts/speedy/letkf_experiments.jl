# SpeedyWeather.jl（T32、8 層、水惑星）での LETKF の双子実験
#
#   julia -t 4 --project=scripts/speedy scripts/speedy/letkf_experiments.jl
#
# 結果：results/speedy_letkf.csv（全実験の、期間ごとの平均誤差）、results/speedy_series.csv（主な比較の時系列）、
#       results/speedy_map.csv（20 日後の東西風の地図）
# 主な比較（同化なし・基準設定の LETKF）は 20 日間、設定を変えた実験は 10 日間。4 スレッドで 1 時間半ほどかかる。CASES=base で主な比較だけ、SEEDS=1 でシードを 1 個だけ実行する。
#
# 長い積分を 100 日助走させてから 2.5 日おきに状態を保存し、そのうち 1 つを真値の初期値、
# 残りから選んだものを初期アンサンブルにする（真値の前後 5 日は除く）。
using DAMethods, SpeedyWeather, DelimitedFiles, Random, Statistics

const RES = get(ENV, "RESULTS", joinpath(@__DIR__, "..", "..", "results"))
const NCYCLES = parse(Int, get(ENV, "NCYCLES", "80"))   # 主な比較のサイクル数（6 時間ごとに 20 日間）
const NSHORT = NCYCLES ÷ 2                             # 設定を変えた実験のサイクル数（10 日間）
const SEEDS = parse.(Int, split(get(ENV, "SEEDS", "1,2,3"), ","))
const CASES = get(ENV, "CASES", "all")
const TRUTH = Dict(1 => 14, 2 => 26, 3 => 38)   # 真値の初期値に使う状態の番号

"""助走後の状態を `n` 個、2.5 日おきに保存する。"""
function state_bank(n)
    run = SpeedyRun()
    advance!(run, 24 * 100)
    return [save_state(advance!(run, 60)) for _ in 1:n]
end

function init_ensemble!(members, bank, it)
    ids = [i for i in eachindex(bank) if abs(i - it) > 2]
    ids = ids[round.(Int, range(1, length(ids); length=length(members)))]
    foreach((r, i) -> load_state!(r, (; bank[i]..., time=bank[it].time)), members, ids)
    return members
end

BASE = (m=20, loc_h=1000.0, loc_v=0.5, inflation=1.05, spacing=1000.0)
cases = Tuple{String, NamedTuple}[("free", (;)), ("letkf", (;))]
if CASES == "all"
    append!(cases, [("letkf", (; loc_h)) for loc_h in (500.0, 2000.0)])
    push!(cases, ("letkf", (loc_h=Inf, loc_v=Inf)))
    push!(cases, ("letkf", (; inflation=1.0)))
    append!(cases, [("letkf", (; m)) for m in (10, 40)])
    push!(cases, ("letkf", (; spacing=2000.0)))
end

@info "助走と初期値の用意"
bank = state_bank(48)
truth = SpeedyRun()
pool = [SpeedyRun() for _ in 1:maximum(get(c[2], :m, BASE.m) for c in cases)]
grid = AtmosGrid(truth)

const PARAMS = ["method" "seed" "m" "loc_h" "loc_v" "inflation" "spacing" "stations" "var" "level" "days"]
const SCORES = ["rmse_f" "spread_f" "rmse_a" "spread_a"]
summary_rows, series_rows, maps = Any[], Any[], Dict{String, Any}()
save_table(name, header, rows) =
    writedlm(joinpath(RES, name), [header; permutedims(reduce(hcat, rows))], ',')
for seed in SEEDS
    twins = Dict()
    for (name, opt) in cases
        p = merge(BASE, opt)
        base = isempty(opt)
        n = base ? NCYCLES : NSHORT
        exp = get!(twins, p.spacing) do
            stations = thin_stations(grid, p.spacing)
            load_state!(truth, bank[TRUTH[seed]])
            make_atmos_twin(truth, StationObs(grid; stations); ncycles=n, rng=Xoshiro(seed))
        end
        exp = AtmosTwin(exp.grid, exp.obs, exp.xt[:, 1:(n + 1)], exp.yo[:, 1:n], exp.interval)
        members = init_ensemble!(pool[1:p.m], bank, TRUTH[seed])
        method = name == "free" ? nothing : SphereLETKF(; p.loc_h, p.loc_v, p.inflation)
        keep = seed == first(SEEDS) && base
        r = try
            assimilate(method, members, exp; save_mean=keep)
        catch err                   # フィルタが発散してモデルが止まった場合
            @warn "積分が止まりました" name opt seed err
            continue
        end
        for v in (:u, :v, :T, :q, :ps), k in axes(r.rmse_a[v], 1)
            id = [name, seed, p.m, p.loc_h, p.loc_v, p.inflation, p.spacing, length(exp.obs.stations), v, k]
            scores = [getfield(r, Symbol(s))[v][k, :] for s in vec(SCORES)]
            for (a, b) in ((NSHORT ÷ 2, NSHORT), (NSHORT, NCYCLES))      # 5〜10 日目と 10〜20 日目
                b <= n && push!(summary_rows, [id; "$(a ÷ 4)-$(b ÷ 4)"; [round(mean(s[(a + 2):(b + 1)]); sigdigits=5) for s in scores]])
            end
            base && append!(series_rows, [[name, seed, v, k, 6(t - 1), (round(s[t]; sigdigits=4) for s in scores)...] for t in 1:(n + 1)])
        end
        if keep
            maps[name] = r.mean[:, end]
            maps["truth"], maps["stations"] = exp.xt[:, end], exp.obs.stations
        end
        save_table("speedy_letkf.csv", [PARAMS SCORES], summary_rows)
        save_table("speedy_series.csv", [["method" "seed" "var" "level" "hour"] SCORES], series_rows)
        @info "$name $opt seed=$seed" 風の誤差 = r.rmse_a[:u][5, end] スプレッド = r.spread_a[:u][5, end] 秒 = round(Int, r.elapsed)
        flush(stderr)
    end
end

# 20 日後の、第 5 層（σ ≈ 0.6）の東西風
i = state_range(grid, :u, 5)
isst = zeros(Int, length(grid.lon)); isst[maps["stations"]] .= 1
writedlm(joinpath(RES, "speedy_map.csv"),
         [["lon" "lat" "station" "truth" "free" "letkf"];
          round.([grid.lon grid.lat isst maps["truth"][i] maps["free"][i] maps["letkf"][i]]; digits=4)], ',')
