# SpeedyWeather.jl と Enzyme による 4D-Var の双子実験
#
#   julia --project=scripts/speedy scripts/speedy/var4d_experiments.jl
#
# 初期値・観測網・観測誤差は letkf_experiments.jl の基準設定と同じ。背景値の最初は、LETKF の初期アンサンブルの平均。
# 結果：results/speedy_gradient.csv（勾配と差分の一致）、results/speedy_var4d.csv（誤差の時系列）、
#       results/speedy_var4d_cost.csv（最小化の経過）
# 最初の勾配計算のコンパイルに 10〜15 分、全体で 3 時間ほどかかる（下の「使い方」のとおり、場合ごとに分けて同時に実行できる）。
using DAMethods, SpeedyWeather, Enzyme, DelimitedFiles, LinearAlgebra, Random, Statistics

const RES = get(ENV, "RESULTS", joinpath(@__DIR__, "..", "..", "results"))
const PARTS = joinpath(RES, "parts")             # 場合ごとの途中結果（git には入れない）
const WINDOW = 4                                  # 6 時間 × 4 = 24 時間
const MAXITER = 15
const TRUTH = Dict(1 => 14, 2 => 26, 3 => 38)     # letkf_experiments.jl と同じ
const TUNE = 20                                   # α を選ぶときの真値の初期値（評価には使わない）
const ext = Base.get_extension(DAMethods, :DAMethodsSpeedyEnzymeExt)

"""助走後の状態を `n` 個、2.5 日おきに保存する（letkf_experiments.jl と同じ）。"""
function state_bank(n)
    run = SpeedyRun()
    advance!(run, 24 * 100)
    return [save_state(advance!(run, 60)) for _ in 1:n]
end

double(s) = (; s.time, coefs=map(c -> ComplexF64.(c), s.coefs))

"""LETKF の初期アンサンブル（20 メンバー）の平均。"""
function first_guess(bank, it; m=20)
    ids = [i for i in eachindex(bank) if abs(i - it) > 2]
    ids = ids[round.(Int, range(1, length(ids); length=m))]
    return (; bank[it].time, coefs=map((cs...) -> sum(ComplexF64.(c) for c in cs) ./ m, (bank[i].coefs for i in ids)...))
end

"""背景誤差共分散の標本。真値の前後 5 日は使わない。"""
background_cov(bank, it, scale) = SpectralB([bank[i] for i in eachindex(bank) if abs(i - it) > 2]; scale)

function twin(run, bank, it, seed, ncycles)
    g = AtmosGrid(run)
    obs = StationObs(g; stations=thin_stations(g, 1000.0))
    load_state!(run, double(bank[it]))
    return make_atmos_twin(run, obs; ncycles, rng=Xoshiro(seed))
end

# ---- 勾配の確認：4 つの方向について、自動微分と中心差分を比べる ----
function gradient_check(run, bank)
    exp = twin(run, bank, TUNE, 0, 4)
    B = background_cov(bank, TUNE, 0.1)
    rows = Any[]
    for ncol in (1, 4)
        w = DAMethods.SpeedyWindow(run, exp.obs, exp.yo[:, 1:ncol], first_guess(bank, TUNE), B)
        χ = 0.1 .* randn(Xoshiro(1), ext.control_dim(B))
        ext.cost_gradient(w, χ)                              # コンパイル
        t_grad = @elapsed ((J, G) = ext.cost_gradient(w, χ))
        t_cost = @elapsed ext.cost(w, χ)
        for s in 1:4
            d = randn(Xoshiro(100 + s), length(χ))
            for ε in 10.0 .^ (-2:-1:-8)
                fd = (ext.cost(w, χ .+ ε .* d) - ext.cost(w, χ .- ε .* d)) / 2ε
                push!(rows, [6ncol, s, ε, dot(G, d), fd, abs(fd - dot(G, d)) / abs(dot(G, d)), t_cost, t_grad])
            end
        end
    end
    writedlm(joinpath(RES, "speedy_gradient.csv"),
             [["hours" "direction" "eps" "ad" "fd" "relerr" "sec_cost" "sec_gradient"]; permutedims(reduce(hcat, rows))], ',')
end

# ---- 4D-Var のサイクル ----
function var4d(run, bank, it, seed, scale, ncycles)
    exp = twin(run, bank, it, seed, ncycles)
    r = assimilate(SpeedyFourDVar(background_cov(bank, it, scale); window=WINDOW, maxiter=MAXITER), run, first_guess(bank, it), exp)
    @info "4D-Var" seed α = scale 風の誤差 = area_rmse(exp.grid, r.xa[:, end], exp.xt[:, end], :u, 5) 秒 = round(Int, r.elapsed)
    flush(stderr)
    return exp, r
end

# ---- 1 つの場合を計算し、parts/ に書き出す ----
function run_case(run, bank, stage, seed, α)
    e, r = stage == "tune" ? var4d(run, bank, TUNE, 0, α, 20) : var4d(run, bank, TRUTH[seed], seed, α, 40)
    rows, costs = Any[], Any[]
    for v in (:u, :v, :T, :q, :ps), k in 1:(v === :ps ? 1 : length(e.grid.σ)), t in axes(e.xt, 2)
        push!(rows, [stage, seed, α, v, k, 6(t - 1), Int(t in r.ends), round(area_rmse(e.grid, r.xa[:, t], e.xt[:, t], v, k); sigdigits=4)])
    end
    for (n, J) in enumerate(r.cost), (j, x) in enumerate(J)
        push!(costs, [stage, seed, α, n, j - 1, round(x; digits=1), size(e.yo, 1) * WINDOW])
    end
    mkpath(PARTS)
    writedlm(joinpath(PARTS, "var4d_$(stage)_$(seed)_$(α).csv"), permutedims(reduce(hcat, rows)), ',')
    writedlm(joinpath(PARTS, "cost_$(stage)_$(seed)_$(α).csv"), permutedims(reduce(hcat, costs)), ',')
end

"""parts/ の結果をまとめて results/ に書く。"""
function combine()
    for (prefix, name, header) in (("var4d_", "speedy_var4d.csv", ["stage" "seed" "alpha" "var" "level" "hour" "window_end" "rmse"]),
                                   ("cost_", "speedy_var4d_cost.csv", ["stage" "seed" "alpha" "window" "iteration" "J" "nobs"]))
        files = sort(filter(startswith(prefix), readdir(PARTS)))
        writedlm(joinpath(RES, name), vcat(header, (readdlm(joinpath(PARTS, f), ',') for f in files)...), ',')
    end
end

# 使い方：引数の順に実行する。Enzyme の計算を複数スレッドで同時に走らせると異常終了したことがあるので、
# 並列にするときは、スレッドではなくプロセスを分ける。
#   gradient      勾配の確認
#   tune:α        α を選ぶ計算（5 日間）
#   test:seed:α   評価用の計算（10 日間）
#   combine       結果をまとめる
function main(args)
    todo = isempty(args) ? ["gradient", "tune:0.3", "tune:0.1", "tune:0.03", "test:1:0.03", "test:2:0.03", "test:3:0.03", "combine"] : args
    todo == ["combine"] && return combine()
    bank = state_bank(48)
    model = SpeedyRun(NF=Float64)
    for c in split.(todo, ":")
        if c[1] == "gradient"
            gradient_check(model, bank)
        elseif c[1] == "tune"
            run_case(model, bank, "tune", 0, parse(Float64, c[2]))
        elseif c[1] == "test"
            run_case(model, bank, "test", parse(Int, c[2]), parse(Float64, c[3]))
        elseif c[1] == "combine"
            combine()
        else
            error("不明な引数：$(join(c, ':'))")
        end
    end
end

abspath(PROGRAM_FILE) == @__FILE__() && main(ARGS)
