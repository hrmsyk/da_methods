# 比較実験の共通設定
#
# 基準設定：dt = 0.01、観測間隔 8 ステップ（0.08 時間単位）、3 成分すべてを観測、σo = √2、
#           同化期間 5000 ステップ（先頭 500 ステップは評価から除く）、シード 5 個。
# 各手法はパラメータの格子を走査し、シード平均 RMSE が最小のものを「調整済み」とする。

using DAMethods
using LinearAlgebra
using Random
using Statistics
using DelimitedFiles
using Printf

const MODEL = Lorenz63()
const NSTEPS = 5000
const SKIP = 500
const SEEDS = 1:5
const BASE = (obs_interval=8, σo=sqrt(2.0), idx=1:3, m=10, n=100, window=4)

const BC = climatology_cov(MODEL; nsamples=5000)

const METHOD_ORDER = ["3D-Var", "4D-Var", "EKF", "EnKF-PO", "ETKF", "LETKF", "PF"]

"""シード `seed` の双子実験。真値の初期値もシードごとに変える。"""
function twin(seed; obs_interval=BASE.obs_interval, σo=BASE.σo, idx=BASE.idx, nsteps=NSTEPS)
    rng = Xoshiro(seed)
    x_init = [1.0, 3.0, 5.0] .+ 5 .* randn(rng, 3)
    obs = LinearObs(3; idx, σo)
    return make_twin(MODEL; nsteps, obs_interval, obs, x_init, σb0=1.0, rng)
end

"""
    method_grid(name; m, n, window)

手法 `name` のパラメータ格子。(パラメータの説明, 手法) のベクトルを返す。
"""
function method_grid(name; m=BASE.m, n=BASE.n, window=BASE.window)
    αs = (0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2)
    infl = (1.0, 1.02, 1.05, 1.1, 1.2, 1.4)
    if name == "3D-Var"
        return [("alpha=$α", ThreeDVar(α * BC)) for α in αs]
    elseif name == "4D-Var"
        return [("alpha=$α", FourDVar(α * BC; window)) for α in αs]
    elseif name == "EKF"
        return [("infl=$ρ", EKF(inflation=ρ)) for ρ in (1.0, 1.002, 1.005, 1.01, 1.02, 1.05)]
    elseif name == "EnKF-PO"
        return [("infl=$ρ", EnKF_PO(; m, inflation=ρ)) for ρ in infl]
    elseif name == "ETKF"
        return [("infl=$ρ", ETKF(; m, inflation=ρ)) for ρ in infl]
    elseif name == "LETKF"
        return [("infl=$ρ,r=$r", LETKF(; m, inflation=ρ, loc_radius=r)) for ρ in infl for r in (0.5, 1.0, 2.0, Inf)]
    elseif name == "PF"
        return [("jitter=$j", ParticleFilter(; n, jitter=j)) for j in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)]
    end
    error("unknown method $name")
end

"""結果の 1 行。"""
const HEADER = ["experiment", "setting", "value", "method", "param", "seed", "rmse", "spread", "time"]

"""
    run_jobs(jobs) -> 行のベクトル

`jobs` は (experiment, setting, value, method, param, seed, DAMethod, twin の kwargs) のタプル。
スレッド並列で実行する（計算時間の比較には使わない）。
"""
function run_jobs(jobs)
    rows = Vector{Vector{Any}}(undef, length(jobs))
    done = Threads.Atomic{Int}(0)
    Threads.@threads :dynamic for k in eachindex(jobs)
        (ex, st, val, name, par, seed, meth, kw) = jobs[k]
        e = twin(seed; kw...)
        rows[k] = try
            r = assimilate(meth, e; rng=Xoshiro(1000 + seed))
            rm = mean_rmse(r, e; skip=SKIP)
            sp = isempty(r.spread) ? NaN : mean(r.spread[SKIP+1:end])
            Any[ex, st, val, name, par, seed, isfinite(rm) ? rm : NaN, sp, r.elapsed]
        catch err   # 発散などで計算が破綻した場合は NaN として記録する
            Any[ex, st, val, name, par, seed, NaN, NaN, NaN]
        end
        n = Threads.atomic_add!(done, 1) + 1
        n % 200 == 0 && @info "$ex: $n / $(length(jobs))"
    end
    return rows
end

function save_rows(path, rows)
    open(path, "w") do io
        writedlm(io, permutedims(HEADER), ',')
        writedlm(io, permutedims(reduce(hcat, rows)), ',')
    end
end

"""CSV を読み、ヘッダー名 => 列 の Dict を返す。"""
function load_rows(path)
    data, header = readdlm(path, ','; header=true)
    return Dict(String(h) => data[:, j] for (j, h) in enumerate(vec(header)))
end
