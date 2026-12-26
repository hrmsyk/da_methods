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

const METHOD_ORDER = ["3D-Var", "4D-Var", "EKF", "EnKF-PO", "ETKF", "LETKF", "PF",
                      "IEnKF", "EnKF-N", "Hybrid-EnVar", "LPF", "RC-obs"]
const NEW_METHODS = ["IEnKF", "EnKF-N", "Hybrid-EnVar", "LPF", "RC-obs"]   # 後から追加した手法
# スムーザー・非ガウス・モデル誤差を扱う手法。調整済み比較（base, cost, l96）と extended_experiments.jl だけに入れる
const EXTENDED_METHODS = ["EnKS", "IEnKS", "EAKF", "RHF", "Weak 4D-Var", "4DEnVar"]
const ALL_METHODS = vcat(METHOD_ORDER, EXTENDED_METHODS)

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
function method_grid(name; m=BASE.m, n=BASE.n, window=BASE.window, lags=(1, 2, 4, 8))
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
    elseif name == "IEnKF"
        return [("infl=$ρ", IEnKF(; m, inflation=ρ)) for ρ in infl]
    elseif name == "EnKF-N"
        return [("none", EnKF_N(; m))]       # インフレーションを持たないので調整するパラメータはない
    elseif name == "Hybrid-EnVar"
        return [("alpha=$α,beta=$β,infl=$ρ", HybridEnVar(α * BC; β, m, inflation=ρ))
                for α in (0.005, 0.01, 0.02, 0.05) for β in (0.25, 0.5, 0.75) for ρ in (1.0, 1.05, 1.1)]
    elseif name == "LPF"
        return [("jitter=$j,r=$r", LocalParticleFilter(; n, jitter=j, loc_radius=r))
                for j in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5) for r in (1.0, 2.0, Inf)]
    elseif name == "RC-obs"
        return [("rho=$ρ,g=$g,ridge=$λ", ReservoirObserver(spectral_radius=ρ, input_scale=g, ridge=λ))
                for ρ in (0.6, 0.9, 1.1) for g in (0.1, 0.3, 1.0) for λ in (1e-7, 1e-5, 1e-3)]
    elseif name == "EnKS"
        return [("infl=$ρ,lag=$lag", EnKS(; m, inflation=ρ, lag)) for ρ in infl for lag in lags]
    elseif name == "IEnKS"
        return [("infl=$ρ,lag=$lag", IEnKS(; m, inflation=ρ, lag)) for ρ in infl for lag in lags]
    elseif name == "EAKF"
        return [("infl=$ρ", EAKF(; m, inflation=ρ)) for ρ in infl]
    elseif name == "RHF"
        return [("infl=$ρ", RHF(; m, inflation=ρ)) for ρ in infl]
    elseif name == "Weak 4D-Var"
        return [("alpha=$α,q=$q", WeakFourDVar(α * BC, q * BC; window))
                for α in (0.0005, 0.001, 0.002, 0.005, 0.01) for q in (1e-5, 1e-4, 1e-3)]
    elseif name == "4DEnVar"
        return [("infl=$ρ", FourDEnVar(; m, inflation=ρ, window)) for ρ in infl]
    end
    error("unknown method $name")
end

# ------------------------------------------------------------------
# Lorenz-96 での比較（空間構造があり、局所化の効果が見える設定）
#   n = 40, F = 8, dt = 0.05、全成分を毎ステップ観測、σo = 1、
#   2000 ステップ（先頭 500 ステップは評価から除く）、アンサンブル 10、粒子 100、シード 5 個。
# ------------------------------------------------------------------
const MODEL96 = Lorenz96()
const NSTEPS96 = 2000
const BC96 = climatology_cov(MODEL96; nsamples=3000)

function twin96(seed; nsteps=NSTEPS96)
    rng = Xoshiro(seed)
    x_init = 8.0 .+ randn(rng, 40)
    return make_twin(MODEL96; nsteps, obs_interval=1, obs=LinearObs(40; σo=1.0), x_init, σb0=1.0, rng)
end

"""Lorenz-96 用のパラメータ格子。局所化する手法は局所化半径（格子間隔の数）も走査する。"""
function method_grid96(name; m=10, n=100)
    infl = (1.0, 1.02, 1.05, 1.1, 1.2)
    rs = (2.0, 4.0, 6.0)
    if name == "3D-Var"
        return [("alpha=$α", ThreeDVar(α * BC96)) for α in (0.01, 0.02, 0.05, 0.1, 0.2)]
    elseif name == "4D-Var"
        return [("alpha=$α", FourDVar(α * BC96; window=4)) for α in (0.01, 0.02, 0.05, 0.1)]
    elseif name == "EKF"
        return [("infl=$ρ", EKF(inflation=ρ)) for ρ in (1.0, 1.01, 1.02, 1.05, 1.1)]
    elseif name == "EnKF-PO"
        return [("infl=$ρ", EnKF_PO(; m, inflation=ρ)) for ρ in infl]
    elseif name == "ETKF"
        return [("infl=$ρ", ETKF(; m, inflation=ρ)) for ρ in infl]
    elseif name == "LETKF"
        return [("infl=$ρ,r=$r", LETKF(; m, inflation=ρ, loc_radius=r)) for ρ in infl for r in rs]
    elseif name == "PF"
        return [("jitter=$j", ParticleFilter(; n, jitter=j)) for j in (0.05, 0.1, 0.2, 0.3, 0.5)]
    elseif name == "IEnKF"
        return [("infl=$ρ", IEnKF(; m, inflation=ρ)) for ρ in infl]
    elseif name == "EnKF-N"
        return [("r=$r", EnKF_N(; m, loc_radius=r)) for r in (rs..., Inf)]
    elseif name == "Hybrid-EnVar"
        return [("alpha=$α,beta=$β,infl=$ρ,r=4.0", HybridEnVar(α * BC96; β, m, inflation=ρ, loc_radius=4.0))
                for α in (0.02, 0.05, 0.1) for β in (0.25, 0.5, 0.75) for ρ in (1.02, 1.05, 1.1)]
    elseif name == "LPF"
        return [("jitter=$j,r=$r", LocalParticleFilter(; n, jitter=j, loc_radius=r))
                for j in (0.1, 0.2, 0.3) for r in (1.0, 2.0, 4.0)]
    elseif name == "RC-obs"
        return [("rho=$ρ,g=$g,r=$r", ReservoirObserver(spectral_radius=ρ, input_scale=g, ridge=1e-6, loc_radius=r))
                for ρ in (0.6, 0.9, 1.1) for g in (0.05, 0.1) for r in (1.0, 2.0, 3.0)]
    elseif name == "EnKS"
        return [("infl=$ρ,r=$r,lag=$lag", EnKS(; m, inflation=ρ, lag, loc_radius=r)) for ρ in infl for r in rs for lag in (2, 4, 8)]
    elseif name == "IEnKS"
        return [("infl=$ρ,lag=$lag", IEnKS(; m, inflation=ρ, lag)) for ρ in infl for lag in (2, 4)]
    elseif name == "EAKF"
        return [("infl=$ρ,r=$r", EAKF(; m, inflation=ρ, loc_radius=r)) for ρ in infl for r in rs]
    elseif name == "RHF"
        return [("infl=$ρ,r=$r", RHF(; m, inflation=ρ, loc_radius=r)) for ρ in infl for r in rs]
    elseif name == "Weak 4D-Var"
        return [("alpha=$α,q=$q", WeakFourDVar(α * BC96, q * BC96; window=4)) for α in (0.01, 0.02, 0.05) for q in (1e-5, 1e-4, 1e-3)]
    elseif name == "4DEnVar"
        return [("infl=$ρ,r=$r", FourDEnVar(; m, inflation=ρ, window=4, loc_radius=r)) for ρ in infl for r in rs]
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
        e = ex == "l96" ? twin96(seed; kw...) : twin(seed; kw...)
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
