# スムーザー・非線形な観測・モデル誤差・ノイズのある学習データ・ハイブリッド予測の比較実験
#
#   julia --project=scripts -t auto scripts/extended_experiments.jl            # すべて
#   julia --project=scripts -t auto scripts/extended_experiments.jl smoother   # 一部だけ
#
#   smoother   : ラグ・同化窓の長さとスムーザー・フィルタの誤差（Lorenz-63 は 10、Lorenz-96 は 20 メンバー）
#   nonlinear  : 観測演算子の非線形性（Lorenz-96、20 メンバー）と、観測間隔（Lorenz-63、40 メンバー）
#   modelerror : 2 スケール Lorenz-96 を真値、1 スケールを予報モデルにしたときの同化窓の長さ
#   noisy      : ノイズのある観測からの学習（Lorenz-63）
#   resolve    : 解き直しを 1 回加えた LETKF と観測間隔（10 メンバー。計算量が同じ 20 メンバーの LETKF とも比べる）
#   hybrid     : 不完全な物理モデルとデータを併用する予測と、それを使った同化
#
# 各手法のパラメータは格子を走査し、シード平均 RMSE が最小のものを選ぶ（common.jl と同じ手順）。
include(joinpath(@__DIR__, "common.jl"))
BLAS.set_num_threads(1)
const OUT = joinpath(@__DIR__, "..", "results")

"""(実験名, 設定, 値, 手法名, パラメータ, シード, 手法, 双子実験を作る関数) を並列に実行し、フィルタとしての RMSE も記録する。"""
function run_all(jobs)
    @info "$(length(jobs)) runs"
    rows = Vector{Vector{Any}}(undef, length(jobs))
    Threads.@threads :dynamic for k in shuffle(Xoshiro(0), collect(eachindex(jobs)))
        (ex, st, val, name, par, seed, meth, mk) = jobs[k]
        rows[k] = try
            e = mk(seed)
            r = assimilate(meth, e; rng=Xoshiro(1000 + seed))
            c(x) = isfinite(x) && x < 1e3 ? x : NaN
            rf = haskey(r.info, :filter) ? mean_rmse(r.info[:filter], e.xt; skip=SKIP) : NaN
            Any[ex, st, val, name, par, seed, c(mean_rmse(r, e; skip=SKIP)), isempty(r.spread) ? NaN : mean(r.spread[SKIP+1:end]), r.elapsed, c(rf)]
        catch
            Any[ex, st, val, name, par, seed, NaN, NaN, NaN, NaN]
        end
    end
    return rows
end
save_table(name, header, rows) = open(joinpath(OUT, "$name.csv"), "w") do io
    writedlm(io, permutedims(header), ',')
    writedlm(io, permutedims(reduce(hcat, rows)), ',')
end
const HEADER_F = vcat(HEADER, "rmse_filter")

function smoother_jobs()
    jobs = Any[]
    infl = (1.0, 1.02, 1.05, 1.1, 1.2)
    for lag in (1, 2, 4, 8, 16, 32), seed in SEEDS
        for ρ in infl
            push!(jobs, ("smoother", "l63", lag, "EnKS", "infl=$ρ", seed, EnKS(; inflation=ρ, lag), twin),
                  ("smoother", "l63", lag, "IEnKS", "infl=$ρ", seed, IEnKS(; inflation=ρ, lag), twin),
                  ("smoother", "l63", lag, "4DEnVar", "infl=$ρ", seed, FourDEnVar(; inflation=ρ, window=lag), twin),
                  ("smoother", "l96", lag, "EnKS", "infl=$ρ", seed, EnKS(; m=20, inflation=ρ, lag), twin96),
                  ("smoother", "l96", lag, "4DEnVar", "infl=$ρ", seed, FourDEnVar(; m=20, inflation=ρ, window=lag), twin96))
            lag <= 16 && push!(jobs, ("smoother", "l96", lag, "IEnKS", "infl=$ρ", seed, IEnKS(; m=20, inflation=ρ, lag), twin96))
        end
        for α in (0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01)
            lag <= 16 && push!(jobs, ("smoother", "l63", lag, "4D-Var", "alpha=$α", seed, FourDVar(α * BC; window=lag), twin))
        end
        for α in (0.002, 0.005, 0.01, 0.02)
            lag <= 16 && push!(jobs, ("smoother", "l96", lag, "4D-Var", "alpha=$α", seed, FourDVar(α * BC96; window=lag), twin96))
        end
    end
    return jobs
end
smoother() = save_table("smoother", HEADER_F, run_all(smoother_jobs()))

"""観測演算子。値の範囲と誤差は、どれも気候学的なばらつきが誤差より十分大きくなるように選んだ。"""
const OPERATORS = (("linear", identity, 1.0), ("abs", abs, 1.0), ("square", x -> x^2 / 10, 1.0), ("exp", x -> exp(x / 4), 0.5))
function twin96_operator(seed, f, σo)
    rng = Xoshiro(seed)
    return make_twin(MODEL96; nsteps=NSTEPS96, obs_interval=1, obs=NonlinearObs(f, 40; σo), x_init=8.0 .+ randn(rng, 40), σb0=1.0, rng)
end
function nonlinear_jobs()
    jobs = Any[]
    m = 20
    for (lab, f, σo) in OPERATORS, seed in SEEDS
        mk(s) = twin96_operator(s, f, σo)
        for ρ in (1.01, 1.02, 1.05, 1.1, 1.2, 1.4), r in (2.0, 4.0, 6.0, 8.0, 12.0)
            for (name, meth) in (("LETKF", LETKF(; m, inflation=ρ, loc_radius=r)), ("EAKF", EAKF(; m, inflation=ρ, loc_radius=r)),
                                 ("RHF", RHF(; m, inflation=ρ, loc_radius=r)))
                push!(jobs, ("nonlinear", "operator", lab, name, "infl=$ρ,r=$r", seed, meth, mk))
            end
        end
        for r in (2.0, 4.0, 6.0, 8.0, 12.0)
            push!(jobs, ("nonlinear", "operator", lab, "EnKF-N", "r=$r", seed, EnKF_N(; m, loc_radius=r), mk))
        end
        for j in (0.1, 0.2, 0.3), r in (1.0, 2.0, 4.0)
            push!(jobs, ("nonlinear", "operator", lab, "LPF", "jitter=$j,r=$r", seed, LocalParticleFilter(; n=100, jitter=j, loc_radius=r), mk))
        end
        for α in (0.002, 0.005, 0.01, 0.02, 0.05, 0.1)
            push!(jobs, ("nonlinear", "operator", lab, "4D-Var", "alpha=$α", seed, FourDVar(α * BC96; window=4), mk))
        end
    end
    # 観測間隔を延ばすと、モデルの非線形性で予報の分布が正規分布から外れる（Lorenz-63、線形の観測）
    for k in (8, 16, 25, 50), seed in SEEDS
        mk(s) = twin(s; obs_interval=k)
        for ρ in (1.0, 1.02, 1.05, 1.1, 1.2, 1.4, 1.7)
            push!(jobs, ("nonlinear", "interval", k, "ETKF", "infl=$ρ", seed, ETKF(; m=40, inflation=ρ), mk),
                  ("nonlinear", "interval", k, "EAKF", "infl=$ρ", seed, EAKF(; m=40, inflation=ρ), mk),
                  ("nonlinear", "interval", k, "RHF", "infl=$ρ", seed, RHF(; m=40, inflation=ρ), mk))
        end
        for j in (0.05, 0.1, 0.2, 0.3, 0.5)
            push!(jobs, ("nonlinear", "interval", k, "PF", "jitter=$j", seed, ParticleFilter(; n=300, jitter=j), mk))
        end
    end
    return jobs
end
nonlinear() = save_table("nonlinear", HEADER_F, run_all(nonlinear_jobs()))

"""解き直しを加えた LETKF：観測間隔を変え、メンバー数を 2 倍にした LETKF（モデルの計算量が同じ）とも比べる。"""
function twin96_interval(seed, k)
    rng = Xoshiro(seed)
    return make_twin(MODEL96; nsteps=RESOLVE_NOBS * k, obs_interval=k, obs=LinearObs(40; σo=1.0), x_init=8.0 .+ randn(rng, 40), σb0=1.0, rng)
end
const RESOLVE_NOBS = 1000                               # 観測の回数（間隔によらず同じにする）
function resolve_jobs()
    jobs = Any[]
    for k in (1, 2, 4, 6), seed in SEEDS
        mk(s) = twin96_interval(s, k)
        for ρ in (1.02, 1.05, 1.1, 1.2, 1.35, 1.5), r in (3.0, 5.0, 7.0, 9.0, 12.0)
            push!(jobs, ("resolve", "l96", k, "LETKF", "infl=$ρ,r=$r", seed, LETKF(; m=10, inflation=ρ, loc_radius=r), mk),
                  ("resolve", "l96", k, "LETKF (2m)", "infl=$ρ,r=$r", seed, LETKF(; m=20, inflation=ρ, loc_radius=r), mk),
                  ("resolve", "l96", k, "LETKF+1", "infl=$ρ,r=$r", seed, ResolveLETKF(; m=10, inflation=ρ, loc_radius=r), mk))
        end
    end
    for k in (4, 8, 16, 24), seed in SEEDS               # Lorenz-63 は空間構造がないので局所化しない
        mk(s) = twin(s; obs_interval=k, nsteps=max(NSTEPS, RESOLVE_NOBS * k))
        for ρ in (1.0, 1.02, 1.05, 1.1, 1.2, 1.35, 1.5)
            push!(jobs, ("resolve", "l63", k, "LETKF", "infl=$ρ", seed, ETKF(; m=10, inflation=ρ), mk),
                  ("resolve", "l63", k, "LETKF (2m)", "infl=$ρ", seed, ETKF(; m=20, inflation=ρ), mk),
                  ("resolve", "l63", k, "LETKF+1", "infl=$ρ", seed, ResolveLETKF(; m=10, inflation=ρ), mk),
                  ("resolve", "l63", k, "IEnKF", "infl=$ρ", seed, IEnKF(; m=10, inflation=ρ), mk))
        end
    end
    return jobs
end
resolve() = save_table("resolve", HEADER_F, run_all(resolve_jobs()))

const TRUTH2 = Lorenz96TwoScale()                       # 真値：2 スケール（K=8, J=32, F=20）
const MODEL8 = Lorenz96(n=8, F=20.0, dt=0.05)           # 予報モデル：速い変数を無視した 1 スケール
const BC8 = climatology_cov(MODEL8; nsamples=3000)
function twin_modelerror(seed; model=MODEL8)
    rng = Xoshiro(seed)
    x_init = DAMethods.default_x0(TRUTH2) .+ 0.1 .* randn(rng, DAMethods.state_dim(TRUTH2))
    return make_twin(model; truth_model=TRUTH2, nsteps=NSTEPS96, obs_interval=1, obs=LinearObs(8; σo=1.0), x_init, σb0=1.0, rng)
end
function modelerror_jobs()
    twins = Dict(s => twin_modelerror(s) for s in SEEDS)
    mk(s) = twins[s]
    jobs = Any[]
    m = 20
    αs = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2)
    infl = (1.05, 1.1, 1.2, 1.4, 1.7, 2.0, 2.5, 3.0, 4.0, 5.0)
    for seed in SEEDS
        for ρ in infl
            push!(jobs, ("modelerror", "window", 1, "ETKF", "infl=$ρ", seed, ETKF(; m, inflation=ρ), mk))
        end
        for w in (1, 2, 4, 8)
            for α in αs
                push!(jobs, ("modelerror", "window", w, "4D-Var", "alpha=$α", seed, FourDVar(α * BC8; window=w), mk))
                for q in (0.001, 0.003, 0.01, 0.03)
                    push!(jobs, ("modelerror", "window", w, "Weak 4D-Var", "alpha=$α,q=$q", seed, WeakFourDVar(α * BC8, q * BC8; window=w), mk))
                end
            end
            for ρ in infl
                push!(jobs, ("modelerror", "window", w, "4DEnVar", "infl=$ρ", seed, FourDEnVar(; m, inflation=ρ, window=w), mk),
                      ("modelerror", "window", w, "EnKS", "infl=$ρ", seed, EnKS(; m, inflation=ρ, lag=w), mk),
                      ("modelerror", "window", w, "IEnKS", "infl=$ρ", seed, IEnKS(; m, inflation=ρ, lag=w), mk))
            end
        end
    end
    return jobs
end
modelerror() = save_table("modelerror", HEADER_F, run_all(modelerror_jobs()))

"""最大リヤプノフ指数（モデル時間あたり）。"""
function lyapunov_exponent(model; nblocks=3000, block=10)
    x = forecast(model, DAMethods.default_x0(model) .+ 0.1, 1000)
    δ, s = normalize(randn(Xoshiro(1), state_dim(model))), 0.0
    for _ in 1:nblocks
        δ = tl_forecast(model, x, δ, block)
        x = forecast(model, x, block)
        s += log(norm(δ)); δ = normalize(δ)
    end
    return s / (nblocks * block * model.dt)
end

function noisy()
    model = Lorenz63(dt=0.02)
    λ = lyapunov_exponent(model)
    rows, lk = Vector{Any}[], ReentrantLock()
    T = 4000
    rf, rc = RandomFeatures(ridge=1e-6), ESN(n=200, ridge=1e-6)
    tests = [trajectory(model, forecast(model, [1.0, 2.0, 20.0] .+ randn(Xoshiro(500 + s), 3), 2000), 12000) for s in SEEDS]
    jobs = [(σ, seed, k) for σ in (0.1, 0.2, sqrt(0.2), 1.0) for seed in SEEDS for k in 1:7]
    Threads.@threads :dynamic for (σ, seed, k) in shuffle(Xoshiro(0), jobs)
        rng = Xoshiro(100 + seed)
        X = trajectory(model, forecast(model, [1.0, 2.0, 20.0] .+ randn(rng, 3), 1000), T)
        Y = X + σ .* randn(rng, size(X))
        f, name = if k == 1
            train_forecaster(rf, X, model.dt), "RF (noise-free data)"
        elseif k == 2
            train_forecaster(rf, Y, model.dt), "RF"
        elseif k == 3
            train_forecaster_iterative(rf, Y, model.dt; σo=σ, niter=5, inflation=1.2), "RF+DA"
        elseif k == 4
            train_forecaster_rafda(rf, Y, model.dt; σo=σ, γ=0.1, inflation=1.02), "RAFDA"
        elseif k == 5
            train_forecaster(rc, X, model.dt), "RC (noise-free data)"
        elseif k == 6
            train_forecaster(rc, Y, model.dt), "RC"
        else
            train_forecaster_iterative(rc, Y, model.dt; σo=σ, niter=5, inflation=1.2), "RC+DA"
        end
        v = forecast_skill(f, tests[seed]; nlead=800, nstart=60).valid
        lock(() -> push!(rows, Any[name, round(σ; digits=3), seed, mean(v), mean(v) * λ, f.train_time]), lk)
    end
    save_table("noisy", ["method", "sigma", "seed", "valid", "valid_lyapunov", "train_time"], sort(rows; by=r -> string.(r[1:3])))
end

"""物理モデルだけの予測を `forecast_skill` に渡すための入れ物。"""
struct ModelOnly{M}
    model::M
    dt::Float64
end
DAMethods.forecast(f::ModelOnly, H::AbstractArray{<:Real,3}, n::Integer) =
    cat((trajectory(f.model, H[:, end, j], n) for j in axes(H, 3))...; dims=3)

function hybrid()
    rows, da, lk = Vector{Any}[], Vector{Any}[], ReentrantLock()
    # (a) Lorenz-63：パラメータ ρ が 5% ずれた物理モデル
    m63, bad = Lorenz63(), Lorenz63(ρ=28 * 1.05)
    λ63 = lyapunov_exponent(m63)
    test63 = [trajectory(m63, forecast(m63, [1.0, 2.0, 20.0] .+ randn(Xoshiro(500 + s), 3), 2000), 20000) for s in SEEDS]
    train63 = [trajectory(m63, forecast(m63, [1.0, 2.0, 20.0] .+ randn(Xoshiro(100 + s), 3), 1000), 10000) for s in SEEDS]
    # (b) 2 スケール Lorenz-96：速い変数を無視した物理モデル。学習データは遅い変数だけ
    slow(s, n) = begin
        x0 = DAMethods.default_x0(TRUTH2) .+ 0.1 .* randn(Xoshiro(s), state_dim(TRUTH2))
        trajectory(TRUTH2, forecast(TRUTH2, x0, 5000), 10n)[1:8, 1:10:end]
    end
    test8 = [slow(500 + s, 6000) for s in SEEDS]
    train8 = [slow(100 + s, 10000) for s in SEEDS]
    λ8 = lyapunov_exponent(MODEL8)          # 時間の換算には 1 スケールモデルの値を使う
    twins = [twin_modelerror(s) for s in SEEDS]
    skill!(case, name, n, seed, f, X, nlead, nstart, λ) = begin
        v = forecast_skill(f, X; nlead, nstart).valid
        lock(() -> push!(rows, Any[name, case, n, seed, mean(v), mean(v) * λ]), lk)
    end
    da!(name, seed, meth, par) = begin
        e = twins[seed]
        x = try mean_rmse(assimilate(meth, e; rng=Xoshiro(1000 + seed)), e; skip=SKIP) catch; NaN end
        lock(() -> push!(da, Any[name, "l96", 0, par, seed, isfinite(x) && x < 1e3 ? x : NaN]), lk)
    end
    ns = (300, 1000, 3000, 10000)
    jobs = vcat([(c, n, s, k) for c in ("l63", "l96") for n in ns for s in SEEDS for k in 1:2], [(c, 0, s, 3) for c in ("l63", "l96") for s in SEEDS])
    infl = (1.05, 1.1, 1.2, 1.4, 1.7, 2.0, 2.5, 3.0)
    # Lorenz-96 の長い学習データの仕事だけが重いので、順番を混ぜてスレッドの間でならす
    Threads.@threads :dynamic for (c, n, s, k) in shuffle(Xoshiro(0), jobs)
        l63 = c == "l63"
        λ, X, nlead, nstart = l63 ? (λ63, test63[s], 2000, 50) : (λ8, test8[s], 200, 100)
        phys = l63 ? bad : MODEL8
        if k == 3
            skill!(c, "Model only", 0, s, ModelOnly(phys, phys.dt), X, nlead, nstart, λ)
            l63 || foreach(ρ -> da!("Model only", s, ETKF(; m=20, inflation=ρ), ρ), infl)
            continue
        end
        D = (l63 ? train63 : train8)[s][:, 1:n+1]
        meth = l63 ? ESN(ridge=1e-9) : ESN(n=300, spectral_radius=0.4, ridge=1e-6)
        f = train_forecaster(meth, D, phys.dt; stencil=l63 ? nothing : 2, physics=k == 2 ? phys : nothing, rng=Xoshiro(s))
        skill!(c, k == 2 ? "Hybrid" : "RC", n, s, f, X, nlead, nstart, λ)
        !l63 && n == maximum(ns) && foreach(ρ -> da!(k == 2 ? "Hybrid" : "RC", s, ForecasterETKF(f; m=20, inflation=ρ), ρ), infl[1:6])
    end
    save_table("hybrid", ["method", "case", "ntrain", "seed", "valid", "valid_lyapunov"], sort(rows; by=r -> string.(r[1:4])))
    save_table("hybrid_da", ["method", "case", "ntrain", "inflation", "seed", "rmse"], sort(da; by=r -> string.(r[1:5])))
end

const EXPERIMENTS = Dict("resolve" => resolve, "smoother" => smoother, "nonlinear" => nonlinear, "modelerror" => modelerror, "noisy" => noisy, "hybrid" => hybrid)
if abspath(PROGRAM_FILE) == @__FILE__
for name in (isempty(ARGS) ? ["smoother", "nonlinear", "modelerror", "noisy", "hybrid", "resolve"] : ARGS)
    t = @elapsed EXPERIMENTS[name]()
    @info @sprintf("%s done in %.0f s", name, t)
end
end
