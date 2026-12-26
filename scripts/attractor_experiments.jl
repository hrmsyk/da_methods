# アトラクタの制約を使う手法（AUS、アトラクタへの射影、オートエンコーダ）の比較実験
#
#   julia --project=scripts -t auto scripts/attractor_experiments.jl            # すべて
#   julia --project=scripts -t auto scripts/attractor_experiments.jl aus        # 一部だけ
#
# 実験の種類（出力は results/attractor_*.csv）
#   lyapunov : リヤプノフ指数
#   aus      : EKF-AUS の方向の数、ETKF のメンバー数と RMSE（Lorenz-96 と Lorenz-63）
#   library  : 標本の数と、アトラクタ上の点から最も近い標本までの距離
#   projda   : 解析値の射影（Lorenz-63、4 つの観測条件）と、解析誤差のうちアトラクタに垂直な成分の割合
#   projfc   : 予測値の射影（Lorenz-63）
#   recon    : オートエンコーダと PCA の復元誤差
#   latent   : 低次元の座標の中での ETKF
#
# パラメータの調整と評価に同じシードを使っているので、値はやや楽観的である（common.jl の比較実験と同じ）。
include(joinpath(@__DIR__, "common.jl"))
BLAS.set_num_threads(1)

const OUT = joinpath(@__DIR__, "..", "results")
const FULL_L63 = AttractorLibrary(MODEL; nsamples=100_000)      # アトラクタからの距離を測るための細かい標本

save_table(name, header, rows) = open(joinpath(OUT, "attractor_$name.csv"), "w") do io
    writedlm(io, permutedims(header), ',')
    writedlm(io, permutedims(reduce(hcat, rows)), ',')
end

"""`jobs` の各要素に `f` をスレッド並列で適用し、返された行を `jobs` の順に並べる。"""
function pmap_rows(f, jobs)
    out = Vector{Any}(undef, length(jobs))
    Threads.@threads :dynamic for k in eachindex(jobs)
        out[k] = f(jobs[k])
    end
    return reduce(vcat, out)
end

"""RMSE。発散して計算できないときは NaN。"""
function score(meth, e, seed; skip=SKIP)
    r = try
        assimilate(meth, e; rng=Xoshiro(1000 + seed))
    catch err
        err isa Union{ArgumentError,LinearAlgebra.LAPACKException,SingularException,PosDefException,DomainError} || rethrow()
        return NaN
    end
    v = mean_rmse(r, e; skip)
    return isfinite(v) ? v : NaN
end

function lyapunov()
    rows = Vector{Any}[]
    for (lab, model, block) in (("Lorenz-63", MODEL, 5), ("Lorenz-96", MODEL96, 2))
        λ = lyapunov_spectrum(model; nblocks=20000, block)
        @info lab kaplan_yorke_dimension(λ) count(>(0.01), λ)
        append!(rows, [Any[lab, i, l] for (i, l) in enumerate(λ)])
    end
    save_table("lyapunov", ["model", "index", "exponent"], rows)
end

"""Lorenz-96 の双子実験。観測誤差と同じ大きさの初期誤差から始める。"""
function twin96_sigma(seed, σ; nsteps=NSTEPS96)
    rng = Xoshiro(seed)
    x_init = 8.0 .+ randn(rng, 40)
    return make_twin(MODEL96; nsteps, obs_interval=1, obs=LinearObs(40; σo=σ), x_init, σb0=σ, rng)
end

function aus()
    ρs = (1.0, 1.01, 1.02, 1.05, 1.1, 1.2)
    jobs = [("Lorenz-96", σ, name, k, ρ, s) for σ in (0.01, 0.1, 1.0) for name in ("EKF-AUS", "ETKF")
            for k in (10, 12, 13, 14, 15, 16, 18, 20, 24, 30, 40) for ρ in ρs for s in SEEDS]
    append!(jobs, [("Lorenz-63", σ, name, k, ρ, s) for σ in (0.1, sqrt(2.0)) for name in ("EKF-AUS", "ETKF")
                   for k in 1:3 for ρ in (1.002, 1.005, ρs...) for s in SEEDS])
    rows = pmap_rows(jobs) do (model, σ, name, k, ρ, s)
        e = model == "Lorenz-96" ? twin96_sigma(s, σ) : twin(s; σo=σ)
        # m 個のメンバーの摂動は m−1 次元を張るので、方向の数 k にそろえて m = k+1 とする
        meth = name == "EKF-AUS" ? EKF_AUS(m=k, inflation=ρ) : ETKF(m=k + 1, inflation=ρ)
        [Any[model, σ, name, k, ρ, s, score(meth, e, s)]]
    end
    save_table("aus", ["model", "sigma_o", "method", "directions", "inflation", "seed", "rmse"], rows)
end

function library()
    jobs = [(lab, n, s) for lab in ("Lorenz-63", "Lorenz-96") for n in (100, 300, 1000, 3000, 10000, 30000) for s in SEEDS]
    rows = pmap_rows(jobs) do (lab, n, s)
        model = lab == "Lorenz-63" ? MODEL : MODEL96
        interval = lab == "Lorenz-63" ? 10 : 4
        lib = AttractorLibrary(model; nsamples=n, interval, rng=Xoshiro(s))
        x0 = forecast(model, DAMethods.default_x0(model) .+ randn(Xoshiro(500 + s), state_dim(model)), 2000)
        T = trajectory(model, x0, 20000)[:, 1:50:end]
        [Any[lab, n, s, median(attractor_distance(lib, T)) / sqrt(sum(var(T; dims=2)))]]
    end
    save_table("library", ["model", "nsamples", "seed", "distance"], rows)
end

const CONDITIONS = (("base", (;)), ("x only", (idx=[1],)), ("interval 24", (obs_interval=24,)), ("sigma 4", (σo=4.0,)))

"""解析誤差の 2 乗のうち、真値での接平面に垂直な成分の割合（観測時刻のみ）。等方的なら 1/3。"""
function normal_fraction(r, e)
    steps = filter(>(SKIP), e.obs_steps) .+ 1
    num = den = 0.0
    for j in steps
        xt = e.xt[:, j]
        N = FULL_L63.X[:, DAMethods.knn(FULL_L63.tree, xt, 20)[1]]
        n = eigen(Symmetric(cov(N; dims=2))).vectors[:, 1]
        d = r.xa[:, j] - xt
        num += dot(n, d)^2
        den += dot(d, d)
    end
    return num / den
end

function projda()
    libs = Dict(tol => AttractorLibrary(MODEL; nsamples=20000, tol) for tol in (0.0, 0.3, 1.0))
    grids = Dict("3D-Var" => [("alpha=$α", ThreeDVar(α * BC)) for α in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2)],
                 "ETKF" => [("infl=$ρ", ETKF(m=10, inflation=ρ)) for ρ in (1.0, 1.02, 1.05, 1.1, 1.2, 1.4)])
    jobs = [(c, name, par, tol, s) for c in CONDITIONS for name in ("3D-Var", "ETKF") for par in grids[name]
            for tol in (-1.0, 0.0, 0.3, 1.0) for s in SEEDS]            # tol = −1 は射影なし
    rows = pmap_rows(jobs) do ((cond, kw), name, (par, meth), tol, s)
        e = twin(s; kw...)
        m = tol < 0 ? meth : ProjectedDA(meth, libs[tol])
        r = assimilate(m, e; rng=Xoshiro(1000 + s))
        v = mean_rmse(r, e; skip=SKIP)
        [Any[cond, name, tol, par, s, isfinite(v) ? v : NaN, isfinite(v) ? normal_fraction(r, e) : NaN]]
    end
    save_table("projda", ["condition", "method", "tol", "param", "seed", "rmse", "normal_fraction"], rows)
end

function projfc()
    λ1 = lyapunov_spectrum(MODEL; k=1, nblocks=10000, block=5)[1]
    methods = [VAR(p=20), Analog(k=20), NVAR(p=2, degree=2), ESN(), MLP()]
    jobs = [(m, n, s) for m in reverse(methods) for n in (1000, 3000, 10000) for s in SEEDS]
    rows = pmap_rows(jobs) do (method, n, s)
        # 射影の標本には、予測モデルの学習データそのものを使う（余分な情報を与えない）
        x0 = forecast(MODEL, DAMethods.default_x0(MODEL) .+ randn(Xoshiro(100 + s), 3), 1000)
        X = trajectory(MODEL, x0, n)
        f = train_forecaster(method, X, MODEL.dt; rng=Xoshiro(100 + s))
        x1 = forecast(MODEL, DAMethods.default_x0(MODEL) .+ randn(Xoshiro(500 + s), 3), 2000)
        Xt = trajectory(MODEL, x1, 20000)
        H = cat((Xt[:, i-199:i] for i in 500:1000:19500)...; dims=3)
        map((-1.0, 0.0, 1.0)) do tol
            g = tol < 0 ? f : ProjectedForecaster(f, AttractorLibrary(X; tol))
            valid = mean(forecast_skill(g, Xt; nlead=2000, nstart=20).valid) * λ1
            P = forecast(g, H, 3000)[:, 2001:20:end, :]           # 20〜30 時間単位先
            d = [attractor_distance(FULL_L63, P[:, t, j]) for t in axes(P, 2), j in axes(P, 3)]
            Any[f.name, n, tol, s, valid, mean(d .> 5)]           # 5 はアトラクタの広がり（標準偏差 8〜9）の半分強
        end |> collect
    end
    save_table("projfc", ["method", "ntrain", "tol", "seed", "valid_lyapunov", "off_attractor"], rows)
end

"""学習用と検証用の標本（初期値を変えた別々の軌道）。"""
function samples(model, seed, n, interval)
    x0 = forecast(model, DAMethods.default_x0(model) .+ randn(Xoshiro(seed), state_dim(model)), 2000)
    return trajectory(model, x0, (n - 1) * interval)[:, 1:interval:end]
end
const AE63 = Autoencoder(hidden=(64, 64), iterations=10000)
const AE96 = Autoencoder(hidden=(128,), iterations=10000)
with_latent(a, d; hidden=a.hidden) = Autoencoder(; latent=d, hidden, iterations=a.iterations)

function recon()
    jobs = vcat([("Lorenz-96", k, d, s) for d in (14, 20, 24, 28, 32, 36, 39) for k in ("Autoencoder", "PCA") for s in 1:3],
                [("Lorenz-63", k, d, s) for d in 1:3 for k in ("Autoencoder", "PCA") for s in 1:3])
    rows = pmap_rows(jobs) do (lab, kind, d, s)
        model, cfg, n, interval = lab == "Lorenz-63" ? (MODEL, AE63, 20000, 5) : (MODEL96, AE96, 40000, 4)
        X, Xt = samples(model, 100 + s, n, interval), samples(model, 500 + s, 4000, interval)
        ae = train_autoencoder(with_latent(cfg, d; hidden=kind == "PCA" ? () : cfg.hidden), X; rng=Xoshiro(s))
        [Any[lab, kind, d, s, sqrt(mean(abs2, reconstruct(ae, Xt) .- Xt)), sqrt(mean(var(Xt; dims=2))), ae.train_time]]
    end
    save_table("recon", ["model", "kind", "latent", "seed", "rmse", "sd", "train_time"], rows)
end

function latent()
    ρs = (1.0, 1.02, 1.05, 1.1, 1.2, 1.4, 2.0)
    aes = Dict{Any,Any}()
    lk = ReentrantLock()
    keys_ = [("Lorenz-63", 2, false), ("Lorenz-63", 2, true), ("Lorenz-63", 3, false), ("Lorenz-96", 28, false), ("Lorenz-96", 36, false)]
    Threads.@threads :dynamic for key in reverse(keys_)
        lab, d, pca = key
        model, cfg, n, interval = lab == "Lorenz-63" ? (MODEL, AE63, 20000, 5) : (MODEL96, AE96, 40000, 4)
        ae = train_autoencoder(with_latent(cfg, d; hidden=pca ? () : cfg.hidden), samples(model, 101, n, interval); rng=Xoshiro(1))
        lock(() -> aes[key] = ae, lk)
    end
    X = samples(MODEL, 101, 10001, 1)
    f = Dict(d => train_forecaster(ESN(), encode(aes[("Lorenz-63", d, false)], X), MODEL.dt) for d in 2:3)
    cases = Any[("Lorenz-63", "ETKF", ρ -> ETKF(m=10, inflation=ρ)),
                ("Lorenz-63", "PCA d=2", ρ -> LatentETKF(aes[("Lorenz-63", 2, true)]; m=10, inflation=ρ)),
                ("Lorenz-63", "AE d=2", ρ -> LatentETKF(aes[("Lorenz-63", 2, false)]; m=10, inflation=ρ)),
                ("Lorenz-63", "AE d=3", ρ -> LatentETKF(aes[("Lorenz-63", 3, false)]; m=10, inflation=ρ)),
                ("Lorenz-63", "AE d=2 + RC", ρ -> LatentETKF(aes[("Lorenz-63", 2, false)]; dynamics=f[2], m=10, inflation=ρ)),
                ("Lorenz-63", "AE d=3 + RC", ρ -> LatentETKF(aes[("Lorenz-63", 3, false)]; dynamics=f[3], m=10, inflation=ρ)),
                ("Lorenz-96", "ETKF", ρ -> ETKF(m=30, inflation=ρ)),
                ("Lorenz-96", "AE d=28", ρ -> LatentETKF(aes[("Lorenz-96", 28, false)]; m=30, inflation=ρ)),
                ("Lorenz-96", "AE d=36", ρ -> LatentETKF(aes[("Lorenz-96", 36, false)]; m=30, inflation=ρ))]
    rows = pmap_rows([(c, ρ, s) for c in cases for ρ in ρs for s in SEEDS]) do ((lab, name, make), ρ, s)
        e = lab == "Lorenz-63" ? twin(s) : twin96(s)
        [Any[lab, name, ρ, s, score(make(ρ), e, s)]]
    end
    save_table("latent", ["model", "method", "inflation", "seed", "rmse"], rows)
end

const PARTS = Dict("lyapunov" => lyapunov, "aus" => aus, "library" => library, "projda" => projda,
                   "projfc" => projfc, "recon" => recon, "latent" => latent)
for name in (isempty(ARGS) ? ["lyapunov", "aus", "library", "projda", "projfc", "recon", "latent"] : ARGS)
    t = @elapsed PARTS[name]()
    @info @sprintf("%s done in %.0f s", name, t)
end
