# データから学習する予測手法（AR, VAR, アナログ法, NVAR, RC, MLP, LSTM）の比較実験
#
#   julia --project=scripts -t auto scripts/forecast_experiments.jl            # Lorenz-63 と Lorenz-96
#   julia --project=scripts -t auto scripts/forecast_experiments.jl l63        # 片方だけ
#
# 学習データの長さとシード（学習データ・乱数・検証データをすべて変える）ごとに
#   1. 予測モデルを学習する
#   2. 学習に使っていない軌道の上で予測し、リード時間ごとの RMSE と有効予測時間を求める
#   3. 予報モデルの代わりに ETKF（Lorenz-96 では LETKF）に組み込み、比較実験の基準設定で同化する
# 出力：results/forecast_{curve,valid,da}_{l63,l96}.csv
#
# 学習データは誤差のないモデル軌道。各手法の設定（遅れの長さ、ノード数など）は、評価とは別のシードの
# 予備実験で手で選んだもので、学習データの長さによらず固定している。
include(joinpath(@__DIR__, "common.jl"))
BLAS.set_num_threads(1)

const OUT = joinpath(@__DIR__, "..", "results")

"""タンジェントモデルで求めた最大リヤプノフ指数（1 モデル時間あたり）。"""
function lyapunov_exponent(model; nblocks=5000, block=10)
    x = forecast(model, default_state(model), 1000)
    δ = normalize(randn(Xoshiro(1), state_dim(model)))
    s = 0.0
    for _ in 1:nblocks
        δ = tl_forecast(model, x, δ, block)
        x = forecast(model, x, block)
        s += log(norm(δ))
        δ = normalize(δ)
    end
    return s / (nblocks * block * model.dt)
end
default_state(model) = DAMethods.default_x0(model) .+ 0.1

const CASES = Dict(
    "l63" => (model=MODEL, nlead=2000, nstart=50, ntest=20000, ntrains=(1000, 3000, 10000, 30000), da_ntrains=(1000, 3000, 10000, 30000),
              methods=[(AR(p=20), nothing), (VAR(p=20), nothing), (Analog(k=20), nothing), (NVAR(p=2, degree=2), nothing),
                       (ESN(), nothing), (MLP(), nothing), (LSTM(noise=1e-3), nothing)],
              inflations=(1.0, 1.02, 1.05, 1.1, 1.2, 1.5, 2.0, 4.0), loc_radius=Inf, twin=twin),
    "l96" => (model=MODEL96, nlead=200, nstart=20, ntest=4000, ntrains=(1000, 3000, 10000), da_ntrains=(10000,),
              methods=[(AR(p=20), 2), (VAR(p=5), 2), (Analog(k=50), 2), (NVAR(p=1, degree=3), 3),
                       (ESN(spectral_radius=0.4), 2), (MLP(), 3), (LSTM(), 2)],
              inflations=(1.05, 1.1, 1.2, 1.5, 2.0), loc_radius=4.0, twin=twin96))

clean(x) = isfinite(x) && abs(x) < 1e6 ? x : NaN

function run_case(name)
    c = CASES[name]
    λ = lyapunov_exponent(c.model)
    @info @sprintf("%s: largest Lyapunov exponent = %.3f", name, λ)
    leads = unique(round.(Int, vcat(0:5, exp10.(range(log10(6), log10(c.nlead); length=60)))))
    curve, valid, da = Vector{Any}[], Vector{Any}[], Vector{Any}[]
    lk = ReentrantLock()
    # 検証用の軌道（シードごと）。学習データ（rng = 100 + seed）とは別の初期値から作る
    tests = map(SEEDS) do seed
        x0 = DAMethods.default_x0(c.model) .+ randn(Xoshiro(500 + seed), state_dim(c.model))
        trajectory(c.model, forecast(c.model, x0, 2000), c.ntest)
    end
    for (seed, X) in zip(SEEDS, tests)        # 基準：持続予報と気候値
        starts = round.(Int, range(200, size(X, 2) - c.nlead; length=c.nstart))
        for l in leads
            push!(curve, Any["Persistence", 0, seed, l * c.model.dt, sqrt(mean(abs2, X[:, starts .+ l] .- X[:, starts]))])
            push!(curve, Any["Climatology", 0, seed, l * c.model.dt, sqrt(mean(abs2, X[:, starts .+ l] .- mean(X; dims=2)))])
        end
    end
    jobs = [(m, st, n, seed) for (m, st) in reverse(c.methods) for n in reverse(c.ntrains) for seed in SEEDS]
    Threads.@threads :dynamic for (method, stencil, n, seed) in jobs
        f = train_forecaster(method, c.model; ntrain=n, stencil, rng=Xoshiro(100 + seed))
        s = forecast_skill(f, tests[seed]; nlead=c.nlead, nstart=c.nstart)
        rows_da = Vector{Any}[]
        if n in c.da_ntrains
            e = c.twin(seed)
            for ρ in c.inflations
                r = try
                    assimilate(ForecasterETKF(f; m=10, inflation=ρ, loc_radius=c.loc_radius), e; rng=Xoshiro(1000 + seed))
                catch       # 予測が発散して解析が計算できないとき
                    nothing
                end
                push!(rows_da, r === nothing ? Any[f.name, n, seed, ρ, NaN, NaN] :
                      Any[f.name, n, seed, ρ, clean(mean_rmse(r, e; skip=SKIP)), r.elapsed])
            end
        end
        lock(lk) do
            append!(curve, [Any[f.name, n, seed, l * f.dt, clean(s.rmse[l+1])] for l in leads])
            push!(valid, Any[f.name, n, seed, mean(s.valid), mean(s.valid) * λ, f.train_time])
            append!(da, rows_da)
        end
        @info @sprintf("%s %s n=%d seed=%d valid=%.2f train=%.1fs", name, f.name, n, seed, mean(s.valid), f.train_time)
    end
    # 基準：正しい予報モデルを使う ETKF / LETKF
    for seed in SEEDS, ρ in c.inflations
        meth = isinf(c.loc_radius) ? ETKF(m=10, inflation=ρ) : LETKF(m=10, inflation=ρ, loc_radius=c.loc_radius)
        e = c.twin(seed)
        r = assimilate(meth, e; rng=Xoshiro(1000 + seed))
        push!(da, Any["True model", 0, seed, ρ, clean(mean_rmse(r, e; skip=SKIP)), r.elapsed])
    end
    save(kind, header, rows) = open(joinpath(OUT, "forecast_$(kind)_$name.csv"), "w") do io
        writedlm(io, permutedims(header), ',')
        writedlm(io, permutedims(reduce(hcat, sort(rows; by=r -> string.(r[1:3])))), ',')
    end
    save("curve", ["method", "ntrain", "seed", "lead", "rmse"], curve)
    save("valid", ["method", "ntrain", "seed", "valid", "valid_lyapunov", "train_time"], valid)
    save("da", ["method", "ntrain", "seed", "inflation", "rmse", "time"], da)
end

foreach(run_case, isempty(ARGS) ? ["l63", "l96"] : ARGS)
