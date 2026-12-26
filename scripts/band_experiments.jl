# 観測を低周波と高周波に分けて学習すると予測がよくなるかを調べる実験
#
#   julia --project=scripts scripts/band_experiments.jl            # 全部（4 プロセスで約 1 時間半）
#   NPROCS=8 julia --project=scripts scripts/band_experiments.jl   # プロセス数を変える
#   julia --project=scripts scripts/band_experiments.jl tune|test|leak   # 一部だけ（この順に実行する）
#
# 真値は 2 スケール Lorenz-96（K=8, J=32）。0.02 時間単位ごとの 8 個の値を観測し、その時系列だけから学習する。
#   clean   遅い変数 X_k（ノイズなし）
#   mixed   X_k に速い変数を 1 つ加えた X_k + Y_{16,k}（ノイズなし。1 地点の観測に細かい変動が乗る状況）
#   noisy   X_k に標準偏差 1.5 のノイズ（X_k の標準偏差 5.1 の約 3 割）
# 学習のしかた：
#   none     分割なし
#   delay    分割せず、d ステップ前の値を入力に加える（入力の数を joint とそろえた対照）
#   joint    低周波と高周波を並べて入力する（BandSplit）
#   sum      低周波と高周波を別々に予測して足す（train_band_forecaster）
#   lowpass  高周波を捨てて学習する（train_lowpass_forecaster）
# パラメータは評価とは別のシード（101, 102）で格子を走査して選び、評価はシード 1〜10 で行う。
# leak は、分割に予測開始後の値も使ってしまった場合の見かけの精度（選んだパラメータのまま、分け方だけを変える）。
# 出力：results/bands_{tune,test,curve,leak}.csv
using Distributed
nprocs() == 1 && addprocs(parse(Int, get(ENV, "NPROCS", "4")); exeflags="--project=$(Base.active_project())")

@everywhere begin
    using DAMethods, LinearAlgebra, Random, Statistics
    BLAS.set_num_threads(1)

    const TRUTH = Lorenz96TwoScale()
    const EVERY = 4                              # 観測間隔（モデルのステップ数）
    const DT = EVERY * TRUTH.dt
    const NTRAIN, NTEST = 10000, 6000
    const NLEAD, NSTART, HISTORY = 200, 60, 200
    const σO = Dict("clean" => 0.0, "mixed" => 0.0, "noisy" => 1.5)

    const CACHE = Dict{Int,Matrix{Float64}}()
    function series(seed)                        # 観測間隔ごとの全変数の軌道
        length(CACHE) > 6 && empty!(CACHE)
        get!(CACHE, seed) do
            x0 = DAMethods.default_x0(TRUTH) .+ 0.01 .* randn(Xoshiro(seed), state_dim(TRUTH))
            trajectory(TRUTH, forecast(TRUTH, x0, 4000), EVERY * (max(NTRAIN, NTEST)))[:, 1:EVERY:end]
        end
    end

    """観測する量の真値と、ノイズを加えた観測。"""
    function observed(cond, seed, n)
        S = view(series(seed), :, 1:n+1)
        K, J = TRUTH.K, TRUTH.J
        X = S[1:K, :]
        cond == "mixed" && (X .+= S[K+16:J:end, :])
        return X, X .+ σO[cond] .* randn(Xoshiro(7000 + seed), size(X))
    end
    training(cond, seed) = observed(cond, 1000 + seed, NTRAIN)[2]
    testing(cond, seed) = observed(cond, 2000 + seed, NTEST)

    # パラメータ：method, arm, scale（cutoff または遅れ、ステップ数）, a, b, c（手法のパラメータ）
    base_method(j) = j.method == "RC" ? ESN(ridge=j.a, input_scale=j.b, spectral_radius=j.c) : LSTM(noise=j.a)
    weights(j) = j.arm == "delay" ? delay_weights(Int(j.scale)) : window_fft_weights(2Int(j.scale), j.scale)

    function train(j, Y)
        m = base_method(j)
        kw = (stencil=2, rng=Xoshiro(100 + j.seed))
        j.arm == "none" && return train_forecaster(m, Y, DT; kw...)
        j.arm == "sum" && return train_band_forecaster(m, Y, DT; weights=weights(j), kw...)
        j.arm == "lowpass" && return train_lowpass_forecaster(m, Y, DT; cutoff=j.scale, kw...)
        return train_forecaster(BandSplit(m; weights=weights(j)), Y, DT; kw...)
    end

    function evaluate(f, cond, seed)
        X, Y = testing(cond, seed)
        s = forecast_skill(f, Y; nlead=NLEAD, nstart=NSTART, history=HISTORY, dt=DT, truth=X)
        return mean(s.valid), s.rmse
    end
    function run_job(j)
        v, r = try
            evaluate(train(j, training(j.cond, j.seed)), j.cond, j.seed)
        catch err        # 学習や予測が発散したとき
            err isa Union{ArgumentError,LinearAlgebra.LAPACKException,PosDefException} || rethrow()
            NaN, fill(NaN, NLEAD + 1)
        end
        return (; j..., valid=v, rmse=r)
    end

    """分け終わった帯域を直接使う予測。`forecast_skill` には [低周波; 高周波] を縦に並べた履歴を渡す。"""
    struct Presplit{F}
        f::F
    end
    function DAMethods.forecast(p::Presplit, H::AbstractArray{<:Real,3}, n::Integer)
        k = size(H, 1) ÷ 2
        P = p.f isa DAMethods.LowpassForecaster ? forecast(p.f.forecaster, H[1:k, :, :], n) :
            forecast(p.f, H[1:k, :, :], H[k+1:2k, :, :], n)
        return P
    end
    """leak = true：評価期間の全体を一度に分ける（未来が混ざる）。false：予測開始時刻までだけを分ける。"""
    function run_leak(j)
        Y = training(j.cond, j.seed)
        X, Yt = testing(j.cond, j.seed)
        kw = (stencil=2, rng=Xoshiro(100 + j.seed))
        f = j.arm == "lowpass" ? train(j, Y) :
            train_band_forecaster(base_method(j), split_bands_full(Y, j.scale)..., DT; weights=weights(j), kw...)
        starts = round.(Int, range(HISTORY, size(Yt, 2) - NLEAD; length=NSTART))
        clim = sqrt(sum(var(X; dims=2)))
        full = split_bands_full(Yt, j.scale)
        map((true, false)) do leak
            hist = map(starts) do s
                r = s-HISTORY+1:s
                leak ? vcat(full[1][:, r], full[2][:, r]) : vcat(split_bands_full(Yt[:, r], j.scale)...)
            end
            P = forecast(Presplit(f), cat(hist...; dims=3), NLEAD)
            E2 = reduce(hcat, [vec(sum(abs2, P[:, :, k] .- X[:, s:s+NLEAD]; dims=1)) for (k, s) in enumerate(starts)])
            valid = mean(c -> (i = findfirst(v -> !(sqrt(v) <= 0.4clim), c); (i === nothing ? NLEAD : max(i - 1, 0)) * DT), eachcol(E2))
            (; j..., leak, valid, rmse=vec(sqrt.(mean(E2; dims=2) ./ size(X, 1))))
        end
    end
end

using DelimitedFiles, Printf
const OUT = joinpath(@__DIR__, "..", "results")
const CONDS = ("clean", "mixed", "noisy")
const ARMS = ("none", "delay", "joint", "sum", "lowpass")
const KEYS = ["cond", "method", "arm", "scale", "a", "b", "c", "seed"]
scales(arm) = arm == "none" ? (0,) : arm == "delay" ? (2, 5, 10) : arm == "lowpass" ? (6, 10, 16) : (10, 20, 40)
# lowpass は学習データがなめらかで過学習しやすいので、予備実験をもとに正則化を強めた範囲を走査する
grid(method, arm) = method == "RC" ?
    [(a, b, c) for a in (arm == "lowpass" ? (1e-6, 1e-4) : (1e-9, 1e-7))
     for b in (arm == "lowpass" ? (0.1, 0.3, 1.0) : (0.03, 0.1, 0.3)) for c in (0.2, 0.5)] :
    [(a, 0.0, 0.0) for a in (arm == "lowpass" ? (0.03, 0.1) : (0.0, 0.03))]
clean(x) = isfinite(x) && abs(x) < 1e6 ? x : NaN

save(name, header, rows) = open(joinpath(OUT, "bands_$name.csv"), "w") do io
    writedlm(io, permutedims(header), ',')
    writedlm(io, permutedims(reduce(hcat, rows)), ',')
end
load(name) = (d = readdlm(joinpath(OUT, "bands_$name.csv"), ','; header=true)[1]; collect(eachrow(d)))
keyvals(r) = Any[getproperty(r, Symbol(k)) for k in KEYS]

"""各プロセスに 1 つずつジョブを渡し、進み具合を表示しながら実行する。"""
function run_all(f, jobs, label)
    n, t0, pool = Ref(0), time(), WorkerPool(workers())
    return asyncmap(jobs; ntasks=nworkers()) do j
        r = remotecall_fetch(f, pool, j)
        n[] += 1
        if n[] % 40 == 0
            @info @sprintf("%s: %d / %d (%.0f s)", label, n[], length(jobs), time() - t0)
            flush(stderr)          # ファイルに書き出すときも途中経過が見えるようにする
        end
        r
    end
end

function tune()
    jobs = [(; cond, method, arm, scale, a, b, c, seed) for seed in (101, 102) for method in ("LSTM", "RC")
            for cond in CONDS for arm in ARMS for scale in scales(arm) for (a, b, c) in grid(method, arm)]
    rows = run_all(run_job, jobs, "tune")
    save("tune", [KEYS; "valid"], [Any[keyvals(r); r.valid] for r in rows])
end

"""検証用シードの平均の有効予測時間が最も長いパラメータ。"""
function tuned(cond, method, arm)
    rows = filter(r -> r[1] == cond && r[2] == method && r[3] == arm, load("tune"))
    ps = unique([r[4:7] for r in rows])
    score(p) = (v = mean(r[9] for r in rows if r[4:7] == p); isfinite(v) ? v : -Inf)
    p = ps[argmax(score.(ps))]
    return (; cond, method, arm, scale=p[1], a=p[2], b=p[3], c=p[4])
end

function test()
    jobs = [(; tuned(cond, method, arm)..., seed) for method in ("LSTM", "RC") for seed in 1:10 for cond in CONDS for arm in ARMS]
    rows = run_all(run_job, jobs, "test")
    save("test", [KEYS; "valid"], [Any[keyvals(r); r.valid] for r in rows])
    save("curve", ["cond", "method", "arm", "seed", "lead", "rmse"],
         [Any[r.cond, r.method, r.arm, r.seed, l * 0.02, clean(r.rmse[l+1])] for r in rows for l in 0:4:200])
end

function leak()
    jobs = [(; tuned(cond, method, arm)..., seed) for method in ("LSTM", "RC") for seed in 1:5 for cond in ("clean", "noisy") for arm in ("sum", "lowpass")]
    rows = reduce(vcat, collect.(run_all(run_leak, jobs, "leak")))
    save("leak", [KEYS; "leak"; "valid"], [Any[keyvals(r); r.leak; r.valid] for r in rows])
end

const STAGES = Dict("tune" => tune, "test" => test, "leak" => leak)
foreach(s -> STAGES[s](), isempty(ARGS) ? ["tune", "test", "leak"] : ARGS)
