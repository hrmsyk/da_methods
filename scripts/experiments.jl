# 比較実験を実行し、結果を results/*.csv に保存する。
#
#   julia --project=scripts -t auto scripts/experiments.jl            # すべて
#   julia --project=scripts -t auto scripts/experiments.jl base cost  # 一部だけ
#
# 実験の種類
#   base     : 基準設定での各手法のパラメータ調整
#   interval : 観測間隔（4, 8, 16, 24 ステップ）
#   sigma    : 観測誤差の標準偏差（0.5, 1, √2, 2, 4）
#   partial  : 部分観測（x,y,z / x,z / x のみ）
#   ensemble : アンサンブル数（EnKF 系）と粒子数（PF）
#   window   : 4D-Var の同化窓の長さ
#   cost     : 計算時間（1 スレッドで逐次計測）
#   l96      : Lorenz-96（40 変数）での比較（局所化の効果を見る）
#
# 環境変数 ONLY_NEW=1 を付けると、後から追加した手法（NEW_METHODS）だけを実行し、
# 既存の CSV の該当手法の行を置き換える（既存手法の結果はそのまま残す）。
# ONLY_METHODS="Hybrid-EnVar" のように手法名を指定することもできる。
include(joinpath(@__DIR__, "common.jl"))
BLAS.set_num_threads(1)

const OUT = joinpath(@__DIR__, "..", "results")
mkpath(OUT)

const ONLY_NEW = get(ENV, "ONLY_NEW", "0") == "1"
# ONLY_METHODS="IEnKF,LPF" のように手法を指定すると、その手法だけを実行して既存の CSV に反映する
const ONLY_METHODS = filter(!isempty, split(get(ENV, "ONLY_METHODS", ""), ','))
const PARTIAL = ONLY_NEW || !isempty(ONLY_METHODS)
pick(names) = !isempty(ONLY_METHODS) ? [n for n in names if n in ONLY_METHODS] :
              ONLY_NEW ? [n for n in names if n in NEW_METHODS] : names

jobs_for(ex, st, val, names; kw=NamedTuple(), grid_kw=NamedTuple(), grid=method_grid) =
    [(ex, st, val, name, par, seed, meth, kw) for name in pick(names)
     for (par, meth) in grid(name; grid_kw...) for seed in SEEDS]

"""一部の手法だけを実行したときは、既存の CSV からその手法の行を除いて新しい行を足す。"""
function merge_rows(path, rows)
    (PARTIAL && isfile(path)) || return rows
    d = load_rows(path)
    done = Set(r[4] for r in rows)
    old = [Any[d[h][i] for h in HEADER] for i in eachindex(d["method"]) if !(d["method"][i] in done)]
    return vcat(old, rows)
end

function experiment(ex)
    jobs = if ex == "base"
        jobs_for("base", "base", 0, METHOD_ORDER)
    elseif ex == "interval"
        reduce(vcat, [jobs_for(ex, "obs_interval", k, METHOD_ORDER; kw=(obs_interval=k,)) for k in (4, 8, 16, 24)])
    elseif ex == "sigma"
        reduce(vcat, [jobs_for(ex, "sigma_o", σ, METHOD_ORDER; kw=(σo=σ,)) for σ in (0.5, 1.0, sqrt(2.0), 2.0, 4.0)])
    elseif ex == "partial"
        reduce(vcat, [jobs_for(ex, "observed", lab, METHOD_ORDER; kw=(idx=idx,))
                      for (lab, idx) in (("xyz", 1:3), ("xz", [1, 3]), ("x", [1]))])
    elseif ex == "ensemble"
        vcat(reduce(vcat, [jobs_for(ex, "members", m, ["EnKF-PO", "ETKF", "LETKF", "IEnKF", "EnKF-N", "Hybrid-EnVar"]; grid_kw=(m=m,))
                           for m in (3, 5, 10, 20, 40)]),
             # LPF は Lorenz-63 では局所化半径 ∞（= 毎回リサンプリングする PF）が最良になるので、ここでは PF だけを走査する
             reduce(vcat, [jobs_for(ex, "members", n, ["PF"]; grid_kw=(n=n,)) for n in (10, 30, 100, 300, 1000)]))
    elseif ex == "window"
        reduce(vcat, [jobs_for(ex, "window", w, ["4D-Var"]; grid_kw=(window=w,)) for w in (1, 2, 4, 8, 12)])
    elseif ex == "l96"
        jobs_for(ex, "l96", 0, METHOD_ORDER; grid=method_grid96)
    end
    isempty(jobs) && return @info "experiment $ex: nothing to run" 
    @info "experiment $ex: $(length(jobs)) runs on $(Threads.nthreads()) threads"
    t = @elapsed rows = run_jobs(jobs)
    path = joinpath(OUT, "$ex.csv")
    save_rows(path, merge_rows(path, rows))
    @info @sprintf("experiment %s done in %.0f s", ex, t)
end

"""
計算時間：基準実験で選ばれたパラメータを使い、1 スレッドで逐次に測る。
コンパイル時間を除くため、各手法を一度実行してから計測する。
"""
function cost_experiment()
    base = load_rows(joinpath(OUT, "base.csv"))
    rows = Vector{Any}[]
    e0 = twin(99; nsteps=200)
    for name in METHOD_ORDER
        par = best_param(base, name)
        meth = Dict(method_grid(name))[par]
        assimilate(meth, e0)                       # ウォームアップ
        for seed in SEEDS
            e = twin(seed)
            r = assimilate(meth, e; rng=Xoshiro(1000 + seed))
            push!(rows, Any["cost", "base", 0, name, par, seed, mean_rmse(r, e; skip=SKIP),
                            isempty(r.spread) ? NaN : mean(r.spread[SKIP+1:end]), r.elapsed])
        end
        @info "cost $name ($par): $(median(Float64[r[end] for r in rows if r[4] == name])) s"
    end
    save_rows(joinpath(OUT, "cost.csv"), rows)
end

"""シード平均 RMSE が最小のパラメータ。"""
function best_param(d, name; setting=nothing)
    sel = [i for i in eachindex(d["method"]) if d["method"][i] == name &&
           (setting === nothing || d["value"][i] == setting)]
    pars = unique(d["param"][sel])
    score(p) = (v = Float64[d["rmse"][i] for i in sel if d["param"][i] == p]; any(isnan, v) ? Inf : mean(v))
    return pars[argmin(score.(pars))]
end

const ALL = ["base", "interval", "sigma", "partial", "ensemble", "window", "cost", "l96"]
for ex in (isempty(ARGS) ? ALL : ARGS)
    ex == "cost" ? cost_experiment() : experiment(ex)
end
