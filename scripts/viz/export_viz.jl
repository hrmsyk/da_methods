# 対話的な比較ページ（viz/index.html）用のデータを作るスクリプト
#
#   julia --project=. scripts/viz/export_viz.jl            # すべてのシナリオ
#   julia --project=. scripts/viz/export_viz.jl l63        # 一部だけ
#
# シナリオ（モデルと基準設定）ごとに、1 つずつパラメータを変えた設定で全手法を実行し、
#   viz/data/index.json                       シナリオ・設定・手法の一覧と平均 RMSE などのまとめ
#   viz/data/<シナリオ>/<設定>.json           真値・観測・各手法の推定値とスプレッドの時系列
# を書き出す。パラメータ調整済みの多数シード統計はステップ 3 の実験スクリプトで行うので、
# ここでは 1 シード・手で選んだ値で「挙動を眺める」ことを目的にする。

using DAMethods
using LinearAlgebra
using Random
using Statistics
using Printf

const OUTDIR = joinpath(@__DIR__, "..", "..", "viz", "data")

# ---------------- 最小限の JSON 書き出し（依存を増やさないため） ----------------
js(x::AbstractString) = "\"" * replace(x, "\\" => "\\\\", "\"" => "\\\"", "\n" => "\\n") * "\""
js(x::Symbol) = js(string(x))
js(x::Bool) = x ? "true" : "false"
js(x::Integer) = string(x)
js(x::Real) = isfinite(x) ? @sprintf("%.4g", x) : "null"
js(::Nothing) = "null"
js(x::AbstractVector) = "[" * join(js.(x), ",") * "]"
js(x::AbstractMatrix) = js([x[i, :] for i in axes(x, 1)])          # 行（変数）ごとの配列
js(x::NamedTuple) = "{" * join((js(string(k)) * ":" * js(v) for (k, v) in pairs(x)), ",") * "}"
js(x::AbstractDict) = "{" * join((js(string(k)) * ":" * js(v) for (k, v) in x), ",") * "}"
js(x::Tuple) = js(collect(x))

# 時系列の値は小数第 2 位で丸めて容量を抑える
r3(x) = round.(x; digits=2)

# ---------------- シナリオの定義 ----------------
"""
シナリオ：`base` が基準設定（NamedTuple）、`axes` が変えるパラメータとその値。
`make(cfg)` が (exp, methods, 予報モデル) を返す。
"""
struct Scenario
    key::String
    label::String
    description::String
    base::NamedTuple
    axes::Vector{Pair{Symbol,Vector}}
    labels::Dict{Symbol,String}
    make::Function
    nsteps::Int
    skip::Int
    stride::Int        # 時系列を書き出す間隔（モデルステップ）
end

const AXIS_LABELS = Dict(
    :obs_interval => "観測間隔（ステップ）",
    :σo => "観測誤差 σo",
    :obs_density => "観測する変数",
    :m => "アンサンブル数 m",
    :ρ => "L63 のパラメータ ρ",
    :F => "L96 の外力 F",
    :c => "2 スケールの時間スケール比 c",
)

# ---- Lorenz-63 ----
function make_l63(cfg)
    model = Lorenz63(; ρ=cfg.ρ)
    idx = cfg.obs_density == "x,y,z" ? (1:3) : cfg.obs_density == "x,z" ? [1, 3] : [1]
    obs = LinearObs(3; idx, σo=cfg.σo)
    exp = make_twin(model; nsteps=1500, obs_interval=cfg.obs_interval, obs, rng=Xoshiro(0))
    Bc = climatology_cov(model; nsamples=2000)
    methods = [FreeRun(), ThreeDVar(0.05Bc), FourDVar(0.05Bc; window=4), EKF(inflation=1.01),
               EnKF_PO(m=cfg.m, inflation=1.05), ETKF(m=cfg.m, inflation=1.05),
               LETKF(m=cfg.m, inflation=1.05, loc_radius=1.0), ParticleFilter(n=20cfg.m)]
    return exp, methods
end

const L63 = Scenario("l63", "Lorenz-63",
    "3 変数のカオス系。観測は x, y, z（または一部）を直接観測。",
    (obs_interval=8, σo=1.0, obs_density="x,y,z", m=10, ρ=28.0),
    [:obs_interval => [4, 8, 16, 32], :σo => [0.5, 1.0, 2.0], :obs_density => ["x,y,z", "x,z", "x"],
     :m => [5, 10, 20, 40], :ρ => [24.74, 28.0, 35.0]],
    AXIS_LABELS, make_l63, 1500, 300, 1)

# ---- Lorenz-96（40 変数） ----
function make_l96(cfg)
    model = Lorenz96(; n=40, F=cfg.F)
    every = cfg.obs_density == "全変数" ? 1 : cfg.obs_density == "1 つおき" ? 2 : 4
    obs = LinearObs(40; idx=1:every:40, σo=cfg.σo)
    exp = make_twin(model; nsteps=600, obs_interval=cfg.obs_interval, obs, rng=Xoshiro(0))
    Bc = climatology_cov(model; nsamples=2000)
    methods = [FreeRun(), ThreeDVar(0.1Bc), FourDVar(0.1Bc; window=4), EKF(inflation=1.05),
               EnKF_PO(m=cfg.m, inflation=1.15), ETKF(m=cfg.m, inflation=1.08),
               LETKF(m=cfg.m, inflation=1.05, loc_radius=4.0), ParticleFilter(n=50cfg.m)]
    return exp, methods
end

const L96 = Scenario("l96", "Lorenz-96（40 変数）",
    "周期境界の 40 変数モデル（dt=0.05 ≈ 6 時間）。空間構造があるので局所化の効果が見える。",
    (obs_interval=1, σo=1.0, obs_density="全変数", m=20, F=8.0),
    [:obs_interval => [1, 2, 4], :σo => [0.5, 1.0, 2.0], :obs_density => ["全変数", "1 つおき", "4 つおき"],
     :m => [10, 20, 40], :F => [6.0, 8.0, 10.0]],
    AXIS_LABELS, make_l96, 600, 100, 2)

# ---- 2 スケール L96 の真値 → 1 スケール L96 で予報（モデル誤差あり） ----
function make_l96_2s(cfg)
    truth = Lorenz96TwoScale(; K=8, J=32, F=20.0, c=cfg.c, dt=0.005)
    model = Lorenz96(; n=8, F=20.0, dt=0.05)
    every = cfg.obs_density == "全変数" ? 1 : 2
    obs = LinearObs(8; idx=1:every:8, σo=cfg.σo)
    exp = make_twin(model; truth_model=truth, nsteps=400, obs_interval=cfg.obs_interval,
                    obs, rng=Xoshiro(0), spinup=200)
    Bc = climatology_cov(model; nsamples=2000)
    # モデル誤差を補うため、インフレーションは大きめ（EKF は 1 モデルステップあたりの値）
    methods = [FreeRun(), ThreeDVar(0.05Bc), FourDVar(0.1Bc; window=2),
               EKF(inflation=1.6^(1 / cfg.obs_interval)),
               EnKF_PO(m=cfg.m, inflation=2.0), ETKF(m=cfg.m, inflation=2.0),
               LETKF(m=cfg.m, inflation=2.0, loc_radius=2.0), ParticleFilter(n=50cfg.m, jitter=0.5)]
    return exp, methods
end

const L96_2S = Scenario("l96_2scale", "2 スケール L96 → L96（モデル誤差）",
    "真値は 2 スケール Lorenz-96（遅い変数 X 8 個 × 速い変数 Y 32 個）。遅い変数 X だけを観測し、" *
    "速い変数を無視した 1 スケール L96 で予報する（モデル誤差のある実験）。",
    (obs_interval=1, σo=1.0, obs_density="全変数", m=20, c=10.0),
    [:obs_interval => [1, 2, 4], :σo => [0.5, 1.0, 2.0], :obs_density => ["全変数", "1 つおき"],
     :m => [10, 20, 40], :c => [4.0, 10.0]],
    AXIS_LABELS, make_l96_2s, 400, 100, 1)

const SCENARIOS = [L63, L96, L96_2S]

# ---------------- 実行と書き出し ----------------
# 設定のキー（ファイル名になるので ASCII のみ）：例 "sigma_o-1" は観測誤差の 1 番目の値
const AXIS_ASCII = Dict(:obs_interval => "obs_interval", :σo => "sigma_o", :obs_density => "obs_density",
                        :m => "m", :ρ => "rho", :F => "F", :c => "c")
setting_key(sc, axis, v) = string(AXIS_ASCII[axis], "-", findfirst(==(v), Dict(sc.axes)[axis]))

function settings(sc::Scenario)
    out = [("base", "基準設定", sc.base)]
    for (axis, vals) in sc.axes, v in vals
        v == getfield(sc.base, axis) && continue
        cfg = merge(sc.base, NamedTuple{(axis,)}((v,)))
        push!(out, (setting_key(sc, axis, v), string(sc.labels[axis], " = ", v), cfg))
    end
    return out
end

function run_setting(sc::Scenario, key, cfg)
    exp, methods = sc.make(cfg)
    results = DAResult[]
    for meth in methods
        r = try
            assimilate(meth, exp; rng=Xoshiro(1))
        catch err
            @warn "$(sc.key) $key: $(typeof(meth)) が失敗しました" err
            DAResult(METHOD_NAMES[nameof(typeof(meth))], fill(NaN, size(exp.xt)))
        end
        push!(results, r)
    end
    return exp, results
end

const METHOD_NAMES = Dict(:FreeRun => "FreeRun", :ThreeDVar => "3D-Var", :FourDVar => "4D-Var", :EKF => "EKF",
                          :EnKF_PO => "EnKF-PO", :ETKF => "ETKF", :LETKF => "LETKF", :ParticleFilter => "PF")

finite_or_nan(x) = isfinite(x) ? x : NaN

function export_setting(sc::Scenario, key, label, cfg)
    t0 = time()
    exp, results = run_setting(sc, key, cfg)
    s = 1:sc.stride:exp.nsteps+1
    names = var_names(exp.model)
    ovars = observed_vars(exp)
    stats = map(results) do r
        e = rmse(r.xa, exp.xt)
        sp = isempty(r.spread) ? NaN : mean(r.spread[sc.skip+1:end])
        (method=r.method, rmse=finite_or_nan(mean(e[sc.skip+1:end])), spread=finite_or_nan(sp),
         time=r.elapsed, rmse_t=r3(e[s]),
         spread_t=isempty(r.spread) ? nothing : r3(r.spread[s]))
    end
    data = (
        scenario=sc.key, setting=key, label=label, config=cfg,
        model=model_name(exp.model), model_params=model_params(exp.model),
        truth_model=model_name(exp.truth_model),
        dt=exp.model.dt, nsteps=exp.nsteps, stride=sc.stride, skip=sc.skip,
        var_names=names, observed=ovars, obs_steps=exp.obs_steps,
        sigma_o=sqrt(mean(diag(exp.obs.R))),
        truth=r3(exp.xt[:, s]), obs=r3(exp.yo),
        methods=[(name=st.method, rmse=st.rmse, spread=st.spread, time=st.time,
                  rmse_t=st.rmse_t, spread_t=st.spread_t,
                  xa=r3(map(finite_or_nan, r.xa[:, s]))) for (st, r) in zip(stats, results)],
    )
    dir = joinpath(OUTDIR, sc.key)
    mkpath(dir)
    write(joinpath(dir, key * ".json"), js(data))
    @printf("  %-28s %6.1f s  %s\n", key, time() - t0,
            join((@sprintf("%s=%.2f", st.method, st.rmse) for st in stats), " "))
    return (key=key, label=label, config=cfg,
            summary=[(method=st.method, rmse=st.rmse, spread=st.spread, time=st.time) for st in stats])
end

function export_scenario(sc::Scenario)
    println("== ", sc.label)
    entries = [export_setting(sc, key, label, cfg) for (key, label, cfg) in settings(sc)]
    return (key=sc.key, label=sc.label, description=sc.description, base=sc.base,
            axes=[(name=string(a), label=sc.labels[a], values=v,
                   keys=[x == getfield(sc.base, a) ? "base" : setting_key(sc, a, x) for x in v])
                  for (a, v) in sc.axes],
            settings=entries)
end

function main(args)
    keys = isempty(args) ? [sc.key for sc in SCENARIOS] : args
    mkpath(OUTDIR)
    idxfile = joinpath(OUTDIR, "index.json")
    scen = [export_scenario(sc) for sc in SCENARIOS if sc.key in keys]
    isempty(args) || @info "index.json には指定したシナリオだけが入ります。公開用には引数なしで全シナリオを実行してください。"
    write(idxfile, js((generated=string(Dates_now()), scenarios=scen)))
    println("書き出し先: ", normpath(OUTDIR))
end

Dates_now() = Libc.strftime("%Y-%m-%d %H:%M", time())

main(ARGS)
