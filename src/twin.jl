# 双子実験（identical twin experiment）の枠組み

"""
    AbstractObs

観測演算子と観測誤差をまとめた型。`LinearObs`（線形）と `NonlinearObs`（成分ごとに非線形）がある。
"""
abstract type AbstractObs end

"""
    LinearObs(H, R)

線形観測演算子 `H`（ny×nx）と観測誤差共分散 `R`（ny×ny）。
"""
struct LinearObs{TH<:AbstractMatrix,TR<:AbstractMatrix} <: AbstractObs
    H::TH
    R::TR
end

"""
    LinearObs(nx; idx=1:nx, σo=1.0)

状態の成分 `idx` を誤差標準偏差 `σo` で直接観測する観測演算子。
"""
function LinearObs(nx::Integer; idx=1:nx, σo::Real=1.0)
    H = Matrix{Float64}(I, nx, nx)[collect(idx), :]
    R = Matrix{Float64}(σo^2 * I, length(idx), length(idx))
    return LinearObs(H, R)
end

obs_dim(o::LinearObs) = size(o.H, 1)
observe(o::LinearObs, x) = o.H * x

"""
    NonlinearObs(f, nx; idx=1:nx, σo=1.0)

状態の成分 `idx` を関数 `f`（スカラー → スカラー）で変換した値を、誤差標準偏差 `σo` で観測する：
`y = f(x[idx]) + ε`, `ε ~ N(0, σo² I)`。例：`NonlinearObs(abs, 40)`, `NonlinearObs(x -> x^2 / 10, 40)`。

アンサンブル手法（EnKF 系・粒子フィルタ・スムーザー・EAKF・RHF・4DEnVar）、EKF、4D-Var で使える。
解析の式が線形の観測を前提にする 3D-Var とハイブリッド EnVar、学習のやり直しが要る RC-obs では使えない。
"""
struct NonlinearObs{F,TR<:AbstractMatrix} <: AbstractObs
    f::F
    idx::Vector{Int}
    nx::Int
    R::TR
end
NonlinearObs(f, nx::Integer; idx=1:nx, σo::Real=1.0) =
    NonlinearObs(f, collect(Int, idx), Int(nx), Matrix{Float64}(σo^2 * I, length(idx), length(idx)))

obs_dim(o::NonlinearObs) = length(o.idx)
observe(o::NonlinearObs, x) = o.f.(x[o.idx])

"""観測演算子の `x` でのヤコビアン（ny×nx）。線形なら H そのもの。"""
obs_jacobian(o::LinearObs, x) = o.H
function obs_jacobian(o::NonlinearObs, x)
    J = zeros(eltype(x), length(o.idx), o.nx)
    for (l, i) in enumerate(o.idx)
        J[l, i] = ForwardDiff.derivative(o.f, x[i])
    end
    return J
end

"""アンサンブル `E`（nx×m）の各メンバーを観測空間に写した行列（ny×m）。"""
observe_members(o::LinearObs, E::AbstractMatrix) = o.H * E
observe_members(o::NonlinearObs, E::AbstractMatrix) = o.f.(E[o.idx, :])

"""アンサンブル `x̄ + X` を観測空間に写した平均と摂動。線形なら `H x̄` と `H X`。"""
observed_ensemble(o::LinearObs, xm, X) = (o.H * xm, o.H * X)
function observed_ensemble(o::AbstractObs, xm, X)
    Hy = observe_members(o, xm .+ X)
    ym = vec(mean(Hy; dims=2))
    return ym, Hy .- ym
end

"""観測が主に見ている状態成分の番号（観測の「位置」）。"""
obs_locations(o::LinearObs) = [argmax(abs.(row)) for row in eachrow(o.H)]
obs_locations(o::NonlinearObs) = o.idx

"""
    TwinExperiment

双子実験の設定と、真値・観測のデータ一式。

- `model`        : 予報モデル
- `obs`          : 観測演算子と観測誤差（`AbstractObs`）
- `nsteps`       : 同化期間のモデルステップ数
- `obs_interval` : 観測間隔（モデルステップ数）
- `xt`           : 真値 nx×(nsteps+1)（1 列目が初期時刻）
- `obs_steps`    : 観測のあるステップ番号（0 始まり）
- `yo`           : 観測 ny×(観測回数)
- `xb0`          : 初期時刻の第一推定値（真値に誤差を加えたもの）
- `σb0`          : `xb0` の誤差標準偏差
- `truth_model`  : 真値を作ったモデル（通常は `model` と同じ）
- `xt_full`      : 真値モデルの状態空間での真値（2 スケール L96 の速い変数を含む）
"""
struct TwinExperiment{M,O}
    model::M
    obs::O
    nsteps::Int
    obs_interval::Int
    xt::Matrix{Float64}
    obs_steps::Vector{Int}
    yo::Matrix{Float64}
    xb0::Vector{Float64}
    σb0::Float64
    truth_model::Any
    xt_full::Matrix{Float64}
end

# 以前の（真値モデル＝予報モデルの）コンストラクタ
TwinExperiment(model, obs, nsteps, obs_interval, xt, obs_steps, yo, xb0, σb0) =
    TwinExperiment(model, obs, nsteps, obs_interval, xt, obs_steps, yo, xb0, σb0, model, xt)

"""
    make_twin(model; nsteps=2000, obs_interval=8, obs=LinearObs(state_dim(model)),
              spinup=1000, truth_model=model, x_init=default_x0(truth_model),
              σb0=1.0, rng=Xoshiro(0))

双子実験のデータを作る。`x_init` から `spinup` ステップ積分してアトラクタ上に乗せた点を
真値の初期値とし、`nsteps` ステップの真値軌道と `obs_interval` ごとの観測を生成する。
観測は真値に N(0, R) の誤差を加えたもの。

`truth_model` に予報モデル `model` と異なるモデルを与えると、真値をそのモデルで作る
（モデル誤差のある実験）。真値は `project_state(truth_model, model, x)` で予報モデルの
状態空間に写したものを記録する。例：真値を 2 スケール L96、予報を 1 スケール L96 にする
`make_twin(Lorenz96(n=8, F=20); truth_model=Lorenz96TwoScale(K=8))`。
真値モデルの時間刻みは予報モデルの時間刻みを割り切る必要がある（ステップ数は予報モデルで数える）。
"""
function make_twin(model; nsteps::Integer=2000, obs_interval::Integer=8,
                   obs::AbstractObs=LinearObs(state_dim(model)),
                   spinup::Integer=1000, truth_model=model, x_init=default_x0(truth_model),
                   σb0::Real=1.0, rng::AbstractRNG=Xoshiro(0))
    if truth_model === model
        x0 = forecast(model, x_init, spinup)
        xt = trajectory(model, x0, nsteps)
        xt_full = xt
    else
        r = round(Int, model.dt / truth_model.dt)
        r * truth_model.dt ≈ model.dt ||
            throw(ArgumentError("truth_model.dt=$(truth_model.dt) が model.dt=$(model.dt) を割り切りません"))
        x = forecast(truth_model, x_init, spinup * r)
        xt_full = zeros(state_dim(truth_model), nsteps + 1)
        xt_full[:, 1] = x
        for k in 1:nsteps
            x = forecast(truth_model, x, r)
            xt_full[:, k + 1] = x
        end
        xt = Matrix{Float64}(project_state(truth_model, model, xt_full))
    end
    obs_steps = collect(obs_interval:obs_interval:nsteps)
    Lr = cholesky(Symmetric(obs.R)).L
    yo = reduce(hcat, (observe(obs, xt[:, k + 1]) + Lr * randn(rng, obs_dim(obs)) for k in obs_steps))
    xb0 = xt[:, 1] + σb0 * randn(rng, state_dim(model))
    return TwinExperiment(model, obs, Int(nsteps), Int(obs_interval), xt, obs_steps, yo, xb0,
                          Float64(σb0), truth_model, xt_full)
end

# ------------------------------------------------------------------
# 同化手法の共通インターフェース
# ------------------------------------------------------------------

"""
    DAMethod

データ同化手法の抽象型。各手法は `assimilate(method, exp::TwinExperiment; rng)` を実装し、
`DAResult` を返す。
"""
abstract type DAMethod end

"""
    DAResult

同化結果。

- `xa`      : 解析（または予報→解析を繋いだ推定値）の軌道 nx×(nsteps+1)
- `spread`  : アンサンブル系手法のスプレッド（各時刻）。それ以外は空
- `elapsed` : 計算時間 [s]
- `info`    : 手法固有の追加情報
"""
struct DAResult
    method::String
    xa::Matrix{Float64}
    spread::Vector{Float64}
    elapsed::Float64
    info::Dict{Symbol,Any}
end

DAResult(method, xa; spread=Float64[], elapsed=NaN, info=Dict{Symbol,Any}()) =
    DAResult(method, xa, spread, elapsed, info)

"""
    FreeRun()

同化を行わず、第一推定値からモデルを積分するだけの基準実験。
"""
struct FreeRun <: DAMethod end

function assimilate(::FreeRun, exp::TwinExperiment; rng::AbstractRNG=Xoshiro(1))
    t = @elapsed xa = trajectory(exp.model, exp.xb0, exp.nsteps)
    return DAResult("FreeRun", xa; elapsed=t)
end
