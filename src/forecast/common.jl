# データから学習する予測モデル（forecaster）の共通の枠組み
#
# 予報モデルの方程式を使わず、時系列データ x(0), x(Δt), x(2Δt), … だけから 1 ステップ先の変化量を学習する：
#
#   x(t+Δt) = x(t) + g( x(t), 記憶(t) )
#
# 記憶は手法ごとに異なる（AR/VAR/NVAR は過去の値、RC はリザバーの状態、LSTM は隠れ状態、
# アナログ法と多層ニューラルネットは記憶なし）。予測値を次の入力に戻して、任意の先まで予測する。
#
# 各手法（`ForecastMethod` の部分型）は次を定義する：
#   fit_core(method, Us, Ds, rng)   -> 学習した中身（core）
#       Us, Ds：標準化した入力と変化量。3 次元配列（成分 × 系列 × 時刻）
#   core_step(core, U, M)           -> (変化量 D, 次の記憶 M′)。各列が独立な 1 系列
#   memory_dim(core)                -> 1 系列あたりの記憶の長さ
#
# 入力の範囲（stencil）：
#   nothing     状態全体を入力し、全成分の変化量を出力する（Lorenz-63 など低次元のモデル向け）
#   l（整数）    成分ごとに、両側 l 個までの近傍だけを入力とし、同じ重みを全成分で使う
#               （Lorenz-96 のように空間的に一様なモデル向け。畳み込みニューラルネットと同じ考え方）

"""
    ForecastMethod

時系列データから 1 ステップ先を学習する予測手法の抽象型。`train_forecaster` に渡して学習する。
"""
abstract type ForecastMethod end

"""
    Forecaster

`train_forecaster` で作る学習済みの予測モデル。

- `name`       : 手法名
- `core`       : 学習した中身（手法ごとに異なる）
- `nx`, `dt`   : 状態の次元と 1 ステップの時間幅
- `stencil`    : 入力の範囲（`nothing` なら状態全体）
- `μ`, `σ`, `σd` : 標準化に使う平均・標準偏差と、1 ステップの変化量の標準偏差
- `train_time` : 学習時間 [s]
- `physics`    : ハイブリッド予測で併用する（不完全な）物理モデル。使わなければ `nothing`
"""
struct Forecaster{C,P}
    name::String
    core::C
    nx::Int
    dt::Float64
    stencil::Union{Nothing,Int}
    μ::Vector{Float64}
    σ::Vector{Float64}
    σd::Vector{Float64}
    train_time::Float64
    physics::P
end

"""名前と学習時間だけを変えた予測モデル。"""
renamed(f::Forecaster, name, t) =
    Forecaster(name, f.core, f.nx, f.dt, f.stencil, f.μ, f.σ, f.σd, t, f.physics)

"""
物理モデルによる 1 ステップの変化量を標準化して、入力の最後の行に加える。
`stencil` を使うときは、予測する成分自身の変化量だけを加える。
"""
append_physics(U, ::Nothing, X, stencil, σd) = U
function append_physics(U, physics::AbstractModel, X, stencil, σd)
    K = similar(X)
    for j in axes(X, 2)
        K[:, j] = (step_rk4(physics, view(X, :, j)) .- view(X, :, j)) ./ σd
    end
    return vcat(U, stencil === nothing ? K : reshape(K, 1, :))
end

memory_dim(core) = 0
warmup_steps(core) = 0      # 記憶を作るのに必要な履歴の長さの目安

"""状態 X（各列が 1 つの状態）を標準化した入力（入力の成分 × 系列）に直す。"""
function forecaster_inputs(X::AbstractMatrix, stencil, μ, σ)
    Z = (X .- μ) ./ σ
    stencil === nothing && return Z
    nx, m = size(Z)
    U = Matrix{Float64}(undef, 2stencil + 1, nx * m)
    for j in 1:m, i in 1:nx, o in -stencil:stencil
        U[o+stencil+1, (j-1)*nx+i] = Z[mod1(i + o, nx), j]
    end
    return U
end

ncolumns(f::Forecaster) = f.stencil === nothing ? 1 : f.nx

"""1 つの状態に付随するベクトル [x; 記憶] の長さ。"""
augmented_dim(f::Forecaster) = f.nx + memory_dim(f.core) * ncolumns(f)

"""
    forecaster_step(f, S)

拡張状態 `S`（各列が [x; 記憶]）を 1 ステップ進める。
"""
function forecaster_step(f::Forecaster, S::AbstractMatrix)
    X = S[1:f.nx, :]
    m = size(S, 2)
    U = append_physics(forecaster_inputs(X, f.stencil, f.μ, f.σ), f.physics, X, f.stencil, f.σd)
    M = reshape(S[f.nx+1:end, :], memory_dim(f.core), ncolumns(f) * m)
    D, M2 = core_step(f.core, U, M)
    return vcat(X .+ f.σd .* reshape(D, f.nx, m), reshape(M2, :, m))
end

"""
    init_augmented(f, H)

履歴 `H`（nx×時刻×本数、最後の時刻が現在）を順に入力して記憶を作り、現在の拡張状態を返す。
"""
function init_augmented(f::Forecaster, H::AbstractArray{<:Real,3})
    nh, m = size(H, 2), size(H, 3)
    # 最も古い値がそれ以前も続いていたとみなして記憶を初期化する（履歴が短いときの影響を小さくする）
    M = zeros(augmented_dim(f) - f.nx, m)
    for t in vcat(fill(1, warmup_steps(f.core)), 1:nh-1)
        M = forecaster_step(f, vcat(H[:, t, :], M))[f.nx+1:end, :]
    end
    return vcat(H[:, end, :], M)
end

"""
    forecast(f::Forecaster, H, nsteps)

履歴 `H`（nx×時刻の行列、または現在の状態だけのベクトル）から `nsteps` ステップ先までの予測軌道
（nx×(nsteps+1)、1 列目が現在）を返す。
"""
function forecast(f::Forecaster, H::AbstractVecOrMat, nsteps::Integer)
    return forecast(f, reshape(H, size(H, 1), size(H, 2), 1), nsteps)[:, :, 1]
end

"""複数の履歴（nx×時刻×本数）から同時に予測する。結果は nx×(nsteps+1)×本数。"""
function forecast(f::Forecaster, H::AbstractArray{<:Real,3}, nsteps::Integer)
    S = init_augmented(f, H)
    P = zeros(f.nx, nsteps + 1, size(H, 3))
    P[:, 1, :] = S[1:f.nx, :]
    for k in 1:nsteps
        S = forecaster_step(f, S)
        P[:, k+1, :] = S[1:f.nx, :]
    end
    return P
end

"""
    train_forecaster(method, X, dt; stencil=nothing, physics=nothing, rng=Xoshiro(1))
    train_forecaster(method, model; ntrain=10000, stencil=nothing, rng=Xoshiro(1), x_init=nothing)

時系列 `X`（nx×時刻、間隔 `dt`）から予測モデルを学習し、`Forecaster` を返す。
`model` を渡すと、そのモデルを `ntrain` ステップ積分したアトラクタ上の軌道を学習データにする。

`physics` に（誤差のある）予報モデルを渡すと、その 1 ステップの変化量も入力に加えるハイブリッド予測になる
（Pathak et al. 2018 の hybrid forecasting）。学習は、物理モデルの予報をデータで補正する写像を求めることに当たる。
`physics` の時間刻みは `dt` と同じでなければならない。
"""
function train_forecaster(method::ForecastMethod, X::AbstractMatrix, dt::Real;
                          stencil::Union{Nothing,Integer}=nothing, physics::Union{Nothing,AbstractModel}=nothing,
                          rng::AbstractRNG=Xoshiro(1))
    if physics !== nothing
        method isa AR && throw(ArgumentError("AR は 1 変数ごとの予測なので、physics と組み合わせられません"))
        state_dim(physics) == size(X, 1) || throw(DimensionMismatch("physics と学習データの次元が異なります"))
        physics.dt ≈ dt || throw(ArgumentError("physics の時間刻み $(physics.dt) が dt=$dt と異なります"))
    end
    nx, T = size(X, 1), size(X, 2) - 1
    t = @elapsed begin
        ΔX = X[:, 2:end] - X[:, 1:end-1]
        if stencil === nothing
            μ, σ, σd = vec(mean(X; dims=2)), vec(std(X; dims=2)), vec(std(ΔX; dims=2))
        else    # 全成分で同じ重みを使うので、標準化も共通にする
            2stencil + 1 <= nx || throw(ArgumentError("stencil=$stencil は状態の次元 $nx に対して大きすぎます"))
            μ, σ, σd = fill(mean(X), nx), fill(std(X), nx), fill(std(ΔX), nx)
        end
        nseq = stencil === nothing ? 1 : nx
        X0 = X[:, 1:T]
        U = append_physics(forecaster_inputs(X0, stencil, μ, σ), physics, X0, stencil, σd)
        Us = reshape(U, :, nseq, T)
        Ds = reshape(ΔX ./ σd, :, nseq, T)
        core = fit_core(method, Us, Ds, rng)
    end
    return Forecaster((physics === nothing ? "" : "Hybrid-") * method_label(method), core, nx, Float64(dt),
                      stencil === nothing ? nothing : Int(stencil), μ, σ, σd, t, physics)
end

function train_forecaster(method::ForecastMethod, model::AbstractModel; ntrain::Integer=10000,
                          stencil=nothing, physics=nothing, rng::AbstractRNG=Xoshiro(1), x_init=nothing)
    x0 = x_init === nothing ? default_x0(model) .+ randn(rng, state_dim(model)) : x_init
    X = trajectory(model, forecast(model, x0, 1000), ntrain)
    return train_forecaster(method, X, model.dt; stencil, physics, rng)
end

"""
    forecast_skill(f, X; nlead, nstart=100, history=200, threshold=0.4, truth=X)

検証用の軌道 `X`（nx×時刻、学習に使っていないもの）の上に等間隔に取った `nstart` 個の時刻から
`nlead` ステップ先まで予測し、次を返す（NamedTuple）。

- `rmse`  : 各リード時間（0…nlead ステップ）の RMSE（出発時刻と成分で平均）
- `valid` : 出発時刻ごとの有効予測時間。誤差のノルムを気候学的なばらつき √E‖x − x̄‖² で割った値が
            初めて `threshold` を超えるまでの時間（モデル時間、超えなければ nlead·dt）

`X` がノイズのある観測のときは、同じ時刻の真値を `truth` に渡すと、真値に対する誤差を返す。
"""
function forecast_skill(f, X::AbstractMatrix; nlead::Integer, nstart::Integer=100,
                        history::Integer=200, threshold::Real=0.4, dt::Real=f.dt,
                        truth::AbstractMatrix=X)
    size(truth) == size(X) || throw(DimensionMismatch("X と truth の大きさが異なります"))
    starts = round.(Int, range(history, size(X, 2) - nlead; length=nstart))
    H = cat((X[:, s-history+1:s] for s in starts)...; dims=3)
    Xt = cat((truth[:, s:s+nlead] for s in starts)...; dims=3)
    P = forecast(f, H, nlead)
    E2 = dropdims(sum(abs2, P .- Xt; dims=1); dims=1)       # 時刻 × 出発時刻
    scale = sqrt(sum(var(truth; dims=2)))
    valid = map(eachcol(E2)) do e
        k = findfirst(v -> !(sqrt(v) <= threshold * scale), e)
        (k === nothing ? nlead : k - 1) * dt
    end
    return (rmse=vec(sqrt.(mean(E2; dims=2) ./ size(X, 1))), valid=valid)
end
