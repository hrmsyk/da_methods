# ノイズのある観測だけからの学習：データ同化と機械学習の組み合わせ
#
# 観測 y(t) = x(t) + ε, ε ~ N(0, σo² I) をそのまま教師データにすると、入力と変化量の両方に誤差が入り、
# 学習した予測モデルが劣化する。同化で誤差を減らしながら学習する方法を 2 つ用意する：
#
# - 反復学習 `train_forecaster_iterative`（Brajard et al. 2020; Bocquet et al. 2020 と同じ考え方）
#     1. 観測で予測モデルを学習する
#     2. その予測モデルを予報に使うアンサンブルスムーザーで、観測から状態を推定し直す
#     3. 推定した状態で予測モデルを学習し直し、2 に戻る
#   どの予測手法とも組み合わせられる。
# - RAFDA `train_forecaster_rafda`（Gottwald & Reich 2021）
#     ランダム特徴写像の出力の重みを状態に並べた拡張状態を EnKF で推定し、観測が来るたびに重みも更新する。
#
# どちらも、全成分を 1 ステップごとに観測し、観測誤差の大きさ σo が分かっていることを仮定する。

"""
    RandomFeatures(; n=300, input_scale=0.3, bias_scale=1.0, ridge=1e-9)

ランダム特徴写像（random feature map）。固定したランダムな重みの 1 層 `tanh(W_in u + b)` の線形結合で変化量を予測する。
再帰結合のない（記憶を持たない）リザバーに当たる。
"""
Base.@kwdef struct RandomFeatures <: ForecastMethod
    n::Int = 300
    input_scale::Float64 = 0.3
    bias_scale::Float64 = 1.0
    ridge::Float64 = 1e-9
end
method_label(::RandomFeatures) = "RandomFeatures"

struct RandomFeatureCore
    Win::Matrix{Float64}
    b::Vector{Float64}
    C::Matrix{Float64}        # 出力 × (1 + 入力 + n)
end
random_features(Win, b, U) = vcat(ones(1, size(U, 2)), U, tanh.(Win * U .+ b))
core_step(c::RandomFeatureCore, U::AbstractMatrix, M::AbstractMatrix) = (c.C * random_features(c.Win, c.b, U), M)

function fit_core(m::RandomFeatures, Us, Ds, rng)
    U, D = lagged_samples(Us, Ds, 1; rng)
    Win = m.input_scale .* (2 .* rand(rng, m.n, size(U, 1)) .- 1)
    b = m.bias_scale .* (2 .* rand(rng, m.n) .- 1)
    Φ = random_features(Win, b, U)
    G = Φ * Φ' + m.ridge * size(U, 2) * I
    return RandomFeatureCore(Win, b, Matrix((cholesky(Symmetric(G)) \ (Φ * D'))'))
end

"""
    smooth_observations(f::Forecaster, Y; σo, m=20, inflation=1.1, lag=5, loc_radius=Inf, rng=Xoshiro(1))

観測 `Y`（nx×時刻、全成分、`f` の 1 ステップごと）を、予測モデル `f` を予報に使う固定ラグのアンサンブルスムーザー
（ETKF/LETKF + EnKS）で同化し、平滑化した状態の推定（nx×時刻）を返す。
"""
function smooth_observations(f::Forecaster, Y::AbstractMatrix; σo::Real, m::Integer=20, inflation::Real=1.1,
                             lag::Integer=5, loc_radius::Real=Inf, rng::AbstractRNG=Xoshiro(1))
    nx, T = size(Y)
    nx == f.nx || throw(DimensionMismatch("予測モデルと観測の次元が異なります"))
    Rinv = Matrix(I / σo^2, nx, nx)
    S = init_augmented(f, reshape(Y[:, 1] .+ σo .* randn(rng, nx, m), nx, 1, m))
    hist = [S[1:nx, :]]                    # 直近 lag ステップのアンサンブル
    Xs = zeros(nx, T)
    for t in 2:T
        S = forecaster_step(f, S)
        sm, X = mean_and_perturbations(S, inflation)
        Ts = ensemble_transforms(nx, X[1:nx, :], Y[:, t] - sm[1:nx], Rinv, m, 1:nx, loc_radius)
        S = transform_augmented(f, sm, X, Ts)
        for (k, E) in enumerate(hist)
            xk, Xk = mean_and_perturbations(E, 1.0)
            hist[k] = apply_transforms(xk, Xk, Ts)
        end
        push!(hist, S[1:nx, :])
        length(hist) > lag + 1 && (Xs[:, t-lag-1] = vec(mean(popfirst!(hist); dims=2)))
    end
    for (k, E) in enumerate(hist)
        Xs[:, T-length(hist)+k] = vec(mean(E; dims=2))
    end
    return Xs
end

"""
    train_forecaster_iterative(method, Y, dt; σo, niter=5, m=20, inflation=1.1, lag=5,
                               stencil=nothing, loc_radius=Inf, rng=Xoshiro(1))

ノイズのある観測 `Y`（nx×時刻、間隔 `dt`、誤差標準偏差 `σo`）から、同化と学習を `niter` 回繰り返して予測モデルを作る。
`niter=0` なら観測をそのまま教師データにした学習と同じ。途中で同化が発散したら、そこまでの予測モデルを返す。
"""
function train_forecaster_iterative(method::ForecastMethod, Y::AbstractMatrix, dt::Real; σo::Real, niter::Integer=5,
                                    m::Integer=20, inflation::Real=1.1, lag::Integer=5,
                                    stencil::Union{Nothing,Integer}=nothing, loc_radius::Real=Inf,
                                    rng::AbstractRNG=Xoshiro(1))
    t = @elapsed begin
        f = train_forecaster(method, Y, dt; stencil, rng)
        for _ in 1:niter
            Xs = try
                smooth_observations(f, Y; σo, m, inflation, lag, loc_radius, rng)
            catch err                      # 予測が発散すると ETKF の重みが計算できない
                err isa Union{ArgumentError,LinearAlgebra.LAPACKException,SingularException,DomainError} || rethrow()
                break
            end
            all(isfinite, Xs) || break
            f = train_forecaster(method, Xs, dt; stencil, rng)
        end
    end
    return renamed(f, method_label(method) * "+DA", t)
end

"""
    train_forecaster_rafda(method::RandomFeatures, Y, dt; σo, m=300, γ=0.01, inflation=1.0, rng=Xoshiro(1))

RAFDA（Gottwald & Reich 2021）。`Y` をそのまま使った回帰で重みの初期値を求め、状態と重みを並べた拡張状態を
摂動観測法の EnKF（`m` メンバー）で逐次推定する。最後の時刻の重みの平均を使う予測モデルを返す。
`γ` は重みの初期摂動の標準偏差。重みの数が多いので、メンバーは特徴の数 `method.n` と同程度は要る。
元の論文と違い、次の状態ではなく 1 ステップの変化量を学習し、特徴に定数項と入力そのものを加えている。
"""
function train_forecaster_rafda(method::RandomFeatures, Y::AbstractMatrix, dt::Real; σo::Real, m::Integer=300,
                                γ::Real=0.01, inflation::Real=1.0, rng::AbstractRNG=Xoshiro(1))
    nx, T = size(Y)
    t = @elapsed begin
        f = train_forecaster(method, Y, dt; rng)
        c = f.core
        nw = length(c.C)
        X = Y[:, 1] .+ σo .* randn(rng, nx, m)
        W = vec(c.C) .+ γ .* randn(rng, nw, m)
        R = Matrix(σo^2 * I, nx, nx)
        for t in 2:T
            Φ = random_features(c.Win, c.b, (X .- f.μ) ./ f.σ)
            for j in 1:m                   # 各メンバーは自分の重みで予報する
                X[:, j] .+= f.σd .* (reshape(view(W, :, j), nx, :) * view(Φ, :, j))
            end
            xm, Xp = mean_and_perturbations(X, inflation)
            wm = vec(mean(W; dims=2))
            Xi = xm .+ Xp
            D = σo .* randn(rng, nx, m)
            D .-= mean(D; dims=2)
            A = (Xp * Xp' ./ (m - 1) + R) \ (view(Y, :, t) .+ D .- Xi)
            X = Xi + (Xp * Xp' ./ (m - 1)) * A
            W .+= ((W .- wm) * Xp' ./ (m - 1)) * A      # 重みと状態の共分散（出力の重みの数 × nx）を先に計算する
        end
        core = RandomFeatureCore(c.Win, c.b, reshape(vec(mean(W; dims=2)), nx, :))
    end
    return Forecaster("RAFDA", core, nx, Float64(dt), nothing, f.μ, f.σ, f.σd, t, nothing)
end
