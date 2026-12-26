# オートエンコーダ：低次元の座標を学習し、その中で予測や同化をする
#
#   符号化（encode）  z = Λ^{-1/2} Vᵀ u + e(u)      （u は標準化した状態、z は d 次元）
#   復号（decode）    û = V Λ^{1/2} z + g(z)
# V, Λ は主成分分析（PCA）の上位 d 本の主成分と分散、e と g は多層ニューラルネット（活性化関数は tanh）。
# e = g = 0 なら PCA による圧縮そのもので、ニューラルネットは PCA で表せない曲がった部分を受け持つ。
# 学習では ‖û − u‖² の平均を Adam で最小化する。

"""
    Autoencoder(; latent=2, hidden=(64, 64), iterations=10000, batch=128, lr=3e-3, noise=0.0)

オートエンコーダの設定。`latent` は低次元の座標の数、`hidden` は符号化・復号それぞれの隠れ層の幅。
`hidden=()` なら PCA だけを使う。`noise` は学習時に入力へ加える雑音の標準偏差（標準化した単位）で、
正の値にするとアトラクタから外れた点を引き戻すことも学習する（雑音除去オートエンコーダ）。
"""
Base.@kwdef struct Autoencoder
    latent::Int = 2
    hidden::Tuple{Vararg{Int}} = (64, 64)
    iterations::Int = 10000
    batch::Int = 128
    lr::Float64 = 3e-3
    noise::Float64 = 0.0
end

"""
    TrainedAutoencoder

`train_autoencoder` で作る学習済みのオートエンコーダ。`encode(ae, x)`, `decode(ae, z)`, `reconstruct(ae, x)` で使う。
`recon_cov` は学習データでの復元誤差の共分散（もとの単位）。
"""
struct TrainedAutoencoder
    latent::Int
    A::Matrix{Float64}               # Λ^{-1/2} Vᵀ（d×nx）
    B::Matrix{Float64}               # V Λ^{1/2}（nx×d）
    enc::Union{Nothing,MLPCore}
    dec::Union{Nothing,MLPCore}
    μ::Vector{Float64}
    σ::Vector{Float64}
    recon_cov::Matrix{Float64}
    train_time::Float64
end

"""多層ニューラルネットの順伝播。各層への入力も返す（逆伝播で使う）。"""
function mlp_forward(c::MLPCore, U)
    A = Matrix{Float64}[U]
    for l in 1:length(c.W)-1
        push!(A, tanh.(c.W[l] * A[l] .+ c.b[l]))
    end
    return c.W[end] * A[end] .+ c.b[end], A
end

"""出力についての勾配 δ から、重みの勾配と、入力についての勾配を求める（誤差逆伝播法）。"""
function mlp_backward(c::MLPCore, A, δ)
    L = length(c.W)
    gW, gb = Vector{Matrix{Float64}}(undef, L), Vector{Vector{Float64}}(undef, L)
    for l in L:-1:1
        gW[l], gb[l] = δ * A[l]', vec(sum(δ; dims=2))
        δ = c.W[l]' * δ
        l > 1 && (δ = δ .* (1 .- A[l] .^ 2))
    end
    return vcat(gW, gb), δ
end

"""復元の平均二乗誤差 ‖û(U) − T‖² と、符号化・復号の重みについての勾配。"""
function autoencoder_loss(enc::MLPCore, dec::MLPCore, A, B, U, T)
    Ze, Ae = mlp_forward(enc, U)
    Z = A * U .+ Ze
    Yd, Ad = mlp_forward(dec, Z)
    E = B * Z .+ Yd .- T
    δ = (2 / length(E)) .* E
    gd, δz = mlp_backward(dec, Ad, δ)
    ge, _ = mlp_backward(enc, Ae, δz .+ B' * δ)
    return sum(abs2, E) / length(E), Array{Float64}[ge..., gd...]
end

"""
    train_autoencoder(m::Autoencoder, X; rng=Xoshiro(1))
    train_autoencoder(m::Autoencoder, model; nsamples=20000, interval=5, rng=Xoshiro(1))

状態の標本 `X`（nx×点数）、または `model` の長期積分から作った標本で、オートエンコーダを学習する。
"""
function train_autoencoder(m::Autoencoder, X::AbstractMatrix; rng::AbstractRNG=Xoshiro(1))
    nx, n = size(X)
    1 <= m.latent <= nx || throw(ArgumentError("latent=$(m.latent) は 1 以上、状態の次元 $nx 以下にしてください"))
    t = @elapsed begin
        μ, σ = vec(mean(X; dims=2)), vec(std(X; dims=2))
        U = (X .- μ) ./ σ
        λ, V = eigen(Symmetric(U * U' ./ (n - 1)))
        keep = nx:-1:nx-m.latent+1
        λ, V = λ[keep], V[:, keep]
        A, B = V' ./ sqrt.(λ), V .* sqrt.(λ)'
        enc = dec = nothing
        if !isempty(m.hidden)
            enc = MLPCore(rng, (nx, m.hidden..., m.latent))
            dec = MLPCore(rng, (m.latent, reverse(m.hidden)..., nx))
            enc.W[end] .= 0          # 学習は PCA による圧縮から始める
            dec.W[end] .= 0
            params = Array{Float64}[enc.W..., enc.b..., dec.W..., dec.b...]
            opt = Adam(params)
            for i in 1:m.iterations
                T = U[:, rand(rng, 1:n, m.batch)]
                Ub = m.noise > 0 ? T .+ m.noise .* randn(rng, size(T)) : T
                _, g = autoencoder_loss(enc, dec, A, B, Ub, T)
                adam_update!(opt, params, g, cosine_rate(m.lr, i, m.iterations))
            end
        end
    end
    ae = TrainedAutoencoder(m.latent, A, B, enc, dec, μ, σ, zeros(nx, nx), t)
    E = reconstruct(ae, X) .- X
    return TrainedAutoencoder(m.latent, A, B, enc, dec, μ, σ, E * E' ./ n, t)
end

function train_autoencoder(m::Autoencoder, model::AbstractModel; nsamples::Integer=20000, interval::Integer=5,
                           rng::AbstractRNG=Xoshiro(1))
    x0 = forecast(model, default_x0(model) .+ randn(rng, state_dim(model)), 1000)
    return train_autoencoder(m, trajectory(model, x0, (nsamples - 1) * interval)[:, 1:interval:end]; rng)
end

"""
    encode(ae, X)

状態（ベクトル、または各列が 1 つの状態の行列）を低次元の座標に変換する。
"""
function encode(ae::TrainedAutoencoder, X::AbstractMatrix)
    U = (X .- ae.μ) ./ ae.σ
    return ae.enc === nothing ? ae.A * U : ae.A * U .+ mlp_forward(ae.enc, U)[1]
end

"""
    decode(ae, Z)

低次元の座標から状態を復元する。
"""
function decode(ae::TrainedAutoencoder, Z::AbstractMatrix)
    U = ae.dec === nothing ? ae.B * Z : ae.B * Z .+ mlp_forward(ae.dec, Z)[1]
    return ae.μ .+ ae.σ .* U
end
encode(ae::TrainedAutoencoder, x::AbstractVector) = vec(encode(ae, reshape(x, :, 1)))
decode(ae::TrainedAutoencoder, z::AbstractVector) = vec(decode(ae, reshape(z, :, 1)))

"""
    reconstruct(ae, X)

`decode(ae, encode(ae, X))`。学習がうまくいっていれば、アトラクタへの射影に近い働きをする。
"""
reconstruct(ae::TrainedAutoencoder, X) = decode(ae, encode(ae, X))

"""
    LatentETKF(ae::TrainedAutoencoder; dynamics=nothing, m=10, inflation=1.0)

低次元の座標 z の中で解析する ETKF。
- `dynamics=nothing` : 予報はもとのモデルで行い、解析のときだけ z に変換する
- `dynamics=f`       : 予報も z の中で行う。`f` は z の時系列から学習した予測モデルで、
                       `train_forecaster(method, encode(ae, X), dt)` で作る（もとのモデルを使わない）
オートエンコーダの復元誤差は、観測誤差に H C Hᵀ（C は復元誤差の共分散）を足して考慮する。
"""
struct LatentETKF{F<:Union{Nothing,Forecaster}} <: DAMethod
    ae::TrainedAutoencoder
    dynamics::F
    m::Int
    inflation::Float64
end
LatentETKF(ae::TrainedAutoencoder; dynamics=nothing, m::Integer=10, inflation::Real=1.0) =
    LatentETKF(ae, dynamics, Int(m), Float64(inflation))

mutable struct LatentEnsemble
    E::Matrix{Float64}      # もとの空間のアンサンブル
    S::Matrix{Float64}      # 各列が [z; 記憶]（dynamics を使うときだけ予報で進める）
end
estimate(st::LatentEnsemble) = vec(mean(st.E; dims=2))
spread(st::LatentEnsemble) = ensemble_spread(st.E)

function init_filter(method::LatentETKF, exp::TwinExperiment, rng)
    ae, f = method.ae, method.dynamics
    length(ae.μ) == state_dim(exp.model) || throw(DimensionMismatch("オートエンコーダと実験の状態次元が異なります"))
    Z = encode(ae, initial_ensemble(exp, method.m, rng))
    if f !== nothing
        f.nx == ae.latent || throw(DimensionMismatch("dynamics の次元 $(f.nx) が latent=$(ae.latent) と異なります"))
        f.dt ≈ exp.model.dt || throw(ArgumentError("dynamics の時間幅 $(f.dt) が実験のモデルの $(exp.model.dt) と異なります"))
        Z = init_augmented(f, reshape(Z, ae.latent, 1, :))
    end
    return LatentEnsemble(decode(ae, Z[1:ae.latent, :]), Z)
end

function forecast_step!(st::LatentEnsemble, method::LatentETKF, model)
    if method.dynamics === nothing
        forecast_ensemble!(st.E, model)
    else
        st.S = forecaster_step(method.dynamics, st.S)
        st.E = decode(method.ae, st.S[1:method.ae.latent, :])
    end
    return st
end

function analysis!(st::LatentEnsemble, method::LatentETKF, obs::LinearObs, y, rng)
    ae, H = method.ae, obs.H
    S = method.dynamics === nothing ? encode(ae, st.E) : st.S
    sm, X = mean_and_perturbations(S, method.inflation)
    Y = H * decode(ae, (sm.+X)[1:ae.latent, :])
    ym = vec(mean(Y; dims=2))
    R = obs.R + H * ae.recon_cov * H'
    wa, Wa = etkf_weights(Y .- ym, y - ym, inv(Symmetric(R)), method.m)
    st.S = sm .+ X * (wa .+ Wa)
    st.E = decode(ae, st.S[1:ae.latent, :])
    return st
end

assimilate(method::LatentETKF, exp::TwinExperiment; rng::AbstractRNG=Xoshiro(1)) =
    run_filter(method, exp, "Latent-ETKF" * (method.dynamics === nothing ? "" : "+" * method.dynamics.name); rng)
