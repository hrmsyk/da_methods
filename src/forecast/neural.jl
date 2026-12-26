# 機械学習（深層学習）の予測手法：多層ニューラルネット（MLP）と LSTM
#
# Flux.jl などの深層学習パッケージは Colab でのインストールに時間がかかるので使わず、
# 順伝播・逆伝播と Adam を直接書いている（逆伝播は 4D-Var の随伴モデルと同じ計算である）。

"""Adam（Kingma & Ba 2015）。`params` は配列の組、学習率は余弦で 0 まで下げる。"""
mutable struct Adam
    m::Vector{Array{Float64}}
    v::Vector{Array{Float64}}
    t::Int
end
Adam(params) = Adam([zero(p) for p in params], [zero(p) for p in params], 0)

function adam_update!(opt::Adam, params, grads, η; β1=0.9, β2=0.999, ϵ=1e-8, clip=1.0)
    opt.t += 1
    g = sqrt(sum(sum(abs2, x) for x in grads))
    s = g > clip ? clip / g : 1.0              # 勾配爆発を防ぐ
    for (p, dp, m, v) in zip(params, grads, opt.m, opt.v)
        @. m = β1 * m + (1 - β1) * s * dp
        @. v = β2 * v + (1 - β2) * (s * dp)^2
        @. p -= η * (m / (1 - β1^opt.t)) / (sqrt(v / (1 - β2^opt.t)) + ϵ)
    end
end

cosine_rate(η, i, n) = η * (1 + cospi(i / n)) / 2

"""
    MLP(; hidden=(64, 64), iterations=10000, batch=128, lr=5e-3, noise=0.0)

多層（順伝播型）ニューラルネットワーク。現在の状態から次の変化量を予測する。
`hidden` は隠れ層の幅（いくつでも重ねられる）、活性化関数は tanh。
`stencil` を指定して学習すると、最初の層が幅 2l+1、以降が幅 1 の畳み込みニューラルネットと同じになる。
`noise` は学習時に入力へ加える雑音の標準偏差（標準化した単位）。
"""
Base.@kwdef struct MLP <: ForecastMethod
    hidden::Tuple{Vararg{Int}} = (64, 64)
    iterations::Int = 10000
    batch::Int = 128
    lr::Float64 = 5e-3
    noise::Float64 = 0.0
end
method_label(::MLP) = "MLP"

struct MLPCore
    W::Vector{Matrix{Float64}}
    b::Vector{Vector{Float64}}
end

function MLPCore(rng::AbstractRNG, sizes)
    W = [randn(rng, sizes[l+1], sizes[l]) ./ sqrt(sizes[l]) for l in 1:length(sizes)-1]
    return MLPCore(W, [zeros(size(w, 1)) for w in W])
end

function core_step(c::MLPCore, U::AbstractMatrix, M::AbstractMatrix)
    A = U
    for l in 1:length(c.W)-1
        A = tanh.(c.W[l] * A .+ c.b[l])
    end
    return c.W[end] * A .+ c.b[end], M
end

"""平均二乗誤差とその勾配（誤差逆伝播法）。"""
function loss_and_gradient(c::MLPCore, U, D)
    L = length(c.W)
    A = Vector{Matrix{Float64}}(undef, L)      # A[l]：第 l 層への入力
    A[1] = U
    for l in 1:L-1
        A[l+1] = tanh.(c.W[l] * A[l] .+ c.b[l])
    end
    E = c.W[L] * A[L] .+ c.b[L] .- D
    δ = (2 / length(D)) .* E
    gW, gb = Vector{Matrix{Float64}}(undef, L), Vector{Vector{Float64}}(undef, L)
    for l in L:-1:1
        gW[l], gb[l] = δ * A[l]', vec(sum(δ; dims=2))
        l > 1 && (δ = (c.W[l]' * δ) .* (1 .- A[l] .^ 2))
    end
    return sum(abs2, E) / length(D), vcat(gW, gb)
end

function fit_core(m::MLP, Us, Ds, rng)
    U, D = reshape(Us, size(Us, 1), :), reshape(Ds, size(Ds, 1), :)
    c = MLPCore(rng, (size(U, 1), m.hidden..., size(D, 1)))
    params = Array{Float64}[c.W..., c.b...]
    opt = Adam(params)
    for i in 1:m.iterations
        idx = rand(rng, axes(U, 2), m.batch)
        Ub = U[:, idx]
        m.noise > 0 && (Ub .+= m.noise .* randn(rng, size(Ub)))
        _, g = loss_and_gradient(c, Ub, D[:, idx])
        adam_update!(opt, params, g, cosine_rate(m.lr, i, m.iterations))
    end
    return c
end

"""
    LSTM(; hidden=48, iterations=3000, batch=32, seqlen=32, lr=5e-3, noise=0.0)

LSTM（長短期記憶, Hochreiter & Schmidhuber 1997）。記憶を持つ再帰型ニューラルネットワークで、
RC と違って再帰結合の重みもすべて学習する。`seqlen` は 1 回の逆伝播でさかのぼる長さ。
"""
Base.@kwdef struct LSTM <: ForecastMethod
    hidden::Int = 48
    iterations::Int = 3000
    batch::Int = 32
    seqlen::Int = 32
    lr::Float64 = 5e-3
    noise::Float64 = 0.0
end
method_label(::LSTM) = "LSTM"

struct LSTMCore
    W::Matrix{Float64}       # 4n × (nin + n)：入力・忘却・候補・出力ゲートの重み
    b::Vector{Float64}
    V::Matrix{Float64}       # 出力 × (n + nin)
    c::Vector{Float64}
end
memory_dim(c::LSTMCore) = size(c.W, 1) ÷ 2       # [h; c]
warmup_steps(::LSTMCore) = 50

function LSTMCore(rng::AbstractRNG, nin, n, nout)
    W = randn(rng, 4n, nin + n) ./ sqrt(nin + n)
    b = zeros(4n)
    b[n+1:2n] .= 1                                # 忘却ゲートは「覚えておく」側から始める
    return LSTMCore(W, b, randn(rng, nout, n + nin) ./ sqrt(n + nin), zeros(nout))
end

logistic(x) = 1 / (1 + exp(-x))

function lstm_cell(c::LSTMCore, U, h, s)
    n = size(h, 1)
    Z = vcat(U, h)
    A = c.W * Z .+ c.b
    i, f, o = logistic.(A[1:n, :]), logistic.(A[n+1:2n, :]), logistic.(A[3n+1:4n, :])
    g = tanh.(A[2n+1:3n, :])
    s2 = f .* s .+ i .* g
    ts = tanh.(s2)
    return o .* ts, s2, (; Z, i, f, g, o, s, ts)
end

function core_step(c::LSTMCore, U::AbstractMatrix, M::AbstractMatrix)
    n = size(M, 1) ÷ 2
    h, s, _ = lstm_cell(c, U, M[1:n, :], M[n+1:end, :])
    return c.V * vcat(h, U) .+ c.c, vcat(h, s)
end

"""系列 `U`, `D`（成分 × バッチ × 時刻）の平均二乗誤差と勾配（通時的逆伝播, BPTT）。最初の `burn` ステップは損失に含めない。"""
function loss_and_gradient(c::LSTMCore, U::AbstractArray{<:Real,3}, D::AbstractArray{<:Real,3}; burn=0)
    n, B, T = size(c.W, 1) ÷ 4, size(U, 2), size(U, 3)
    h, s = zeros(n, B), zeros(n, B)
    tape = Vector{Any}(undef, T)
    N = size(D, 1) * B * (T - burn)
    loss = 0.0
    for t in 1:T
        h, s, k = lstm_cell(c, U[:, :, t], h, s)
        Y = vcat(h, U[:, :, t])
        E = t > burn ? c.V * Y .+ c.c .- D[:, :, t] : zeros(size(D, 1), B)
        loss += sum(abs2, E) / N
        tape[t] = (k, Y, (2 / N) .* E)
    end
    gW, gb, gV, gc = zero(c.W), zero(c.b), zero(c.V), zero(c.c)
    δh, δs = zeros(n, B), zeros(n, B)
    for t in T:-1:1
        k, Y, E = tape[t]
        mul!(gV, E, Y', 1.0, 1.0)
        gc .+= vec(sum(E; dims=2))
        δh = δh .+ c.V[:, 1:n]' * E
        δs = δs .+ δh .* k.o .* (1 .- k.ts .^ 2)
        δA = vcat(δs .* k.g .* k.i .* (1 .- k.i), δs .* k.s .* k.f .* (1 .- k.f),
                  δs .* k.i .* (1 .- k.g .^ 2), δh .* k.ts .* k.o .* (1 .- k.o))
        mul!(gW, δA, k.Z', 1.0, 1.0)
        gb .+= vec(sum(δA; dims=2))
        δh = (c.W'*δA)[end-n+1:end, :]
        δs = δs .* k.f
    end
    return loss, Array{Float64}[gW, gb, gV, gc]
end

function fit_core(m::LSTM, Us, Ds, rng)
    nin, nseq, T = size(Us)
    T >= m.seqlen || throw(ArgumentError("学習データの長さ $T が seqlen=$(m.seqlen) より短いです"))
    c = LSTMCore(rng, nin, m.hidden, size(Ds, 1))
    params = Array{Float64}[c.W, c.b, c.V, c.c]
    opt = Adam(params)
    U, D = zeros(nin, m.batch, m.seqlen), zeros(size(Ds, 1), m.batch, m.seqlen)
    for i in 1:m.iterations
        for j in 1:m.batch
            q, t0 = rand(rng, 1:nseq), rand(rng, 0:T-m.seqlen)
            U[:, j, :] = view(Us, :, q, t0+1:t0+m.seqlen)
            D[:, j, :] = view(Ds, :, q, t0+1:t0+m.seqlen)
        end
        m.noise > 0 && (U .+= m.noise .* randn(rng, size(U)))
        _, g = loss_and_gradient(c, U, D; burn=m.seqlen ÷ 4)
        adam_update!(opt, params, g, cosine_rate(m.lr, i, m.iterations))
    end
    return c
end
