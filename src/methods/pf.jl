# 粒子フィルタ（SIR: sampling importance resampling）
#
#   予報：各粒子を非線形モデルで積分
#   解析：尤度 p(y | x_i) ∝ exp(−½ (y − H x_i)ᵀ R⁻¹ (y − H x_i)) で重みを更新
#         有効粒子数 Neff = 1 / Σ w_i² が閾値を下回ったら系統リサンプリングし、
#         粒子の縮退を防ぐため小さな摂動（jitter）を加える

"""
    ParticleFilter(; n=100, resample_threshold=0.5, jitter=0.1)

SIR 粒子フィルタ。
- `n`                  : 粒子数
- `resample_threshold` : Neff / n がこの値を下回るとリサンプリング
- `jitter`             : リサンプリング後に加える摂動の標準偏差
"""
Base.@kwdef struct ParticleFilter <: DAMethod
    n::Int = 100
    resample_threshold::Float64 = 0.5
    jitter::Float64 = 0.1
end

mutable struct ParticleState
    E::Matrix{Float64}    # nx × n
    logw::Vector{Float64} # 対数重み（正規化済み）
    nresample::Int
end

function init_filter(method::ParticleFilter, exp::TwinExperiment, rng)
    E = initial_ensemble(exp, method.n, rng)
    return ParticleState(E, fill(-log(method.n), method.n), 0)
end

forecast_step!(st::ParticleState, ::ParticleFilter, model) = (forecast_ensemble!(st.E, model); st)

weights(st::ParticleState) = exp.(st.logw)
estimate(st::ParticleState) = st.E * weights(st)
function spread(st::ParticleState)
    w = weights(st)
    xm = st.E * w
    return sqrt(sum(w' .* abs2.(st.E .- xm)) / size(st.E, 1))
end

"""
    systematic_resample(w, rng)

系統リサンプリング。重み `w`（和 1）に従って選んだ粒子番号のベクトルを返す。
"""
function systematic_resample(w::AbstractVector, rng::AbstractRNG)
    n = length(w)
    u0 = rand(rng) / n
    c = cumsum(w)
    c[end] = 1.0
    idx = Vector{Int}(undef, n)
    j = 1
    for i in 1:n
        u = u0 + (i - 1) / n
        while u > c[j]
            j += 1
        end
        idx[i] = j
    end
    return idx
end

effective_sample_size(w) = 1 / sum(abs2, w)

function analysis!(st::ParticleState, method::ParticleFilter, obs::AbstractObs, y, rng)
    n = size(st.E, 2)
    Rinv = inv(obs.R)
    innov = y .- observe_members(obs, st.E)
    loglik = [-dot(innov[:, i], Rinv * innov[:, i]) / 2 for i in 1:n]
    lw = st.logw .+ loglik
    lw .-= maximum(lw)
    lw .-= log(sum(exp, lw))
    st.logw = lw
    w = exp.(lw)
    if effective_sample_size(w) < method.resample_threshold * n
        idx = systematic_resample(w, rng)
        st.E = st.E[:, idx] .+ method.jitter .* randn(rng, size(st.E, 1), n)
        st.logw = fill(-log(n), n)
        st.nresample += 1
    end
    return st
end

function assimilate(method::ParticleFilter, exp::TwinExperiment; rng::AbstractRNG=Xoshiro(1))
    return run_filter(method, exp, "PF"; rng)
end
