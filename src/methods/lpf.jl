# 局所粒子フィルタ（LPF）
#
# 粒子フィルタの重みを状態の成分（格子点）ごとに、近くの観測だけで計算する
# （Penny & Miyoshi 2016; Farchi & Bocquet 2018 の LPF^x）。格子点 i の局所的な対数尤度は
#   ℓ_ij = −½ (y − H x_j)ᵀ R⁻¹_loc,i (y − H x_j),   (R⁻¹_loc,i)_{ll'} = √w_il (R⁻¹)_{ll'} √w_il'
# で、w_il は格子点 i と観測 l の距離に応じた Gaspari–Cohn 関数の値（LETKF と同じ R 局所化）。
# 格子点ごとに系統リサンプリングを行い、成分 i の値だけを選び直す。隣り合う格子点で
# 選ばれる粒子がなるべくそろうよう、すべての格子点で同じ一様乱数を使う。
# 毎回の解析で必ずリサンプリングし、そのあとジッター（小さな摂動）を加える。
# 局所化しない（`loc_radius = Inf`）と、毎回リサンプリングする通常の SIR 粒子フィルタと一致する。

"""
    LocalParticleFilter(; n=100, loc_radius=Inf, jitter=0.1)

局所粒子フィルタ。
- `n`          : 粒子数
- `loc_radius` : 局所化半径（`Inf` なら局所化しない）
- `jitter`     : リサンプリング後に加える摂動の標準偏差
"""
Base.@kwdef struct LocalParticleFilter <: DAMethod
    n::Int = 100
    loc_radius::Float64 = Inf
    jitter::Float64 = 0.1
end

init_filter(method::LocalParticleFilter, exp::TwinExperiment, rng) =
    EnsembleState(initial_ensemble(exp, method.n, rng))

"""系統リサンプリングを、与えた一様乱数 `u0` ∈ [0, 1/n) で行う。"""
function systematic_resample(w::AbstractVector, u0::Real)
    n = length(w)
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

"""対数重みを正規化した重み。"""
function normalized_weights(lw)
    lw = lw .- maximum(lw)
    w = exp.(lw)
    return w ./ sum(w)
end

function analysis!(st::EnsembleState, method::LocalParticleFilter, obs::AbstractObs, y, rng)
    nx, n = size(st.E)
    Rinv = inv(obs.R)
    innov = y .- observe_members(obs, st.E)            # ny × n
    locs = obs_locations(obs)
    u0 = rand(rng) / n                   # すべての格子点で共通の乱数
    Ea = similar(st.E)
    for i in 1:nx
        wloc = [isinf(method.loc_radius) ? 1.0 :
                gaspari_cohn(cyclic_distance(i, l, nx) / method.loc_radius) for l in locs]
        sw = sqrt.(wloc)
        Rl = sw .* Rinv .* sw'
        lw = [-dot(view(innov, :, j), Rl * view(innov, :, j)) / 2 for j in 1:n]
        idx = systematic_resample(normalized_weights(lw), u0)
        Ea[i, :] = st.E[i, idx]
    end
    st.E = Ea .+ method.jitter .* randn(rng, nx, n)
    return st
end

assimilate(method::LocalParticleFilter, exp::TwinExperiment; rng::AbstractRNG=Xoshiro(1)) =
    run_filter(method, exp, "LPF"; rng)
