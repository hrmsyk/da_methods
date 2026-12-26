# 観測を 1 つずつ同化するアンサンブルフィルタ（EAKF, RHF）
#
# 観測誤差が互いに無相関なら、観測は 1 つずつ順に同化してよい。各観測の同化は 2 段階に分かれる：
#   1. 観測空間（スカラー）で、観測に相当する予報値 z_j = h(x_j) を解析値 z_j + Δz_j に直す
#   2. 状態の各成分へ線形回帰で配る：Δx_ij = ρ_i · cov(x_i, z) / var(z) · Δz_j   （ρ_i は局所化の重み）
#
# 2 つの手法は 1 段階目だけが違う：
#   - EAKF（Anderson 2001）：z の事前分布を正規分布とみなし、平均と分散をカルマンフィルタの式に合わせる
#   - RHF（Anderson 2010）：z の事前分布を、並べ替えた m 個のメンバーで区切った m+1 区間に確率 1/(m+1) ずつを
#     置くランクヒストグラムで表し、ベイズの定理で更新した分布の分位点へメンバーを動かす

abstract type AbstractSerialFilter <: AbstractEnKF end

"""
    EAKF(; m=10, inflation=1.0, loc_radius=Inf)

アンサンブル調整カルマンフィルタ（Anderson 2001）。観測を 1 つずつ同化する決定論的な EnKF。
"""
Base.@kwdef struct EAKF <: AbstractSerialFilter
    m::Int = 10
    inflation::Float64 = 1.0
    loc_radius::Float64 = Inf
end

"""
    RHF(; m=10, inflation=1.0, loc_radius=Inf)

ランクヒストグラムフィルタ（Anderson 2010）。観測空間の事前分布に正規分布を仮定しない。
状態への反映は EAKF と同じ線形回帰なので、非ガウス性を扱うのは観測に相当する量についてだけである。
"""
Base.@kwdef struct RHF <: AbstractSerialFilter
    m::Int = 10
    inflation::Float64 = 1.0
    loc_radius::Float64 = Inf
end

normcdf(z) = erfc(-z / sqrt(2)) / 2
norminvcdf(q) = -sqrt(2) * erfcinv(2q)

"""EAKF の観測空間での更新：予報値 `z`、観測 `y`、観測誤差分散 `r` から解析値を返す。"""
function observation_update(::EAKF, z, y, r)
    zm, s2 = mean(z), var(z)
    va = s2 * r / (s2 + r)
    return va * (zm / s2 + y / r) .+ sqrt(va / s2) .* (z .- zm)
end

"""
    observation_update(::RHF, z, y, r)

RHF の観測空間での更新。両端の区間は、標準偏差が標本標準偏差に等しく、外側の確率が 1/(m+1) になる正規分布の裾とし、
尤度（正規分布）との積を解析的に求める。内側の区間では、事前分布を一様、尤度を両端の値の平均とする。
"""
function observation_update(::RHF, z, y, r)
    m = length(z)
    order = sortperm(z)
    zs = z[order]
    σ = std(z)
    q0 = 1 / (m + 1)
    loglik(h) = -(y - h)^2 / 2r - log(r) / 2
    # 裾の正規分布 N(μ, σ²) と尤度 N(y; h, r) の積 = A · N(μp, σp²)
    δ = σ * norminvcdf(1 - q0)                     # 裾の平均は、端のメンバーから δ だけ内側
    σp = sqrt(σ^2 * r / (σ^2 + r))
    post(μ) = (μp=(μ * r + y * σ^2) / (σ^2 + r), logA=-(y - μ)^2 / 2(σ^2 + r) - log(σ^2 + r) / 2)
    lo, hi = post(zs[1] + δ), post(zs[m] - δ)
    ll = loglik.(zs)
    c = max(maximum(ll), lo.logA, hi.logA)         # 桁あふれを防ぐ共通の基準
    L = exp.(ll .- c)
    Alo, Ahi = exp(lo.logA - c), exp(hi.logA - c)
    # 各区間の事後の確率（正規化前）
    mass = Vector{Float64}(undef, m + 1)
    mass[1] = Alo * normcdf((zs[1] - lo.μp) / σp)
    mass[m+1] = Ahi * normcdf(-(zs[m] - hi.μp) / σp)
    for i in 1:m-1
        mass[i+1] = q0 * (L[i] + L[i+1]) / 2
    end
    total = sum(mass)
    cum = cumsum(mass)
    za = similar(zs)
    k = 1
    for i in 1:m
        target = i * q0 * total                    # i 番目のメンバーは事後分布の i/(m+1) 分位点
        while k < m + 1 && cum[k] < target
            k += 1
        end
        if k == 1
            za[i] = lo.μp + σp * norminvcdf(target / Alo)
        elseif k == m + 1
            za[i] = hi.μp - σp * norminvcdf((total - target) / Ahi)
        else
            f = (target - cum[k-1]) / mass[k]
            za[i] = zs[k-1] + f * (zs[k] - zs[k-1])
        end
    end
    out = similar(z)
    out[order] = za
    return out
end

function analysis!(st::EnsembleState, method::AbstractSerialFilter, obs::AbstractObs, y, rng)
    isdiag(obs.R) || throw(ArgumentError("観測を 1 つずつ同化するには、観測誤差が無相関（R が対角行列）でなければなりません"))
    nx, m = size(st.E)
    xm, X = mean_and_perturbations(st.E, method.inflation)
    E = xm .+ X
    for (l, loc) in enumerate(obs_locations(obs))
        z = observe_members(obs, E)[l, :]
        zm, s2 = mean(z), var(z)
        s2 > 0 || continue                         # 全メンバーの観測相当値が同じなら修正できない
        Δz = observation_update(method, z, y[l], obs.R[l, l]) .- z
        for i in 1:nx
            ρ = isinf(method.loc_radius) ? 1.0 : gaspari_cohn(cyclic_distance(i, loc, nx) / method.loc_radius)
            ρ > 0 || continue
            b = dot(view(E, i, :), z .- zm) / ((m - 1) * s2)
            E[i, :] .+= (ρ * b) .* Δz
        end
    end
    st.E = E
    return st
end

assimilate(method::EAKF, exp::TwinExperiment; rng::AbstractRNG=Xoshiro(1)) = run_filter(method, exp, "EAKF"; rng)
assimilate(method::RHF, exp::TwinExperiment; rng::AbstractRNG=Xoshiro(1)) = run_filter(method, exp, "RHF"; rng)
