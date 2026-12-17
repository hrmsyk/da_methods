# アンサンブルカルマンフィルタ（EnKF）
#
# - PO 法（perturbed observations, Burgers et al. 1998; Houtekamer & Mitchell 1998）
# - ETKF（ensemble transform Kalman filter; Bishop et al. 2001, Hunt et al. 2007 の定式化）
# - LETKF（局所化 ETKF; Hunt et al. 2007）
#
# 共通の予報：各メンバーを非線形モデルで積分。
# 共通のインフレーション：解析直前に予報摂動を √ρ 倍する（乗算的インフレーション）。

abstract type AbstractEnKF <: DAMethod end

"""
    EnKF_PO(; m=10, inflation=1.0)

摂動観測法の EnKF。`m` はアンサンブル数、`inflation` は乗算的インフレーション係数 ρ。
"""
Base.@kwdef struct EnKF_PO <: AbstractEnKF
    m::Int = 10
    inflation::Float64 = 1.0
end

"""
    ETKF(; m=10, inflation=1.0)

アンサンブル変換カルマンフィルタ（決定論的な平方根フィルタ）。
"""
Base.@kwdef struct ETKF <: AbstractEnKF
    m::Int = 10
    inflation::Float64 = 1.0
end

"""
    LETKF(; m=10, inflation=1.0, loc_radius=Inf)

局所化 ETKF。状態の各成分ごとに、近い観測ほど重く（R⁻¹ を Gaspari–Cohn 関数で重み付け）
解析する。Lorenz-63 には空間構造がないので、成分番号の差（周期的、最大 1）を距離とみなす。
`loc_radius = Inf` のときは ETKF と一致する。
"""
Base.@kwdef struct LETKF <: AbstractEnKF
    m::Int = 10
    inflation::Float64 = 1.0
    loc_radius::Float64 = Inf
end

mutable struct EnsembleState
    E::Matrix{Float64}   # nx × m
end

init_filter(method::AbstractEnKF, exp::TwinExperiment, rng) =
    EnsembleState(initial_ensemble(exp, method.m, rng))
forecast_step!(st::EnsembleState, ::DAMethod, model) = (forecast_ensemble!(st.E, model); st)
estimate(st::EnsembleState) = vec(mean(st.E; dims=2))
spread(st::EnsembleState) = ensemble_spread(st.E)

"""アンサンブル平均と（インフレーション後の）摂動。"""
function mean_and_perturbations(E, inflation)
    xm = vec(mean(E; dims=2))
    X = sqrt(inflation) .* (E .- xm)
    return xm, X
end

function analysis!(st::EnsembleState, method::EnKF_PO, obs::LinearObs, y, rng)
    m = size(st.E, 2)
    xm, X = mean_and_perturbations(st.E, method.inflation)
    Ef = xm .+ X
    H, R = obs.H, obs.R
    Y = H * X
    K = (X * Y' / (m - 1)) / (Y * Y' / (m - 1) + R)
    # 摂動観測（平均が厳密に y になるよう中心化する）
    D = cholesky(Symmetric(R)).L * randn(rng, obs_dim(obs), m)
    D .-= mean(D; dims=2)
    st.E = Ef + K * ((y .+ D) - H * Ef)
    return st
end

"""
    etkf_weights(Yb, d, Rinv, m)

ETKF の重み：平均の重み wa と変換行列 Wa を返す。
`Yb` は観測空間の予報摂動（ny×m）、`d = y − H x̄b`、`Rinv` は（重み付き）R⁻¹。
"""
function etkf_weights(Yb, d, Rinv, m)
    C = Yb' * Rinv
    Pa = inv(Symmetric((m - 1) * I + C * Yb))
    wa = Pa * (C * d)
    Wa = sqrt(Symmetric((m - 1) * Matrix(Pa)))   # 対称平方根
    return wa, real.(Wa)
end

function analysis!(st::EnsembleState, method::ETKF, obs::LinearObs, y, rng)
    m = size(st.E, 2)
    xm, X = mean_and_perturbations(st.E, method.inflation)
    H, R = obs.H, obs.R
    wa, Wa = etkf_weights(H * X, y - H * xm, inv(R), m)
    st.E = xm .+ X * (wa .+ Wa)
    return st
end

"""
    gaspari_cohn(r)

Gaspari & Cohn (1999) の 5 次区分有理関数。r = 距離 / 局所化半径、r ≥ 2 で 0。
"""
function gaspari_cohn(r::Real)
    r = abs(r)
    if r <= 1
        return 1 - 5r^2 / 3 + 5r^3 / 8 + r^4 / 2 - r^5 / 4
    elseif r < 2
        return 4 - 5r + 5r^2 / 3 + 5r^3 / 8 - r^4 / 2 + r^5 / 12 - 2 / (3r)
    else
        return 0.0
    end
end

"""観測演算子の各行が主に見ている状態成分の番号（観測の「位置」）。"""
obs_locations(obs::LinearObs) = [argmax(abs.(row)) for row in eachrow(obs.H)]

"""成分 i と j の距離（周期境界）。"""
cyclic_distance(i, j, n) = min(abs(i - j), n - abs(i - j))

function analysis!(st::EnsembleState, method::LETKF, obs::LinearObs, y, rng)
    nx, m = size(st.E)
    xm, X = mean_and_perturbations(st.E, method.inflation)
    H, R = obs.H, obs.R
    Yb = H * X
    d = y - H * xm
    Rinv = inv(R)
    locs = obs_locations(obs)
    Ea = similar(st.E)
    for i in 1:nx
        w = [isinf(method.loc_radius) ? 1.0 :
             gaspari_cohn(cyclic_distance(i, l, nx) / method.loc_radius) for l in locs]
        sel = findall(>(0), w)
        if isempty(sel)
            Ea[i, :] = xm[i] .+ X[i, :]
            continue
        end
        sw = sqrt.(w[sel])
        Rloc = sw .* Rinv[sel, sel] .* sw'     # 重み付き R⁻¹
        wa, Wa = etkf_weights(Yb[sel, :], d[sel], Rloc, m)
        Ea[i, :] = xm[i] .+ X[i:i, :] * (wa .+ Wa)
    end
    st.E = Ea
    return st
end

assimilate(method::EnKF_PO, exp::TwinExperiment; rng::AbstractRNG=Xoshiro(1)) =
    run_filter(method, exp, "EnKF-PO"; rng)
assimilate(method::ETKF, exp::TwinExperiment; rng::AbstractRNG=Xoshiro(1)) =
    run_filter(method, exp, "ETKF"; rng)
assimilate(method::LETKF, exp::TwinExperiment; rng::AbstractRNG=Xoshiro(1)) =
    run_filter(method, exp, "LETKF"; rng)
