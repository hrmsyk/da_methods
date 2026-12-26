# 反復型アンサンブルカルマンフィルタ（IEnKF）
#
# Sakov, Oliver & Bertino (2012) の反復 EnKF を、Bocquet & Sakov (2012) の
# アンサンブル空間での定式化（変換版, transform variant）で実装する。
#
# 前回の解析時刻 t0 のアンサンブル（平均 x̄0, 摂動 X0）を出発点として、
#   x0 = x̄0 + X0 w
# の重み w について、次の観測時刻 t1 の観測との差を最小にする
#   J(w) = ½ (m−1) ‖w‖² + ½ (y − H M(x0))ᵀ R⁻¹ (y − H M(x0))
# をガウス・ニュートン法で解く。毎回の反復でアンサンブルを t0 から t1 まで積分し直すので、
# 予報モデルの非線形性を解析に取り込める（線形モデルなら 1 回の反復で ETKF と一致する）。

"""
    IEnKF(; m=10, inflation=1.0, maxiter=10, tol=1e-4)

反復型アンサンブルカルマンフィルタ（変換版）。
- `m`         : アンサンブル数
- `inflation` : 乗算的インフレーション係数 ρ（t0 の摂動を √ρ 倍する）
- `maxiter`   : ガウス・ニュートン法の最大反復回数
- `tol`       : 収束判定（重みの更新量 ‖Δw‖ の閾値）
"""
Base.@kwdef struct IEnKF <: DAMethod
    m::Int = 10
    inflation::Float64 = 1.0
    maxiter::Int = 10
    tol::Float64 = 1e-4
end

mutable struct IEnKFState{M}
    model::M              # 予報モデル（解析で t0 から積分し直すのに使う）
    E::Matrix{Float64}    # 現在のアンサンブル（予報）
    E0::Matrix{Float64}   # 前回の解析時刻のアンサンブル
    k::Int                # 前回の解析から進めたステップ数
    niter::Vector{Int}    # 各解析での反復回数
end

function init_filter(method::IEnKF, exp::TwinExperiment, rng)
    E = initial_ensemble(exp, method.m, rng)
    return IEnKFState(exp.model, E, copy(E), 0, Int[])
end

function forecast_step!(st::IEnKFState, ::IEnKF, model)
    forecast_ensemble!(st.E, model)
    st.k += 1
    return st
end
estimate(st::IEnKFState) = vec(mean(st.E; dims=2))
spread(st::IEnKFState) = ensemble_spread(st.E)

"""アンサンブル `E0` の各メンバーを `k` ステップ積分した行列。"""
function propagate_ensemble(model, E0::AbstractMatrix, k::Integer)
    E = similar(E0)
    for i in axes(E0, 2)
        E[:, i] = forecast(model, view(E0, :, i), k)
    end
    return E
end

"""
    iterative_analysis(model, obs, y, E0, k, inflation, maxiter, tol) -> (E0a, 反復回数)

`k` ステップ後の観測 `y` に合うように、出発時刻のアンサンブル `E0` を直す（IEnKF・IEnKS の解析）。
"""
function iterative_analysis(model, obs, y, E0, k, inflation, maxiter, tol)
    m = size(E0, 2)
    x0, X0 = mean_and_perturbations(E0, inflation)
    Rinv = inv(obs.R)
    w = zeros(m)
    T = Matrix{Float64}(I, m, m)
    niter = 0
    for it in 1:maxiter
        niter = it
        Hy = observe_members(obs, propagate_ensemble(model, x0 .+ X0 * (w .+ T), k))
        ybar = vec(mean(Hy; dims=2))
        Y = (Hy .- ybar) / T                     # 観測空間の感度（摂動の変換 T を戻す）
        grad = (m - 1) .* w .- Y' * (Rinv * (y .- ybar))
        Hess = Symmetric((m - 1) * I + Y' * Rinv * Y)
        dw = Hess \ grad
        w .-= dw
        T = real.(sqrt(Symmetric((m - 1) .* Matrix(inv(Hess)))))
        norm(dw) < tol && break
    end
    return x0 .+ X0 * (w .+ T), niter
end

function analysis!(st::IEnKFState, method::IEnKF, obs::AbstractObs, y, rng)
    E0, niter = iterative_analysis(st.model, obs, y, st.E0, st.k, method.inflation, method.maxiter, method.tol)
    st.E = propagate_ensemble(st.model, E0, st.k)
    st.E0 = copy(st.E)
    st.k = 0
    push!(st.niter, niter)
    return st
end

function assimilate(method::IEnKF, exp::TwinExperiment; rng::AbstractRNG=Xoshiro(1))
    return run_filter(method, exp, "IEnKF"; rng)
end
