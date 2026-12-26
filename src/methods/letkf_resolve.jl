# LETKF に「解き直し」を 1 回加えた手法
#
# LETKF の解析は、観測時刻 t1 の予報アンサンブルだけを使う 1 回の線形更新である。ここでは、
#   1. t1 の観測で求めた変換行列 T_i（格子点 i ごと、LETKF と同じ）を、前回の解析時刻 t0 のアンサンブルに掛け、
#   2. 直した t0 のアンサンブルを t1 まで積分し直して、t1 の解析アンサンブルとする。
# 観測はサイクルごとに 1 回しか使わない。局所化しなければ、ガウス・ニュートン法の反復を 1 回で止めた IEnKF
#（Bocquet & Sakov 2012）と一致する。ラグ 1 のスムーザーで直した初期値から予報し直すという考え方は、
# SIEnKS（Grudzien & Bocquet 2022）と同じである。

"""
    ResolveLETKF(; m=10, inflation=1.0, loc_radius=Inf)

解き直しを 1 回行う LETKF。観測で前回の解析時刻のアンサンブルを直し、そこから予報し直す。
- `m`          : アンサンブル数
- `inflation`  : 乗算的インフレーション係数 ρ（解析後の摂動を √ρ 倍してから次の予報を始める）
- `loc_radius` : 局所化半径（`Inf` なら局所化しない。このとき `IEnKF(maxiter=1)` に相当する）

モデルの計算量は、同じメンバー数の LETKF の 2 倍になる。
"""
Base.@kwdef struct ResolveLETKF <: DAMethod
    m::Int = 10
    inflation::Float64 = 1.0
    loc_radius::Float64 = Inf
end

function init_filter(method::ResolveLETKF, exp::TwinExperiment, rng)
    E = initial_ensemble(exp, method.m, rng)
    return IEnKFState(exp.model, E, copy(E), 0, Int[])
end

function forecast_step!(st::IEnKFState, ::ResolveLETKF, model)
    forecast_ensemble!(st.E, model)
    st.k += 1
    return st
end

function analysis!(st::IEnKFState, method::ResolveLETKF, obs::AbstractObs, y, rng)
    nx, m = size(st.E)
    xm, X = mean_and_perturbations(st.E, 1.0)
    yb, Yb = observed_ensemble(obs, xm, X)
    Ts = ensemble_transforms(nx, Yb, y - yb, inv(obs.R), m, obs_locations(obs), method.loc_radius)
    x0, X0 = mean_and_perturbations(st.E0, 1.0)
    Ea = propagate_ensemble(st.model, apply_transforms(x0, X0, Ts), st.k)   # t0 を直して t1 まで予報し直す
    # 次の予報をインフレーション後のアンサンブルから始めるので、予報を余分に計算しなくてよい
    xa, Xa = mean_and_perturbations(Ea, method.inflation)
    st.E = xa .+ Xa
    st.E0 = copy(st.E)
    st.k = 0
    push!(st.niter, 1)
    return st
end

function assimilate(method::ResolveLETKF, exp::TwinExperiment; rng::AbstractRNG=Xoshiro(1))
    return run_filter(method, exp, "LETKF+1"; rng)
end
