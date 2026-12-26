# 拡張カルマンフィルタ（EKF）
#
#   予報：xf = M(xa),  Pf = ρ · M Pa Mᵀ + Q      （M は接線形モデル、ρ は乗算的インフレーション）
#   解析：K = Pf Hᵀ (H Pf Hᵀ + R)⁻¹
#         xa = xf + K (y − H xf),  Pa = (I − K H) Pf
#         （観測演算子が非線形なら、H は予報値のまわりのヤコビアン）

"""
    EKF(; P0=nothing, Q=nothing, inflation=1.0, jac=:tl)

拡張カルマンフィルタ。
- `P0`        : 初期誤差共分散（省略時は σb0² I）
- `Q`         : 1 モデルステップあたりのモデル誤差共分散（省略時は 0）
- `inflation` : 1 モデルステップあたりの乗算的インフレーション係数 ρ
- `jac`       : 接線形モデルの計算方法。`:tl`（手書き）または `:autodiff`（ForwardDiff）
"""
Base.@kwdef struct EKF <: DAMethod
    P0::Union{Nothing,Matrix{Float64}} = nothing
    Q::Union{Nothing,Matrix{Float64}} = nothing
    inflation::Float64 = 1.0
    jac::Symbol = :tl
end

mutable struct EKFState
    x::Vector{Float64}
    P::Matrix{Float64}
end

function init_filter(method::EKF, exp::TwinExperiment, rng)
    nx = state_dim(exp.model)
    P0 = something(method.P0, Matrix(exp.σb0^2 * I, nx, nx))
    return EKFState(copy(exp.xb0), copy(P0))
end

function forecast_step!(st::EKFState, method::EKF, model)
    M = if method.jac === :tl
        tl_matrix(model, st.x, 1)
    elseif method.jac === :autodiff
        autodiff_matrix(model, st.x, 1)
    else
        throw(ArgumentError("unknown jac $(method.jac)"))
    end
    st.x = forecast(model, st.x, 1)
    P = method.inflation * (M * st.P * M')
    method.Q === nothing || (P += method.Q)
    st.P = Matrix(Symmetric(P))
    return st
end

function analysis!(st::EKFState, ::EKF, obs::AbstractObs, y, rng)
    H, R = obs_jacobian(obs, st.x), obs.R
    K = st.P * H' / (H * st.P * H' + R)
    st.x = st.x + K * (y - observe(obs, st.x))
    st.P = Matrix(Symmetric((I - K * H) * st.P))
    return st
end

estimate(st::EKFState) = st.x
spread(st::EKFState) = sqrt(tr(st.P) / length(st.x))

assimilate(method::EKF, exp::TwinExperiment; rng::AbstractRNG=Xoshiro(1)) =
    run_filter(method, exp, "EKF"; rng)
