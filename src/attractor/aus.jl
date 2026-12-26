# 不安定部分空間での同化（AUS: Assimilation in the Unstable Subspace）
#
# カオス系では、同化を繰り返すと予報誤差は「成長する方向と中立な方向」だけに集まる（Trevisan & Palatella 2011）。
# そこで、共分散を m 本の摂動 X（nx×m）で P = X Xᵀ と表し、その張る空間の中だけで解析する。
#   予報：xf = M(xa),  Xf = √ρ · M Xa                       （M は接線形モデル）
#   直交化：Xf = E T（E は正規直交）,  Γ = T Tᵀ
#   解析：K = E Γ (HE)ᵀ [(HE) Γ (HE)ᵀ + R]⁻¹
#         xa = xf + K (y − H xf),  Γa = Γ − Γ (HE)ᵀ [⋯]⁻¹ (HE) Γ,  Xa = E Γa^{1/2}
# m が状態の次元と等しければ EKF と一致する。

"""
    EKF_AUS(; m=2, inflation=1.0)

不安定部分空間に限った拡張カルマンフィルタ（EKF-AUS）。
- `m`         : 使う方向の数。非負のリヤプノフ指数の数（`lyapunov_spectrum` で求める）が目安
- `inflation` : 1 モデルステップあたりの乗算的インフレーション係数 ρ（`EKF` と同じ）
"""
Base.@kwdef struct EKF_AUS <: DAMethod
    m::Int = 2
    inflation::Float64 = 1.0
end

mutable struct AUSState
    x::Vector{Float64}
    X::Matrix{Float64}      # nx × m、P = X Xᵀ
end

function init_filter(method::EKF_AUS, exp::TwinExperiment, rng)
    nx = state_dim(exp.model)
    1 <= method.m <= nx || throw(ArgumentError("m=$(method.m) は 1 以上、状態の次元 $nx 以下にしてください"))
    # 初期の方向は乱数で選ぶ。接線形モデルで進めるうちに、成長しやすい方向へそろっていく
    E, _ = orthonormalize(randn(rng, nx, method.m))
    return AUSState(copy(exp.xb0), exp.σb0 .* E)
end

function forecast_step!(st::AUSState, method::EKF_AUS, model)
    st.x, X = tl_columns(model, st.x, st.X)
    st.X = sqrt(method.inflation) .* X
    return st
end

function analysis!(st::AUSState, ::EKF_AUS, obs::LinearObs, y, rng)
    F = qr(st.X)
    E, T = Matrix(F.Q), F.R
    Γ = T * T'
    HE = obs.H * E
    G = Γ * HE' / Symmetric(HE * Γ * HE' + obs.R)
    st.x = st.x + E * (G * (y - obs.H * st.x))
    λ, U = eigen(Symmetric(Γ - G * HE * Γ))
    st.X = E * U * Diagonal(sqrt.(max.(λ, 0.0)))
    return st
end

estimate(st::AUSState) = st.x
spread(st::AUSState) = sqrt(sum(abs2, st.X) / length(st.x))

assimilate(method::EKF_AUS, exp::TwinExperiment; rng::AbstractRNG=Xoshiro(1)) =
    run_filter(method, exp, "EKF-AUS"; rng)
