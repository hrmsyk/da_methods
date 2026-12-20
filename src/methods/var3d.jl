# 3次元変分法（3D-Var）
#
#   J(x) = ½ (x − xb)ᵀ B⁻¹ (x − xb) + ½ (y − Hx)ᵀ R⁻¹ (y − Hx)
#
# 観測演算子が線形なので、J の最小点は次の閉じた形で書ける（最適内挿 OI と同じ）：
#   xa = xb + B Hᵀ (H B Hᵀ + R)⁻¹ (y − H xb)
# `solver=:optim` を指定すると、同じ J を L-BFGS で数値的に最小化する（教材用）。

"""
    ThreeDVar(B; solver=:analytic)

背景誤差共分散 `B`（時間的に一定）を用いる 3D-Var。
`solver` は `:analytic`（閉じた形）または `:optim`（L-BFGS による J の最小化）。
"""
struct ThreeDVar{TB<:AbstractMatrix} <: DAMethod
    B::TB
    solver::Symbol
end
ThreeDVar(B::AbstractMatrix; solver::Symbol=:analytic) = ThreeDVar(B, solver)

mutable struct Var3DState
    x::Vector{Float64}
end

init_filter(::ThreeDVar, exp::TwinExperiment, rng) = Var3DState(copy(exp.xb0))
forecast_step!(st::Var3DState, ::ThreeDVar, model) = (st.x = forecast(model, st.x, 1); st)
estimate(st::Var3DState) = st.x
spread(::Var3DState) = NaN

"""
    var3d_cost(x, xb, Binv, obs, y)

3D-Var のコスト関数 J(x)。
"""
function var3d_cost(x, xb, Binv, obs::LinearObs, y)
    db = x - xb
    do_ = y - obs.H * x
    return (dot(db, Binv * db) + dot(do_, obs.R \ do_)) / 2
end

function analysis!(st::Var3DState, method::ThreeDVar, obs::LinearObs, y, rng)
    B, H, R = method.B, obs.H, obs.R
    xb = st.x
    if method.solver === :analytic
        K = B * H' / (H * B * H' + R)
        st.x = xb + K * (y - H * xb)
    elseif method.solver === :optim
        Binv = inv(B)
        f(x) = var3d_cost(x, xb, Binv, obs, y)
        g!(G, x) = (G .= Binv * (x - xb) - H' * (R \ (y - H * x)))
        res = Optim.optimize(f, g!, copy(xb), Optim.LBFGS(),
                             Optim.Options(g_abstol=1e-10, iterations=200))
        st.x = Optim.minimizer(res)
    else
        throw(ArgumentError("unknown solver $(method.solver)"))
    end
    return st
end

assimilate(method::ThreeDVar, exp::TwinExperiment; rng::AbstractRNG=Xoshiro(1)) =
    run_filter(method, exp, "3D-Var"; rng)
