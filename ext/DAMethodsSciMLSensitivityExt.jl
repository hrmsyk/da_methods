# SciMLSensitivity.jl + Zygote.jl による 4D-Var の勾配（逆モード自動微分）
#
# `using DAMethods, SciMLSensitivity, Zygote` としたときだけ読み込まれる拡張モジュール。
# SciMLSensitivity は重い依存なので、Colab などで使わない場合は読み込まなくてよい。
#
# 勾配は連続随伴法（InterpolatingAdjoint, ベクトル・ヤコビアン積は Zygote）で計算する。
# 手書き随伴（離散随伴）とは離散化の違いの分だけ差が出るが、刻みを細かくすると一致する。
module DAMethodsSciMLSensitivityExt

using DAMethods
using DAMethods: Var4DWindow, params
using LinearAlgebra
using SciMLSensitivity
using Zygote
using OrdinaryDiffEqLowOrderRK: ODEProblem, solve, RK4

# Zygote で微分しやすいよう、通常の Vector を返す右辺を別に用意する
l63_rhs(u, p, t) = [p[1] * (u[2] - u[1]), u[1] * (p[2] - u[3]) - u[2], u[1] * u[2] - p[3] * u[3]]

function DAMethods.var4d_gradient_zygote(w::Var4DWindow, x0)
    w.obs isa DAMethods.LinearObs || throw(ArgumentError("gradient=:zygote は線形の観測だけに対応しています"))
    m = w.model
    dt = m.dt
    tsave = w.obs_steps .* dt
    pv = collect(float.(params(m)))
    prob = ODEProblem{false}(l63_rhs, collect(float.(x0)), (0.0, w.nsteps * dt), pv)
    sensealg = InterpolatingAdjoint(autojacvec=ZygoteVJP())
    H, Rinv, Binv, yo, xb = w.obs.H, w.Rinv, w.Binv, w.yo, w.xb
    function J(u0)
        # p も明示的に渡す（prob.p を Zygote に微分させないため。SciMLBase v3.63 の
        # problem_literal_getfield_pullback が :p で MethodError になる不具合の回避）
        sol = solve(prob, RK4(); u0=u0, p=pv, dt=dt, adaptive=false, saveat=tsave, sensealg=sensealg)
        Jo = sum(1:length(tsave)) do j
            d = yo[:, j] - H * sol.u[j]
            dot(d, Rinv * d) / 2
        end
        db = u0 - xb
        return dot(db, Binv * db) / 2 + Jo
    end
    g, = Zygote.gradient(J, collect(float.(x0)))
    return g
end

end
