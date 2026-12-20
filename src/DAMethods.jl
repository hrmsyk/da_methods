"""
    DAMethods

Lorenz-63 モデルを対象に、各種データ同化手法（3D-Var, 4D-Var, EKF, EnKF, 粒子フィルタ）を
実装・比較するためのパッケージ。
"""
module DAMethods

using LinearAlgebra
using Random
using Statistics
using StaticArrays
using ForwardDiff
import Optim
import OrdinaryDiffEqLowOrderRK
using OrdinaryDiffEqLowOrderRK: ODEProblem, solve, RK4
using OrdinaryDiffEqTsit5: Tsit5

include("models/lorenz63.jl")
include("models/tangent.jl")
include("twin.jl")
include("metrics.jl")
include("methods/common.jl")
include("methods/var3d.jl")
include("methods/var4d.jl")
include("methods/ekf.jl")
include("methods/enkf.jl")
include("methods/pf.jl")

# モデル
export Lorenz63, state_dim, tendency, jacobian, forecast, trajectory, step_rk4, RK4, Tsit5
# 接線形・随伴・自動微分
export tl_step, adj_step, tl_forecast, adj_forecast, tl_matrix, autodiff_matrix
# 双子実験
export LinearObs, observe, obs_dim, TwinExperiment, make_twin
export DAMethod, DAResult, FreeRun, assimilate
# 評価
export rmse, mean_rmse, ensemble_spread
# 同化手法
export climatology_cov, ThreeDVar, FourDVar, EKF, EnKF_PO, ETKF, LETKF, ParticleFilter
export var4d_cost, var4d_gradient, Var4DWindow, gaspari_cohn

end
