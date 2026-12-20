# Lorenz (1963) モデル
#
#   dx/dt = σ (y - x)
#   dy/dt = x (ρ - z) - y
#   dz/dt = x y - β z
#
# 時間積分は OrdinaryDiffEq.jl で行う。既定は固定ステップ RK4 で、
# 手書きの接線形・随伴モデル（tangent.jl）と離散的に一致するようにしてある。

"""
    Lorenz63(; σ=10.0, ρ=28.0, β=8/3, dt=0.01)

Lorenz-63 モデルのパラメータと時間刻み `dt`。
"""
Base.@kwdef struct Lorenz63{T<:Real} <: AbstractModel
    σ::T = 10.0
    ρ::T = 28.0
    β::T = 8 / 3
    dt::T = 0.01
end

"""モデルの状態次元（Lorenz-63 では 3）。"""
state_dim(::Lorenz63) = 3

params(m::Lorenz63) = (m.σ, m.ρ, m.β)

"""
    tendency(x, p, t)

Lorenz-63 の右辺 f(x)。OrdinaryDiffEq の out-of-place 形式 `f(u, p, t)`。
要素型はジェネリックなので ForwardDiff の Dual 数もそのまま通る。
"""
@inline function tendency(x, p, t=nothing)
    σ, ρ, β = p
    return SVector(σ * (x[2] - x[1]),
                   x[1] * (ρ - x[3]) - x[2],
                   x[1] * x[2] - β * x[3])
end

"""
    jacobian(m, x)

右辺のヤコビアン ∂f/∂x（解析的に書いたもの）。
"""
function jacobian(m::Lorenz63, x)
    σ, ρ, β = params(m)
    return SMatrix{3,3}(-σ, ρ - x[3], x[2],       # 1 列目
                        σ, -1.0, x[1],             # 2 列目
                        0.0, -x[1], -β)            # 3 列目
end

rhs(::Lorenz63) = tendency
to_state(::Lorenz63, x) = SVector{3}(x)
default_x0(::Lorenz63) = [1.0, 3.0, 5.0]
var_names(::Lorenz63) = ["x", "y", "z"]
model_name(::Lorenz63) = "Lorenz-63"
model_params(m::Lorenz63) = (σ=m.σ, ρ=m.ρ, β=m.β, dt=m.dt)
