# Lorenz (1963) モデル
#
#   dx/dt = σ (y - x)
#   dy/dt = x (ρ - z) - y
#   dz/dt = x y - β z
#
# 時間積分は OrdinaryDiffEq.jl で行う。既定は固定ステップ RK4 で、
# 手書きの接線形・随伴モデル（tangent.jl）と離散的に一致するようにしてある。

# 発散したときに OrdinaryDiffEq が出す警告を抑える設定（バージョンにより無い場合は何もしない）
const QUIET_SOLVE = try
    C = OrdinaryDiffEqLowOrderRK.OrdinaryDiffEqCore
    (; verbose=C.DEVerbosity(C.SciMLLogging.None()))
catch
    NamedTuple()
end

"""
    Lorenz63(; σ=10.0, ρ=28.0, β=8/3, dt=0.01)

Lorenz-63 モデルのパラメータと時間刻み `dt`。
"""
Base.@kwdef struct Lorenz63{T<:Real}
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

"""
    forecast(m, x0, nsteps; alg=RK4(), kwargs...)

`x0` から `nsteps * m.dt` だけ時間積分した状態を返す。
`alg` が `RK4()` のときは刻み `m.dt` の固定ステップ、それ以外（例 `Tsit5()`）は
適応ステップで積分する（`kwargs` は `solve` に渡される。例 `abstol`, `reltol`）。
"""
function forecast(m::Lorenz63, x0::AbstractVector, nsteps::Integer; alg=RK4(), kwargs...)
    nsteps == 0 && return collect(x0)
    u0 = SVector{3}(x0)
    kwargs = (; QUIET_SOLVE..., kwargs...)   # 発散時の警告を抑える
    tspan = (zero(m.dt), nsteps * m.dt)
    prob = ODEProblem{false}(tendency, u0, tspan, params(m))
    sol = if alg isa RK4
        solve(prob, alg; dt=m.dt, adaptive=false, save_everystep=false, save_start=false, kwargs...)
    else
        solve(prob, alg; save_everystep=false, save_start=false, kwargs...)
    end
    # 発散して積分が途中で打ち切られた場合は NaN を返す
    sol.t[end] < tspan[2] - m.dt / 2 && return fill(convert(eltype(u0), NaN), 3)
    return Vector(sol.u[end])
end

"""
    trajectory(m, x0, nsteps; alg=RK4(), kwargs...)

`x0` を初期値として `nsteps` ステップ分の軌道を 3×(nsteps+1) 行列で返す
（1 列目が初期値）。
"""
function trajectory(m::Lorenz63, x0::AbstractVector, nsteps::Integer; alg=RK4(), kwargs...)
    u0 = SVector{3}(x0)
    kwargs = (; QUIET_SOLVE..., kwargs...)   # 発散時の警告を抑える
    tspan = (zero(m.dt), nsteps * m.dt)
    prob = ODEProblem{false}(tendency, u0, tspan, params(m))
    ts = range(tspan...; length=nsteps + 1)
    sol = if alg isa RK4
        solve(prob, alg; dt=m.dt, adaptive=false, saveat=ts, kwargs...)
    else
        solve(prob, alg; saveat=ts, kwargs...)
    end
    X = reduce(hcat, Vector.(sol.u))
    # 発散して積分が途中で打ち切られた場合は、残りの時刻を NaN で埋める
    if size(X, 2) < nsteps + 1
        X = hcat(X, fill(convert(eltype(X), NaN), 3, nsteps + 1 - size(X, 2)))
    end
    return X
end

"""
    step_rk4(m, x)

手書きの RK4 1 ステップ。接線形・随伴モデルの基準となる離散化で、
`forecast(m, x, 1)` と丸め誤差の範囲で一致する。
"""
function step_rk4(m::Lorenz63, x)
    p, dt = params(m), m.dt
    k1 = tendency(x, p)
    k2 = tendency(x + dt / 2 * k1, p)
    k3 = tendency(x + dt / 2 * k2, p)
    k4 = tendency(x + dt * k3, p)
    return x + dt / 6 * (k1 + 2k2 + 2k3 + k4)
end
