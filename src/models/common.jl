# モデルの共通インターフェース
#
# 各モデル（`AbstractModel` の部分型）は次を定義する：
#   state_dim(m)        状態次元
#   params(m)           右辺に渡すパラメータ（タプル）
#   rhs(m)              右辺 f(u, p, t)（out-of-place、要素型はジェネリック）
#   jacobian(m, x)      右辺のヤコビアン ∂f/∂x（解析的に書いたもの）
#   to_state(m, x)      状態ベクトルの内部表現（L63 は SVector{3}、L96 は Vector）
#   default_x0(m)       スピンアップの出発点
#   var_names(m)        変数名（作図用）
#   model_name(m)       モデル名（作図用）
#   model_params(m)     作図・表示用のパラメータ（NamedTuple）
#
# 時間積分（OrdinaryDiffEq.jl）、手書き RK4、接線形・随伴モデルはここで共通に定義する。

"""
    AbstractModel

力学モデルの抽象型。`Lorenz63`, `Lorenz96` など。
"""
abstract type AbstractModel end

# 発散したときに OrdinaryDiffEq が出す大量の警告を抑える設定
# （OrdinaryDiffEq v7 では verbose=false は使えないので、verbosity オブジェクトを渡す。無い版では何もしない）
const QUIET_SOLVE = try
    C = OrdinaryDiffEqLowOrderRK.OrdinaryDiffEqCore
    (; verbose=C.DEVerbosity(C.SciMLLogging.None()))
catch
    NamedTuple()
end

"""変数名（既定は x1, x2, …）。"""
var_names(m::AbstractModel) = ["x$i" for i in 1:state_dim(m)]

"""
    forecast(m, x0, nsteps; alg=RK4(), kwargs...)

`x0` から `nsteps * m.dt` だけ時間積分した状態を返す。
`alg` が `RK4()` のときは刻み `m.dt` の固定ステップ、それ以外（例 `Tsit5()`）は
適応ステップで積分する（`kwargs` は `solve` に渡される。例 `abstol`, `reltol`）。
"""
function forecast(m::AbstractModel, x0::AbstractVector, nsteps::Integer; alg=RK4(), kwargs...)
    nsteps == 0 && return collect(x0)
    u0 = to_state(m, x0)
    kwargs = (; QUIET_SOLVE..., kwargs...)   # 発散時の警告を抑える（明示した kwargs が優先）
    tspan = (zero(m.dt), nsteps * m.dt)
    prob = ODEProblem{false}(rhs(m), u0, tspan, params(m))
    sol = if alg isa RK4
        solve(prob, alg; dt=m.dt, adaptive=false, save_everystep=false, save_start=false, kwargs...)
    else
        solve(prob, alg; save_everystep=false, save_start=false, kwargs...)
    end
    # 発散して積分が途中で打ち切られたときは NaN を返す
    if isempty(sol.t) || sol.t[end] < tspan[2] - m.dt / 2
        return fill(NaN, state_dim(m))
    end
    return Vector(sol.u[end])
end

"""
    trajectory(m, x0, nsteps; alg=RK4(), kwargs...)

`x0` を初期値として `nsteps` ステップ分の軌道を nx×(nsteps+1) 行列で返す
（1 列目が初期値）。
"""
function trajectory(m::AbstractModel, x0::AbstractVector, nsteps::Integer; alg=RK4(), kwargs...)
    u0 = to_state(m, x0)
    kwargs = (; QUIET_SOLVE..., kwargs...)   # 発散時の警告を抑える（明示した kwargs が優先）
    tspan = (zero(m.dt), nsteps * m.dt)
    prob = ODEProblem{false}(rhs(m), u0, tspan, params(m))
    ts = range(tspan...; length=nsteps + 1)
    sol = if alg isa RK4
        solve(prob, alg; dt=m.dt, adaptive=false, saveat=ts, kwargs...)
    else
        solve(prob, alg; saveat=ts, kwargs...)
    end
    X = reduce(hcat, Vector.(sol.u))
    # 発散して積分が途中で打ち切られたときは、残りの列を NaN で埋めて大きさをそろえる
    size(X, 2) < nsteps + 1 && (X = hcat(X, fill(NaN, size(X, 1), nsteps + 1 - size(X, 2))))
    return X
end

"""
    step_rk4(m, x)

手書きの RK4 1 ステップ。接線形・随伴モデルの基準となる離散化で、
`forecast(m, x, 1)` と丸め誤差の範囲で一致する。
"""
function step_rk4(m::AbstractModel, x)
    f, p, dt = rhs(m), params(m), m.dt
    x = to_state(m, x)
    k1 = f(x, p, nothing)
    k2 = f(x + dt / 2 * k1, p, nothing)
    k3 = f(x + dt / 2 * k2, p, nothing)
    k4 = f(x + dt * k3, p, nothing)
    return x + dt / 6 * (k1 + 2k2 + 2k3 + k4)
end

"""
    spinup_state(m; spinup=1000, x_init=default_x0(m))

`x_init` から `spinup` ステップ積分してアトラクタ上に乗せた点。
"""
spinup_state(m::AbstractModel; spinup::Integer=1000, x_init=default_x0(m)) =
    forecast(m, x_init, spinup)
