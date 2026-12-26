# 4次元変分法（強拘束 4D-Var）
#
# 同化窓 [t0, t0 + W] の初期値 x0 について
#   J(x0) = ½ (x0 − xb)ᵀ B⁻¹ (x0 − xb) + ½ Σ_j (y_j − H M_{0→j}(x0))ᵀ R⁻¹ (y_j − H M_{0→j}(x0))
# を L-BFGS で最小化する。勾配 ∇J の計算方法は次から選べる：
#   :adjoint     手書きの随伴モデル（tangent.jl）を逆向きに積分
#   :forwarddiff OrdinaryDiffEq の積分を ForwardDiff で微分（前進モード自動微分）
#   :zygote      SciMLSensitivity.jl + Zygote.jl による逆モード自動微分
#                （`using SciMLSensitivity, Zygote` したときだけ使える。拡張モジュールで実装）
# 窓の終わりの解析軌道の値を、次の窓の第一推定値とする。

"""
    FourDVar(B; window=4, gradient=:adjoint, maxiter=50, g_tol=1e-6)

強拘束 4D-Var。
- `B`        : 背景誤差共分散（窓ごとに一定）
- `window`   : 同化窓の長さ（観測間隔の何倍か）
- `gradient` : `:adjoint`, `:forwarddiff`, `:zygote`
- `maxiter`  : L-BFGS の最大反復回数
- `g_tol`    : 収束判定に用いる勾配ノルムの閾値
"""
struct FourDVar{TB<:AbstractMatrix} <: DAMethod
    B::TB
    window::Int
    gradient::Symbol
    maxiter::Int
    g_tol::Float64
end
FourDVar(B::AbstractMatrix; window::Integer=4, gradient::Symbol=:adjoint,
         maxiter::Integer=50, g_tol::Real=1e-6) =
    FourDVar(B, Int(window), gradient, Int(maxiter), Float64(g_tol))

"""
    Var4DWindow

1 つの同化窓の問題設定。`obs_steps` は窓の初期時刻から数えたステップ番号（1 以上）。
"""
struct Var4DWindow{M,O}
    model::M
    obs::O
    nsteps::Int
    obs_steps::Vector{Int}
    yo::Matrix{Float64}
    xb::Vector{Float64}
    Binv::Matrix{Float64}
    Rinv::Matrix{Float64}
end

"""
    var4d_cost(w::Var4DWindow, x0)

4D-Var のコスト関数。状態の時間発展は OrdinaryDiffEq（`trajectory`）で計算するので、
ForwardDiff の Dual 数もそのまま通る。
"""
function var4d_cost(w::Var4DWindow, x0)
    X = trajectory(w.model, x0, w.nsteps)
    # 直線探索の試行点で解が発散した（ソルバーが途中で止まった）ときは J = ∞ として退ける
    if size(X, 2) < w.nsteps + 1 || !all(isfinite, X)
        return zero(eltype(X)) + Inf
    end
    db = x0 - w.xb
    J = dot(db, w.Binv * db) / 2
    for (j, s) in enumerate(w.obs_steps)
        d = w.yo[:, j] - observe(w.obs, X[:, s + 1])
        J += dot(d, w.Rinv * d) / 2
    end
    return isfinite(J) ? J : oftype(J, Inf)   # 発散した軌道は J = ∞ とする
end

"""
    var4d_gradient_adjoint(w::Var4DWindow, x0)

手書きの随伴モデルで計算した ∇J(x0)。
"""
function var4d_gradient_adjoint(w::Var4DWindow, x0)
    m = w.model
    xs = basic_states(m, x0, w.nsteps)            # x_0 … x_{n-1}
    xend = step_rk4(m, xs[end])
    state(s) = s == w.nsteps ? xend : xs[s + 1]   # x_s
    # 観測ステップ → 観測番号
    objs = Dict(s => j for (j, s) in enumerate(w.obs_steps))
    λ = to_state(m, zeros(state_dim(m)))
    for s in w.nsteps:-1:1
        if haskey(objs, s)
            j = objs[s]
            d = w.yo[:, j] - observe(w.obs, state(s))
            λ -= to_state(m, obs_jacobian(w.obs, state(s))' * (w.Rinv * d))
        end
        λ = adj_step(m, xs[s], λ)                 # x_{s-1} まわりの随伴
    end
    return w.Binv * (x0 - w.xb) + Vector(λ)
end

var4d_gradient_forwarddiff(w::Var4DWindow, x0) = ForwardDiff.gradient(x -> var4d_cost(w, x), x0)

"""
    var4d_gradient(w, x0, method::Symbol)

`method` に応じた ∇J(x0)。`:zygote` は SciMLSensitivity 拡張で定義される。
"""
function var4d_gradient(w::Var4DWindow, x0, method::Symbol)
    method === :adjoint && return var4d_gradient_adjoint(w, x0)
    method === :forwarddiff && return var4d_gradient_forwarddiff(w, x0)
    method === :zygote && return var4d_gradient_zygote(w, x0)
    throw(ArgumentError("unknown gradient method $method"))
end

"""
    var4d_gradient_zygote(w, x0)

SciMLSensitivity + Zygote による ∇J(x0)。`using SciMLSensitivity, Zygote` で有効になる。
"""
function var4d_gradient_zygote(w, x0)
    error("gradient=:zygote を使うには `using SciMLSensitivity, Zygote` を実行してください。")
end

"""
    minimize_4dvar(w::Var4DWindow, method::FourDVar)

1 つの窓で J を最小化し、(解析初期値, Optim の結果) を返す。
"""
function minimize_4dvar(w::Var4DWindow, method::FourDVar)
    f(x) = var4d_cost(w, x)
    g!(G, x) = (G .= var4d_gradient(w, x, method.gradient))
    res = Optim.optimize(f, g!, copy(w.xb), Optim.LBFGS(),
                         Optim.Options(g_abstol=method.g_tol, iterations=method.maxiter))
    xa = Optim.minimizer(res)
    # 最小化が破綻した（J が有限でない、または第一推定値より悪い）ときは第一推定値を使う
    if !all(isfinite, xa) || !(f(xa) <= f(w.xb))
        xa = copy(w.xb)
    end
    return xa, res
end

function assimilate(method::FourDVar, exp::TwinExperiment; rng::AbstractRNG=Xoshiro(1))
    model, nx, ns = exp.model, state_dim(exp.model), exp.nsteps
    W = method.window * exp.obs_interval
    Binv = inv(method.B)
    Rinv = inv(exp.obs.R)
    xa = zeros(nx, ns + 1)
    iters = Int[]
    t = @elapsed begin
        xb = copy(exp.xb0)
        t0 = 0
        while t0 < ns
            n = min(W, ns - t0)
            jobs = findall(s -> t0 < s <= t0 + n, exp.obs_steps)
            if isempty(jobs)
                X = trajectory(model, xb, n)
            else
                win = Var4DWindow(model, exp.obs, n, exp.obs_steps[jobs] .- t0,
                                  exp.yo[:, jobs], xb, Binv, Rinv)
                x0a, res = minimize_4dvar(win, method)
                push!(iters, Optim.iterations(res))
                X = trajectory(model, x0a, n)
            end
            xa[:, t0+1:t0+n+1] = X
            xb = X[:, end]
            t0 += n
        end
    end
    return DAResult("4D-Var", xa; elapsed=t, info=Dict{Symbol,Any}(:iterations => iters))
end
