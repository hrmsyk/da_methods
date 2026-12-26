# 弱拘束 4D-Var
#
# 強拘束 4D-Var は「予報モデルは正しい」とみなし、窓の初期値だけを直す。弱拘束 4D-Var（Trémolet 2006）は、
# 観測間隔ごとにモデル誤差 η_k が加わると考え、初期値と一緒に推定する：
#   x_k = M(x_{k−1}) + η_k          （k = 1, …, K は窓内の観測間隔の番号）
#   J(x0, η) = ½ (x0 − xb)ᵀ B⁻¹ (x0 − xb) + ½ Σ_k η_kᵀ Q⁻¹ η_k + ½ Σ_k (y_k − H x_k)ᵀ R⁻¹ (y_k − H x_k)
# Q はモデル誤差の共分散で、Q → 0 で強拘束 4D-Var に一致する。
# x0 = xb + L_B v_0, η_k = L_Q v_k（B = L_B L_Bᵀ, Q = L_Q L_Qᵀ）と変数変換し、v について L-BFGS で最小化する。

"""
    WeakFourDVar(B, Q; window=4, maxiter=50, g_tol=1e-6)

弱拘束 4D-Var。
- `B` : 背景誤差共分散（窓ごとに一定）
- `Q` : 観測間隔 1 回分のモデル誤差の共分散
- `window`, `maxiter`, `g_tol` : `FourDVar` と同じ
"""
struct WeakFourDVar{TB<:AbstractMatrix,TQ<:AbstractMatrix} <: DAMethod
    B::TB
    Q::TQ
    window::Int
    maxiter::Int
    g_tol::Float64
end
WeakFourDVar(B::AbstractMatrix, Q::AbstractMatrix; window::Integer=4, maxiter::Integer=50, g_tol::Real=1e-6) =
    WeakFourDVar(B, Q, Int(window), Int(maxiter), Float64(g_tol))

"""
    weak4d_trajectory(w::Var4DWindow, LB, LQ, V)

制御変数 `V`（nx×(K+1)、1 列目が初期値、残りがモデル誤差）に対応する窓内の軌道（nx×(nsteps+1)）。
モデル誤差は観測時刻に、観測と比べる前に加える。
"""
function weak4d_trajectory(w::Var4DWindow, LB, LQ, V)
    x = w.xb + LB * V[:, 1]
    X = Matrix{eltype(x)}(undef, length(x), w.nsteps + 1)
    X[:, 1] = x
    k = 1
    for s in 1:w.nsteps
        x = Vector(step_rk4(w.model, x))
        if k <= length(w.obs_steps) && w.obs_steps[k] == s
            x += LQ * V[:, k+1]
            k += 1
        end
        X[:, s+1] = x
    end
    return X
end

"""弱拘束 4D-Var のコスト関数 J(V)。"""
function weak4d_cost(w::Var4DWindow, LB, LQ, V)
    X = weak4d_trajectory(w, LB, LQ, V)
    J = sum(abs2, V) / 2
    for (j, s) in enumerate(w.obs_steps)
        d = w.yo[:, j] - observe(w.obs, X[:, s+1])
        J += dot(d, w.Rinv * d) / 2
    end
    return isfinite(J) ? J : oftype(J, Inf)
end

"""手書きの随伴モデルで計算した弱拘束 4D-Var の勾配 ∂J/∂V。"""
function weak4d_gradient(w::Var4DWindow, LB, LQ, V)
    m = w.model
    X = weak4d_trajectory(w, LB, LQ, V)
    G = copy(V)
    λ = to_state(m, zeros(state_dim(m)))
    k = length(w.obs_steps)
    for s in w.nsteps:-1:1
        if k >= 1 && w.obs_steps[k] == s
            x = X[:, s+1]
            λ -= to_state(m, obs_jacobian(w.obs, x)' * (w.Rinv * (w.yo[:, k] - observe(w.obs, x))))
            G[:, k+1] += LQ' * Vector(λ)           # η_k は x_k にそのまま足されるので、感度は λ
            k -= 1
        end
        λ = adj_step(m, X[:, s], λ)
    end
    G[:, 1] += LB' * Vector(λ)
    return G
end

function assimilate(method::WeakFourDVar, exp::TwinExperiment; rng::AbstractRNG=Xoshiro(1))
    model, nx, ns = exp.model, state_dim(exp.model), exp.nsteps
    W = method.window * exp.obs_interval
    LB = Matrix(cholesky(Symmetric(method.B)).L)
    LQ = Matrix(cholesky(Symmetric(method.Q)).L)
    Binv, Rinv = inv(method.B), inv(exp.obs.R)
    xa = zeros(nx, ns + 1)
    iters = Int[]
    t = @elapsed begin
        xb = copy(exp.xb0)
        t0 = 0
        while t0 < ns
            n = min(W, ns - t0)
            jobs = findall(s -> t0 < s <= t0 + n, exp.obs_steps)
            win = Var4DWindow(model, exp.obs, n, exp.obs_steps[jobs] .- t0, exp.yo[:, jobs], xb, Binv, Rinv)
            V = zeros(nx, length(jobs) + 1)
            if !isempty(jobs)
                f(V) = weak4d_cost(win, LB, LQ, V)
                g!(G, V) = (G .= weak4d_gradient(win, LB, LQ, V))
                res = Optim.optimize(f, g!, V, Optim.LBFGS(),
                                     Optim.Options(g_abstol=method.g_tol, iterations=method.maxiter))
                Vopt = Optim.minimizer(res)
                all(isfinite, Vopt) && f(Vopt) <= f(V) && (V = Vopt)
                push!(iters, Optim.iterations(res))
            end
            X = weak4d_trajectory(win, LB, LQ, V)
            xa[:, t0+1:t0+n+1] = X
            xb = X[:, end]
            t0 += n
        end
    end
    return DAResult("Weak 4D-Var", xa; elapsed=t, info=Dict{Symbol,Any}(:iterations => iters))
end
