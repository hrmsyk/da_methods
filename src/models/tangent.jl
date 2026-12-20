# 接線形モデル（TL）と随伴モデル（ADJ）
#
# 離散化した RK4 1 ステップ M: x_k -> x_{k+1} を微分したもの（"discretize-then-differentiate"）。
# 自動微分（ForwardDiff）で得たヤコビアンとの一致はテストで確認する。

"""
    tl_step(m, x, dx)

基本場 `x` のまわりで RK4 1 ステップの接線形モデルを摂動 `dx` に作用させる。
"""
function tl_step(m::AbstractModel, x, dx)
    f, p, dt = rhs(m), params(m), m.dt
    x = to_state(m, x); dx = to_state(m, dx)
    k1 = f(x, p, nothing);              x2 = x + dt / 2 * k1
    k2 = f(x2, p, nothing);             x3 = x + dt / 2 * k2
    k3 = f(x3, p, nothing);             x4 = x + dt * k3
    dk1 = jacobian(m, x) * dx
    dk2 = jacobian(m, x2) * (dx + dt / 2 * dk1)
    dk3 = jacobian(m, x3) * (dx + dt / 2 * dk2)
    dk4 = jacobian(m, x4) * (dx + dt * dk3)
    return dx + dt / 6 * (dk1 + 2dk2 + 2dk3 + dk4)
end

"""
    adj_step(m, x, λ)

基本場 `x` のまわりで RK4 1 ステップの随伴モデル（接線形の転置）を `λ` に作用させる。
"""
function adj_step(m::AbstractModel, x, λ)
    f, p, dt = rhs(m), params(m), m.dt
    x = to_state(m, x); λ = to_state(m, λ)
    k1 = f(x, p, nothing);              x2 = x + dt / 2 * k1
    k2 = f(x2, p, nothing);             x3 = x + dt / 2 * k2
    k3 = f(x3, p, nothing);             x4 = x + dt * k3
    # 出力 dx_{k+1} = dx + dt/6 (dk1 + 2dk2 + 2dk3 + dk4) の随伴
    λx = λ
    λk1 = dt / 6 * λ; λk2 = dt / 3 * λ; λk3 = dt / 3 * λ; λk4 = dt / 6 * λ
    # dk4 = J4 (dx + dt dk3)
    a4 = jacobian(m, x4)' * λk4; λx += a4; λk3 += dt * a4
    # dk3 = J3 (dx + dt/2 dk2)
    a3 = jacobian(m, x3)' * λk3; λx += a3; λk2 += dt / 2 * a3
    # dk2 = J2 (dx + dt/2 dk1)
    a2 = jacobian(m, x2)' * λk2; λx += a2; λk1 += dt / 2 * a2
    # dk1 = J1 dx
    λx += jacobian(m, x)' * λk1
    return λx
end

"""
    basic_states(m, x0, nsteps)

手書き RK4 で積分した基本場 x_0, …, x_{nsteps-1}（TL/AD の線形化点）。
"""
function basic_states(m::AbstractModel, x0, nsteps::Integer)
    x = to_state(m, x0)
    xs = Vector{typeof(x)}(undef, nsteps)
    for k in 1:nsteps
        xs[k] = x
        x = step_rk4(m, x)
    end
    return xs
end

"""
    tl_forecast(m, x0, dx0, nsteps)

`nsteps` ステップの接線形モデル M = M_{n-1} ⋯ M_0 を `dx0` に作用させる。
"""
function tl_forecast(m::AbstractModel, x0, dx0, nsteps::Integer)
    dx = to_state(m, dx0)
    for x in basic_states(m, x0, nsteps)
        dx = tl_step(m, x, dx)
    end
    return Vector(dx)
end

"""
    adj_forecast(m, x0, λ, nsteps)

`nsteps` ステップの随伴モデル Mᵀ = M_0ᵀ ⋯ M_{n-1}ᵀ を `λ` に作用させる。
"""
function adj_forecast(m::AbstractModel, x0, λ, nsteps::Integer)
    λ = to_state(m, λ)
    for x in reverse(basic_states(m, x0, nsteps))
        λ = adj_step(m, x, λ)
    end
    return Vector(λ)
end

"""
    tl_matrix(m, x0, nsteps)

接線形モデルを単位ベクトルに作用させて組み立てた nx×nx の伝播行列 M。
"""
tl_matrix(m::AbstractModel, x0, nsteps::Integer) =
    reduce(hcat, (tl_forecast(m, x0, e, nsteps) for e in eachcol(Matrix{Float64}(I, state_dim(m), state_dim(m)))))

"""
    autodiff_matrix(m, x0, nsteps; alg=RK4())

OrdinaryDiffEq の積分 `forecast` を ForwardDiff で微分した伝播行列 M。
"""
autodiff_matrix(m::AbstractModel, x0, nsteps::Integer; alg=RK4(), kwargs...) =
    ForwardDiff.jacobian(x -> forecast(m, x, nsteps; alg, kwargs...), collect(float.(x0)))
