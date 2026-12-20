# Lorenz (1996) モデル
#
#   dx_i/dt = (x_{i+1} − x_{i−2}) x_{i−1} − x_i + F,   i = 1, …, n（周期境界）
#
# 既定は n = 40, F = 8, dt = 0.05（≈ 6 時間相当）。F ≳ 8 でカオス的になる。
# 空間構造（隣接成分の相関）があるので、LETKF の局所化の効果が見える。

"""
    Lorenz96(; n=40, F=8.0, dt=0.05)

Lorenz-96 モデルの次元 `n`、外力 `F`、時間刻み `dt`。
"""
Base.@kwdef struct Lorenz96{T<:Real} <: AbstractModel
    n::Int = 40
    F::T = 8.0
    dt::T = 0.05
end

state_dim(m::Lorenz96) = m.n
params(m::Lorenz96) = (m.F,)

"""
    l96_tendency(x, p, t)

Lorenz-96 の右辺。要素型はジェネリックなので ForwardDiff の Dual 数もそのまま通る。
"""
function l96_tendency(x, p, t=nothing)
    F = p[1]
    n = length(x)
    return [(x[mod1(i + 1, n)] - x[mod1(i - 2, n)]) * x[mod1(i - 1, n)] - x[i] + F for i in 1:n]
end

function jacobian(m::Lorenz96, x)
    n = m.n
    J = zeros(eltype(x), n, n)
    for i in 1:n
        ip1, im1, im2 = mod1(i + 1, n), mod1(i - 1, n), mod1(i - 2, n)
        J[i, ip1] += x[im1]
        J[i, im2] -= x[im1]
        J[i, im1] += x[ip1] - x[im2]
        J[i, i] -= 1
    end
    return J
end

rhs(::Lorenz96) = l96_tendency
to_state(::Lorenz96, x) = collect(float.(x))
function default_x0(m::Lorenz96)
    x = fill(Float64(m.F), m.n)
    x[1] += 0.01
    return x
end
model_name(::Lorenz96) = "Lorenz-96"
model_params(m::Lorenz96) = (n=m.n, F=m.F, dt=m.dt)
