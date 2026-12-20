# 2 スケール Lorenz-96 モデル（Lorenz 1996）
#
#   dX_k/dt = (X_{k+1} − X_{k−2}) X_{k−1} − X_k + F − (h c / b) Σ_j Y_{j,k}
#   dY_{j,k}/dt = −c b Y_{j+1,k} (Y_{j+2,k} − Y_{j−1,k}) − c Y_{j,k} + (h c / b) X_k
#
# 遅い変数 X（K 個）と、各 X_k に結合した速い変数 Y_{1..J,k}（K·J 個）からなる。
# Y は全体で 1 本の周期列 Y_1, …, Y_{KJ} として並べる（Y_{j,k} = Y_{(k-1)J + j}）。
# 状態ベクトルは [X; Y]（長さ K + K·J）。
#
# 主な使い方：
#   - 真値を 2 スケールモデルで作り、遅い変数 X だけを観測し、
#     1 スケールの Lorenz96(n=K) で予報する「モデル誤差あり」の双子実験
#     （`make_twin(Lorenz96(n=K); truth_model=Lorenz96TwoScale(K=K))`）
#   - 2 スケールモデルそのものを予報モデルとする（完全モデル）実験

"""
    Lorenz96TwoScale(; K=8, J=32, F=20.0, h=1.0, c=10.0, b=10.0, dt=0.005)

2 スケール Lorenz-96 モデル。`K` は遅い変数の数、`J` は各遅い変数あたりの速い変数の数、
`h` は結合の強さ、`c` は時間スケール比、`b` は振幅比。
既定値は Arnold et al. (2013) などで使われる設定（K=8, J=32, F=20, h=1, c=b=10）。
"""
Base.@kwdef struct Lorenz96TwoScale{T<:Real} <: AbstractModel
    K::Int = 8
    J::Int = 32
    F::T = 20.0
    h::T = 1.0
    c::T = 10.0
    b::T = 10.0
    dt::T = 0.005
end

state_dim(m::Lorenz96TwoScale) = m.K + m.K * m.J
params(m::Lorenz96TwoScale) = (m.K, m.J, m.F, m.h, m.c, m.b)

"""
    l96_2scale_tendency(u, p, t)

2 スケール Lorenz-96 の右辺。`u = [X; Y]`。
"""
function l96_2scale_tendency(u, p, t=nothing)
    K, J, F, h, c, b = p
    KJ = K * J
    X = @view u[1:K]
    Y = @view u[K+1:end]
    hcb = h * c / b
    dX = [(X[mod1(k + 1, K)] - X[mod1(k - 2, K)]) * X[mod1(k - 1, K)] - X[k] + F -
          hcb * sum(Y[(k-1)*J+1:k*J]) for k in 1:K]
    dY = [-c * b * Y[mod1(i + 1, KJ)] * (Y[mod1(i + 2, KJ)] - Y[mod1(i - 1, KJ)]) - c * Y[i] +
          hcb * X[(i - 1) ÷ J + 1] for i in 1:KJ]
    return vcat(dX, dY)
end

function jacobian(m::Lorenz96TwoScale, u)
    K, J, KJ = m.K, m.J, m.K * m.J
    hcb, cb, c = m.h * m.c / m.b, m.c * m.b, m.c
    n = K + KJ
    A = zeros(eltype(u), n, n)
    X = @view u[1:K]
    Y = @view u[K+1:end]
    for k in 1:K
        kp1, km1, km2 = mod1(k + 1, K), mod1(k - 1, K), mod1(k - 2, K)
        A[k, kp1] += X[km1]
        A[k, km2] -= X[km1]
        A[k, km1] += X[kp1] - X[km2]
        A[k, k] -= 1
        for j in (k-1)*J+1:k*J
            A[k, K + j] -= hcb
        end
    end
    for i in 1:KJ
        r = K + i
        ip1, ip2, im1 = mod1(i + 1, KJ), mod1(i + 2, KJ), mod1(i - 1, KJ)
        A[r, K + ip1] += -cb * (Y[ip2] - Y[im1])
        A[r, K + ip2] += -cb * Y[ip1]
        A[r, K + im1] += cb * Y[ip1]
        A[r, r] -= c
        A[r, (i - 1) ÷ J + 1] += hcb
    end
    return A
end

rhs(::Lorenz96TwoScale) = l96_2scale_tendency
to_state(::Lorenz96TwoScale, x) = collect(float.(x))
function default_x0(m::Lorenz96TwoScale)
    X = fill(Float64(m.F) / 2, m.K)
    X[1] += 0.1
    Y = [0.01 * sin(2π * i / (m.K * m.J)) for i in 1:m.K*m.J]
    return vcat(X, Y)
end
function var_names(m::Lorenz96TwoScale)
    vcat(["X$k" for k in 1:m.K], ["Y$(j),$(k)" for k in 1:m.K for j in 1:m.J])
end
model_name(::Lorenz96TwoScale) = "Lorenz-96 (2 スケール)"
model_params(m::Lorenz96TwoScale) = (K=m.K, J=m.J, F=m.F, h=m.h, c=m.c, b=m.b, dt=m.dt)

"""
    slow_vars(m::Lorenz96TwoScale, u)

状態 `u`（ベクトルまたは各列が状態の行列）から遅い変数 X だけを取り出す。
"""
slow_vars(m::Lorenz96TwoScale, u::AbstractVector) = u[1:m.K]
slow_vars(m::Lorenz96TwoScale, U::AbstractMatrix) = U[1:m.K, :]

"""
    project_state(truth_model, model, x)

真値モデルの状態を予報モデルの状態空間へ写す（モデル誤差実験用）。
同じ型どうしなら恒等写像、2 スケール L96 → L96 なら遅い変数を取り出す。
"""
project_state(::M, ::M, x) where {M<:AbstractModel} = x
project_state(tm::Lorenz96TwoScale, m::Lorenz96, x) =
    (m.n == tm.K || throw(DimensionMismatch("Lorenz96 の n=$(m.n) と 2 スケールの K=$(tm.K) が一致しません"));
     slow_vars(tm, x))
function project_state(tm::AbstractModel, m::AbstractModel, x)
    size(x, 1) == state_dim(m) && return x
    throw(ArgumentError("$(model_name(tm)) の状態を $(model_name(m)) へ写す方法が定義されていません（project_state を定義してください）"))
end
