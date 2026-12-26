# 時系列解析の予測手法：自己回帰（AR, VAR）、非線形ベクトル自己回帰（NVAR）、アナログ法

"""
    VAR(; p=2, ridge=1e-10)

ベクトル自己回帰モデル。現在と過去 p−1 ステップの全変数の線形結合で次の変化量を予測する。
"""
Base.@kwdef struct VAR <: ForecastMethod
    p::Int = 2
    ridge::Float64 = 1e-10
end

"""
    AR(; p=10, ridge=1e-10)

（1 変数の）自己回帰モデル。変数ごとに、その変数自身の現在と過去 p−1 ステップの値だけから予測する。
"""
Base.@kwdef struct AR <: ForecastMethod
    p::Int = 10
    ridge::Float64 = 1e-10
end

"""
    NVAR(; p=2, degree=2, ridge=1e-10)

非線形ベクトル自己回帰（Gauthier et al. 2021 の「次世代リザバーコンピューティング」）。
現在と過去 p−1 ステップの値、およびそれらの `degree` 次までの積を説明変数とする線形回帰。
"""
Base.@kwdef struct NVAR <: ForecastMethod
    p::Int = 2
    degree::Int = 2
    ridge::Float64 = 1e-10
end

method_label(::VAR) = "VAR"
method_label(::AR) = "AR"
method_label(::NVAR) = "NVAR"

# 回帰の中身：変化量 D = C · φ([u(t); u(t−1); …; u(t−p+1)])
struct RegressionCore
    C::Matrix{Float64}
    p::Int
    degree::Int
    nin::Int
end

memory_dim(c::RegressionCore) = c.nin * (c.p - 1)
warmup_steps(c::RegressionCore) = c.p - 1

"""定数項と `degree` 次までの単項式（重複なし）を並べた説明変数。`V` の各列が 1 サンプル。"""
function polynomial_features(V::AbstractMatrix, degree::Integer)
    n, m = size(V)
    blocks = Matrix{Float64}[ones(1, m), V]
    last_idx = [[i] for i in 1:n]
    prev = V
    for _ in 2:degree
        idx = [vcat(c, j) for c in last_idx for j in c[end]:n]
        lookup = Dict(c => k for (k, c) in enumerate(last_idx))
        B = Matrix{Float64}(undef, length(idx), m)
        for (k, c) in enumerate(idx)
            B[k, :] .= view(prev, lookup[c[1:end-1]], :) .* view(V, c[end], :)
        end
        push!(blocks, B)
        last_idx, prev = idx, B
    end
    return reduce(vcat, blocks)
end

function core_step(c::RegressionCore, U::AbstractMatrix, M::AbstractMatrix)
    V = vcat(U, M)
    return c.C * polynomial_features(V, c.degree), V[1:memory_dim(c), :]
end

"""過去の値を並べた説明変数の行列 V（nin·p × サンプル）と、対応する変化量。"""
function lagged_samples(Us, Ds, p; max_samples=100_000, rng)
    nin, nseq, T = size(Us)
    pairs = [(s, t) for t in p:T for s in 1:nseq]
    length(pairs) > max_samples && (pairs = pairs[randperm(rng, length(pairs))[1:max_samples]])
    V = Matrix{Float64}(undef, nin * p, length(pairs))
    D = Matrix{Float64}(undef, size(Ds, 1), length(pairs))
    for (k, (s, t)) in enumerate(pairs)
        for l in 0:p-1
            V[l*nin+1:(l+1)*nin, k] = view(Us, :, s, t - l)
        end
        D[:, k] = view(Ds, :, s, t)
    end
    return V, D
end

"""リッジ回帰 min ‖D − CΦ‖² + λK‖C‖²。遅れの値どうしは相関が強いので、正規方程式でなく QR 分解で解く。"""
function ridge_regression(Φ, D, λ)
    n, K = size(Φ)
    A = vcat(Φ', sqrt(λ * K) * Matrix(I, n, n))
    return Matrix((qr!(A) \ vcat(D', zeros(n, size(D, 1))))')
end

function fit_core(m::VAR, Us, Ds, rng)
    V, D = lagged_samples(Us, Ds, m.p; rng)
    return RegressionCore(ridge_regression(polynomial_features(V, 1), D, m.ridge), m.p, 1, size(Us, 1))
end

function fit_core(m::NVAR, Us, Ds, rng)
    V, D = lagged_samples(Us, Ds, m.p; rng)
    return RegressionCore(ridge_regression(polynomial_features(V, m.degree), D, m.ridge), m.p, m.degree, size(Us, 1))
end

function fit_core(m::AR, Us, Ds, rng)
    nin, nout = size(Us, 1), size(Ds, 1)
    V, D = lagged_samples(Us, Ds, m.p; rng)
    C = zeros(nout, nin * m.p + 1)
    for i in 1:nout
        own = nout == nin ? i : (nin + 1) ÷ 2          # 自分自身の成分（近傍を使うときは中央）
        cols = [own + l * nin for l in 0:m.p-1]
        C[i, vcat(1, cols .+ 1)] = ridge_regression(vcat(ones(1, size(V, 2)), V[cols, :]), D[i:i, :], m.ridge)
    end
    return RegressionCore(C, m.p, 1, nin)
end

"""
    Analog(; k=20, local_linear=true, max_library=10000)

アナログ法（Lorenz 1969）。過去のデータから現在の状態に似た `k` 個の状態を探し、それらがその後
どう変化したかから予測する。`local_linear=false` なら変化量の重み付き平均、`true` なら
近傍での重み付き線形回帰（局所線形アナログ）。重みは距離のガウス関数。
"""
Base.@kwdef struct Analog <: ForecastMethod
    k::Int = 20
    local_linear::Bool = true
    max_library::Int = 10000
end
method_label(::Analog) = "Analog"

struct AnalogCore{T}
    tree::T                 # 過去の状態の k-d 木（近傍探索用, NearestNeighbors.jl）
    U::Matrix{Float64}      # 過去の状態（入力の成分 × 事例）
    D::Matrix{Float64}      # その後の変化量
    k::Int
    local_linear::Bool
end

function fit_core(m::Analog, Us, Ds, rng)
    U, D = lagged_samples(Us, Ds, 1; max_samples=m.max_library, rng)
    return AnalogCore(KDTree(U), U, D, m.k, m.local_linear)
end

function core_step(c::AnalogCore, U::AbstractMatrix, M::AbstractMatrix)
    D = Matrix{Float64}(undef, size(c.D, 1), size(U, 2))
    for j in axes(U, 2)
        u = view(U, :, j)
        if !all(isfinite, u)
            D[:, j] .= NaN
            continue
        end
        idx, dist = knn(c.tree, u, c.k)
        d = dist .^ 2
        w = exp.(-d ./ (2 * max(median(d), eps())))
        w ./= sum(w)
        Dk = c.D[:, idx]
        if c.local_linear
            # 重み付き最小二乗：D ≈ a + B (u_lib − u)、予測は a
            A = vcat(ones(1, c.k), c.U[:, idx] .- u)
            AW = A .* w'
            Q = Symmetric(AW * A' + 1e-10 * Diagonal(vcat(0.0, ones(length(u)))))
            D[:, j] = (Dk * AW') * (Q \ vcat(1.0, zeros(length(u))))
        else
            D[:, j] = Dk * w
        end
    end
    return D, M
end
