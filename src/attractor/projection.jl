# アトラクタへの射影
#
# 過去の軌道（ライブラリ）をアトラクタの標本とみなし、解析値や予測値 x をその近くへ引き戻す。
#   1. ライブラリから x に最も近い点 a を探し、a のまわりの k 点を集める
#   2. その k 点の重み付き平均 x̄ と、重み付き共分散の主成分 V（上位 d 本）で、局所的な接平面を作る（局所主成分分析）
#   3. x を接平面に射影する： p = x̄ + V Vᵀ (x − x̄)
#      （接平面に沿った移動 Vᵀ(x − x̄) の大きさは、近傍点の広がりを上限とする）
#   4. ずれ r = ‖x − p‖ が許容幅 tol を超えたときだけ引き戻す： x ← x + α (1 − tol/r) (p − x)
# カオス時系列の雑音除去で使われる局所射影法（Grassberger et al. 1993）と同じ考え方である。

"""
    AttractorLibrary(X; k=20, d=2, strength=1.0, tol=0.0)
    AttractorLibrary(model; nsamples=20000, interval=5, k=20, d=2, strength=1.0, tol=0.0, rng=Xoshiro(7))

アトラクタの標本 `X`（nx×点数）を使う射影。`model` を渡すと、長期積分から標本を作る。
- `k`        : 接平面を決める近傍点の数
- `d`        : 接平面の次元。`d = 0` なら近傍点の重み付き平均に置き換える
- `strength` : 引き戻す強さ α（0 で何もしない、1 で完全に射影）
- `tol`      : 許容幅。接平面からのずれがこれ以下なら何もしない（標本の間隔や曲率による射影自体の誤差を持ち込まないため）
"""
struct AttractorLibrary{T}
    X::Matrix{Float64}
    tree::T
    k::Int
    d::Int
    strength::Float64
    tol::Float64
end

function AttractorLibrary(X::AbstractMatrix; k::Integer=20, d::Integer=2, strength::Real=1.0, tol::Real=0.0)
    0 <= d <= size(X, 1) || throw(ArgumentError("d=$d は 0 以上、状態の次元 $(size(X, 1)) 以下にしてください"))
    d < k <= size(X, 2) || throw(ArgumentError("k=$k は d=$d より大きく、標本の数 $(size(X, 2)) 以下にしてください"))
    Xm = Matrix{Float64}(X)
    return AttractorLibrary(Xm, KDTree(Xm), Int(k), Int(d), Float64(strength), Float64(tol))
end

function AttractorLibrary(model::AbstractModel; nsamples::Integer=20000, interval::Integer=5,
                          rng::AbstractRNG=Xoshiro(7), kwargs...)
    x0 = forecast(model, default_x0(model) .+ randn(rng, state_dim(model)), 1000)
    return AttractorLibrary(trajectory(model, x0, (nsamples - 1) * interval)[:, 1:interval:end]; kwargs...)
end

"""x に近い局所的な接平面への射影 p。"""
function tangent_projection(lib::AttractorLibrary, x::AbstractVector)
    nearest = lib.X[:, knn(lib.tree, x, 1)[1][1]]
    idx, dist = knn(lib.tree, nearest, lib.k)
    w = exp.(-(dist ./ max(median(dist), eps())) .^ 2 ./ 2)
    w ./= sum(w)
    N = lib.X[:, idx]
    c = N * w
    lib.d == 0 && return c
    A = N .- c
    V = eigen(Symmetric(A * Diagonal(w) * A')).vectors[:, end-lib.d+1:end]
    t = V' * (x - c)
    rmax, r = maximum(norm, eachcol(A)), norm(t)
    return c + V * (r > rmax ? t .* (rmax / r) : t)
end

"""
    project(lib::AttractorLibrary, x)

状態 `x`（ベクトル、または各列が 1 つの状態の行列）をアトラクタの近くへ引き戻す。
"""
function project(lib::AttractorLibrary, x::AbstractVector)
    isfinite(sum(abs2, x)) || return collect(float.(x))
    p = tangent_projection(lib, x)
    r = norm(x - p)
    r <= lib.tol && return collect(float.(x))
    return x + lib.strength * (1 - lib.tol / r) * (p - x)
end
function project(lib::AttractorLibrary, X::AbstractMatrix)
    Y = Matrix{Float64}(undef, size(X))
    for j in axes(X, 2)
        Y[:, j] = project(lib, X[:, j])
    end
    return Y
end

"""
    attractor_distance(lib, x)

`x` から最も近いライブラリの点までの距離。アトラクタからどれだけ離れているかの目安（行列なら列ごと）。
"""
attractor_distance(lib::AttractorLibrary, x::AbstractVector) =
    all(isfinite, x) ? knn(lib.tree, x, 1)[2][1] : Inf
attractor_distance(lib::AttractorLibrary, X::AbstractMatrix) = [attractor_distance(lib, X[:, j]) for j in axes(X, 2)]

"""
    ProjectedDA(method, lib::AttractorLibrary)

逐次型の同化手法 `method` の解析の直後に、解析値（アンサンブル手法では各メンバー）を `lib` で射影する手法。
`ThreeDVar`, `EKF`, `EKF_AUS`, `EnKF_PO`, `ETKF`, `LETKF`, `EnKF_N`, `HybridEnVar`, `ForecasterETKF` と組み合わせられる。
"""
struct ProjectedDA{M<:DAMethod,L<:AttractorLibrary} <: DAMethod
    method::M
    lib::L
end

project_analysis!(st::Union{Var3DState,EKFState,AUSState}, lib) = (st.x = project(lib, st.x); st)
project_analysis!(st::EnsembleState, lib) = (st.E = project(lib, st.E); st)
project_analysis!(st::AugmentedEnsemble, lib) = (st.S[1:st.nx, :] = project(lib, st.S[1:st.nx, :]); st)
project_analysis!(st, lib) = throw(ArgumentError("ProjectedDA はこの手法（$(typeof(st))）に対応していません"))

init_filter(p::ProjectedDA, exp::TwinExperiment, rng) = init_filter(p.method, exp, rng)
forecast_step!(st, p::ProjectedDA, model) = forecast_step!(st, p.method, model)
forecast_step!(st::EnsembleState, p::ProjectedDA, model) = forecast_step!(st, p.method, model)
function analysis!(st, p::ProjectedDA, obs::LinearObs, y, rng)
    analysis!(st, p.method, obs, y, rng)
    return project_analysis!(st, p.lib)
end

projected_name(::ThreeDVar) = "3D-Var"
projected_name(::EnKF_PO) = "EnKF-PO"
projected_name(::EKF_AUS) = "EKF-AUS"
projected_name(m::DAMethod) = string(nameof(typeof(m)))

assimilate(p::ProjectedDA, exp::TwinExperiment; rng::AbstractRNG=Xoshiro(1)) =
    run_filter(p, exp, projected_name(p.method) * "+proj"; rng)

"""
    ProjectedForecaster(f::Forecaster, lib::AttractorLibrary)

学習済みの予測モデル `f` の予測値を、1 ステップごとに `lib` で射影する予測モデル。
`forecast(pf, H, nsteps)` と `forecast_skill` が `Forecaster` と同じように使える。
"""
struct ProjectedForecaster{F<:Forecaster,L<:AttractorLibrary}
    f::F
    lib::L
    name::String
    dt::Float64
end
ProjectedForecaster(f::Forecaster, lib::AttractorLibrary) = ProjectedForecaster(f, lib, f.name * "+proj", f.dt)

function forecast(pf::ProjectedForecaster, H::AbstractArray{<:Real,3}, nsteps::Integer)
    f = pf.f
    S = init_augmented(f, H)
    P = zeros(f.nx, nsteps + 1, size(H, 3))
    P[:, 1, :] = S[1:f.nx, :]
    for k in 1:nsteps
        S = forecaster_step(f, S)
        S[1:f.nx, :] = project(pf.lib, S[1:f.nx, :])
        P[:, k+1, :] = S[1:f.nx, :]
    end
    return P
end
forecast(pf::ProjectedForecaster, H::AbstractVecOrMat, nsteps::Integer) =
    forecast(pf, reshape(H, size(H, 1), size(H, 2), 1), nsteps)[:, :, 1]
