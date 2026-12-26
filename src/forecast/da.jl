# 学習した予測モデルを予報に使うアンサンブル同化（ETKF / LETKF）
#
# 予報モデルの代わりに `Forecaster` で各メンバーを進める。RC や LSTM の記憶も、状態に並べた拡張状態
# s = [x; 記憶] の一部とみなし、ETKF の重みで x と一緒に更新する（記憶と観測の相関を使った修正になる）。

"""
    ForecasterETKF(f::Forecaster; m=10, inflation=1.0, loc_radius=Inf)

学習済みの予測モデル `f` を予報に使う ETKF。`loc_radius` を有限にすると LETKF と同じ局所化をする
（記憶を持つ手法では `stencil` を指定して学習したものに限る）。
`f` の 1 ステップは実験のモデルの 1 ステップと同じ長さでなければならない。
"""
struct ForecasterETKF{F<:Forecaster} <: DAMethod
    forecaster::F
    m::Int
    inflation::Float64
    loc_radius::Float64
end
function ForecasterETKF(f::Forecaster; m::Integer=10, inflation::Real=1.0, loc_radius::Real=Inf)
    isfinite(loc_radius) && f.stencil === nothing && memory_dim(f.core) > 0 &&
        throw(ArgumentError("記憶を持つ手法を局所化するには、stencil を指定して学習してください"))
    return ForecasterETKF(f, Int(m), Float64(inflation), Float64(loc_radius))
end

mutable struct AugmentedEnsemble
    S::Matrix{Float64}      # 各列が [x; 記憶]
    nx::Int
end
estimate(st::AugmentedEnsemble) = vec(mean(view(st.S, 1:st.nx, :); dims=2))
spread(st::AugmentedEnsemble) = ensemble_spread(st.S[1:st.nx, :])

function init_filter(method::ForecasterETKF, exp::TwinExperiment, rng)
    f = method.forecaster
    f.nx == state_dim(exp.model) || throw(DimensionMismatch("予測モデルと実験の状態次元が異なります"))
    f.dt ≈ exp.model.dt || throw(ArgumentError("予測モデルの時間幅 $(f.dt) が実験のモデルの $(exp.model.dt) と異なります"))
    E = initial_ensemble(exp, method.m, rng)
    return AugmentedEnsemble(init_augmented(f, reshape(E, f.nx, 1, :)), f.nx)
end

forecast_step!(st::AugmentedEnsemble, method::ForecasterETKF, model) =
    (st.S = forecaster_step(method.forecaster, st.S); st)

function analysis!(st::AugmentedEnsemble, method::ForecasterETKF, obs::AbstractObs, y, rng)
    nx, m = st.nx, method.m
    sm, X = mean_and_perturbations(st.S, method.inflation)
    yb, Yb = observed_ensemble(obs, sm[1:nx], X[1:nx, :])
    d = y - yb
    Rinv = inv(obs.R)
    Ts = ensemble_transforms(nx, Yb, d, Rinv, m, obs_locations(obs), method.loc_radius)
    st.S = transform_augmented(method.forecaster, sm, X, Ts)
    return st
end

"""拡張状態 `s̄ + X` に変換行列 `Ts` を掛ける。局所化するときは、成分 i の記憶にも成分 i の変換を使う。"""
function transform_augmented(f::Forecaster, sm, X, Ts)
    length(Ts) == 1 && return sm .+ X * Ts[1]
    nx, nmem = f.nx, memory_dim(f.core)
    S = sm .+ X
    for (i, T) in enumerate(Ts)
        T === nothing && continue
        rows = vcat(i, nx+(i-1)*nmem+1:nx+i*nmem)      # 成分 i と、それに付随する記憶
        S[rows, :] = sm[rows] .+ X[rows, :] * T
    end
    return S
end

assimilate(method::ForecasterETKF, exp::TwinExperiment; rng::AbstractRNG=Xoshiro(1)) =
    run_filter(method, exp, (isinf(method.loc_radius) ? "ETKF+" : "LETKF+") * method.forecaster.name; rng)
