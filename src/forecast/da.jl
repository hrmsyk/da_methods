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

function analysis!(st::AugmentedEnsemble, method::ForecasterETKF, obs::LinearObs, y, rng)
    nx, m = st.nx, method.m
    sm, X = mean_and_perturbations(st.S, method.inflation)
    Yb = obs.H * X[1:nx, :]
    d = y - obs.H * sm[1:nx]
    Rinv = inv(obs.R)
    if isinf(method.loc_radius)
        wa, Wa = etkf_weights(Yb, d, Rinv, m)
        st.S = sm .+ X * (wa .+ Wa)
        return st
    end
    locs = obs_locations(obs)
    nmem = memory_dim(method.forecaster.core)
    Sa = sm .+ X
    for i in 1:nx
        w = [gaspari_cohn(cyclic_distance(i, l, nx) / method.loc_radius) for l in locs]
        sel = findall(>(0), w)
        isempty(sel) && continue
        sw = sqrt.(w[sel])
        wa, Wa = etkf_weights(Yb[sel, :], d[sel], sw .* Rinv[sel, sel] .* sw', m)
        rows = vcat(i, nx+(i-1)*nmem+1:nx+i*nmem)      # 成分 i と、それに付随する記憶
        Sa[rows, :] = sm[rows] .+ X[rows, :] * (wa .+ Wa)
    end
    st.S = Sa
    return st
end

assimilate(method::ForecasterETKF, exp::TwinExperiment; rng::AbstractRNG=Xoshiro(1)) =
    run_filter(method, exp, (isinf(method.loc_radius) ? "ETKF+" : "LETKF+") * method.forecaster.name; rng)
