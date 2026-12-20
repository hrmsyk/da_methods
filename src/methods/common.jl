# 逐次型（フィルタ型）手法に共通の同化サイクル
#
# 各フィルタは次の関数を実装する：
#   init_filter(method, exp, rng)            -> 状態オブジェクト st
#   forecast_step!(st, method, model)        -> 1 モデルステップ予報
#   analysis!(st, method, obs, y, rng)       -> 観測 y による解析
#   estimate(st)                             -> 状態推定値（平均）
#   spread(st)                               -> 不確実性の大きさ（スプレッド）

"""
    climatology_cov(model; nsamples=5000, interval=10, spinup=1000, x_init=default_x0(model))

アトラクタ上の長期積分から求めた気候学的共分散。3D-Var / 4D-Var の背景誤差共分散 B を
`α * climatology_cov(model)` のように作る際の基準に使う。
"""
function climatology_cov(model; nsamples::Integer=5000, interval::Integer=10,
                         spinup::Integer=1000, x_init=default_x0(model))
    x0 = forecast(model, x_init, spinup)
    X = trajectory(model, x0, nsamples * interval)[:, 1:interval:end]
    return Matrix(Symmetric(cov(X; dims=2)))
end

"""
    run_filter(method, exp; rng)

逐次型手法の同化サイクルを実行し、各モデルステップの推定値とスプレッドを記録する。
観測時刻の推定値は解析値、それ以外は予報値。
"""
function run_filter(method::DAMethod, exp::TwinExperiment, name::AbstractString; rng::AbstractRNG)
    nx, ns = state_dim(exp.model), exp.nsteps
    xa = zeros(nx, ns + 1)
    sp = zeros(ns + 1)
    t = @elapsed begin
        st = init_filter(method, exp, rng)
        xa[:, 1] = estimate(st); sp[1] = spread(st)
        j = 1
        for s in 1:ns
            forecast_step!(st, method, exp.model)
            if j <= length(exp.obs_steps) && exp.obs_steps[j] == s
                analysis!(st, method, exp.obs, view(exp.yo, :, j), rng)
                j += 1
            end
            xa[:, s + 1] = estimate(st); sp[s + 1] = spread(st)
        end
    end
    return DAResult(name, xa; spread=sp, elapsed=t)
end

"""初期アンサンブル：第一推定値のまわりに N(0, σb0² I) の摂動を加える。"""
initial_ensemble(exp::TwinExperiment, m::Integer, rng::AbstractRNG) =
    exp.xb0 .+ exp.σb0 .* randn(rng, state_dim(exp.model), m)

"""アンサンブルの各メンバーを 1 ステップ予報する。"""
function forecast_ensemble!(E::AbstractMatrix, model)
    for i in axes(E, 2)
        E[:, i] = forecast(model, view(E, :, i), 1)
    end
    return E
end
