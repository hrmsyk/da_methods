# アンサンブルスムーザー（EnKS, IEnKS）
#
# フィルタは時刻 t の状態を t までの観測で推定する。スムーザーは t より後の観測も使って、過去の推定を直す。
#
# - EnKS（Evensen & van Leeuwen 2000）：ETKF（局所化するときは LETKF）の解析で得た重みを、過去 `lag` 回分の
#   観測間隔のアンサンブルにもそのまま掛ける。モデルの再積分は要らず、現在の推定は ETKF と変わらない。
# - IEnKS（Bocquet & Sakov 2014）：`lag` 回分前の観測時刻のアンサンブルから出発する軌道を、新しい観測に
#   合うようにガウス・ニュートン法で解き直す。過去だけでなく現在の推定もよくなる。lag = 1 で IEnKF と一致する。
#
# どちらも `DAResult.xa` に平滑化した推定（4D-Var と同じく、後の観測も使ったもの）を、
# `info[:filter]` に同じ計算の途中で得られるフィルタとしての推定（その時刻までの観測だけを使ったもの）を入れる。

"""
    EnKS(; m=10, inflation=1.0, lag=5, loc_radius=Inf)

アンサンブルカルマンスムーザー（固定ラグ）。
- `lag`        : 過去にさかのぼって直す長さ（観測間隔の何倍か）。0 なら ETKF・LETKF と一致する
- `loc_radius` : 局所化半径（`Inf` なら局所化しない）

`DAResult.xa` は平滑化した推定、`info[:filter]` はフィルタ（ETKF・LETKF）の推定。
"""
Base.@kwdef struct EnKS <: DAMethod
    m::Int = 10
    inflation::Float64 = 1.0
    lag::Int = 5
    loc_radius::Float64 = Inf
end

"""
    ensemble_transforms(nx, Yb, d, Rinv, m, locs, L)

ETKF の変換行列 `w 1ᵀ + W`（m×m）を格子点ごとに並べたベクトル。`L = Inf` なら全格子点で共通の 1 個だけを返す。
近くに観測がない格子点は `nothing`（解析しない）。
"""
function ensemble_transforms(nx, Yb, d, Rinv, m, locs, L)
    if isinf(L)
        wa, Wa = etkf_weights(Yb, d, Rinv, m)
        return Union{Nothing,Matrix{Float64}}[wa .+ Wa]
    end
    Ts = Vector{Union{Nothing,Matrix{Float64}}}(nothing, nx)
    for i in 1:nx
        w = [gaspari_cohn(cyclic_distance(i, l, nx) / L) for l in locs]
        sel = findall(>(0), w)
        isempty(sel) && continue
        sw = sqrt.(w[sel])
        wa, Wa = etkf_weights(Yb[sel, :], d[sel], sw .* Rinv[sel, sel] .* sw', m)
        Ts[i] = wa .+ Wa
    end
    return Ts
end

"""変換行列 `Ts`（`ensemble_transforms` の戻り値）をアンサンブル `x̄ + X` に掛ける。"""
function apply_transforms(xm, X, Ts)
    length(Ts) == 1 && return xm .+ X * Ts[1]
    E = xm .+ X
    for (i, T) in enumerate(Ts)
        T === nothing || (E[i, :] = xm[i] .+ X[i:i, :] * T)
    end
    return E
end

function assimilate(method::EnKS, exp::TwinExperiment; rng::AbstractRNG=Xoshiro(1))
    nx, ns, m = state_dim(exp.model), exp.nsteps, method.m
    obs, Rinv = exp.obs, inv(exp.obs.R)
    locs = obs_locations(obs)
    xf, sf = zeros(nx, ns + 1), zeros(ns + 1)      # フィルタとしての推定
    t = @elapsed begin
        hist = Vector{Matrix{Float64}}(undef, ns + 1)   # 各モデルステップのアンサンブル
        hist[1] = initial_ensemble(exp, m, rng)
        xf[:, 1] = vec(mean(hist[1]; dims=2)); sf[1] = ensemble_spread(hist[1])
        j = 1
        for s in 1:ns
            E = forecast_ensemble!(copy(hist[s]), exp.model)
            if j <= length(exp.obs_steps) && exp.obs_steps[j] == s
                xm, X = mean_and_perturbations(E, method.inflation)
                yb, Yb = observed_ensemble(obs, xm, X)
                Ts = ensemble_transforms(nx, Yb, view(exp.yo, :, j) - yb, Rinv, m, locs, method.loc_radius)
                E = apply_transforms(xm, X, Ts)
                # 過去のアンサンブルにも同じ重みを掛ける（インフレーションは現在の摂動だけに掛ける）
                first_step = j - method.lag >= 1 ? exp.obs_steps[j-method.lag] : 0
                for k in first_step:s-1
                    method.lag == 0 && break
                    xk, Xk = mean_and_perturbations(hist[k+1], 1.0)
                    hist[k+1] = apply_transforms(xk, Xk, Ts)
                end
                j += 1
            end
            hist[s+1] = E
            xf[:, s+1] = vec(mean(E; dims=2)); sf[s+1] = ensemble_spread(E)
        end
        xs = reduce(hcat, (vec(mean(E; dims=2)) for E in hist))
        ss = ensemble_spread.(hist)
    end
    return DAResult("EnKS", xs; spread=ss, elapsed=t, info=Dict{Symbol,Any}(:filter => xf, :filter_spread => sf))
end

"""
    IEnKS(; m=10, inflation=1.0, lag=5, maxiter=10, tol=1e-4)

反復型アンサンブルカルマンスムーザー（変換版、観測を 1 回ずつ使う SDA 方式、1 観測ごとに窓をずらす）。
- `lag`       : 同化窓の長さ（観測間隔の何倍か）。1 なら IEnKF と一致する
- `inflation` : 乗算的インフレーション係数 ρ（窓の始まりの摂動を √ρ 倍する）
- `maxiter`, `tol` : ガウス・ニュートン法の最大反復回数と収束判定

`DAResult.xa` は平滑化した推定、`info[:filter]` は各時刻までの観測だけを使った推定。
局所化はしないので、Lorenz-96 では不安定な方向の数（F = 8 で約 14）より多いメンバーが要る。
"""
Base.@kwdef struct IEnKS <: DAMethod
    m::Int = 10
    inflation::Float64 = 1.0
    lag::Int = 5
    maxiter::Int = 10
    tol::Float64 = 1e-4
    function IEnKS(m, inflation, lag, maxiter, tol)
        lag >= 1 || throw(ArgumentError("IEnKS の lag は 1 以上にしてください"))
        return new(m, inflation, lag, maxiter, tol)
    end
end

"""アンサンブル `E` を 1 ステップずつ `k` ステップ進め、(最後のアンサンブル, 途中のアンサンブル) を返す。"""
function propagate_steps(model, E, k)
    path = Matrix{Float64}[]
    for _ in 1:k
        E = forecast_ensemble!(copy(E), model)
        push!(path, E)
    end
    return E, path
end

function assimilate(method::IEnKS, exp::TwinExperiment; rng::AbstractRNG=Xoshiro(1))
    model, nx, ns = exp.model, state_dim(exp.model), exp.nsteps
    xs, ss = zeros(nx, ns + 1), zeros(ns + 1)
    xf, sf = zeros(nx, ns + 1), zeros(ns + 1)
    record!(x, s, k, E) = (x[:, k+1] = vec(mean(E; dims=2)); s[k+1] = ensemble_spread(E))
    niter = Int[]
    t = @elapsed begin
        E0 = initial_ensemble(exp, method.m, rng)     # 窓の始まりのアンサンブル
        t0, tprev = 0, 0                              # 窓の始まりと、前回の観測時刻
        Enow = E0
        record!(xf, sf, 0, E0)
        for (j, s) in enumerate(exp.obs_steps)
            # 前回の観測から今回の観測までの予報（フィルタとしての推定）
            _, path = propagate_steps(model, Enow, s - tprev)
            foreach(((i, E),) -> record!(xf, sf, tprev + i, E), enumerate(path))
            E0, n = iterative_analysis(model, exp.obs, view(exp.yo, :, j), E0, s - t0,
                                       method.inflation, method.maxiter, method.tol)
            push!(niter, n)
            # 窓の始まりを次の位置へずらす。窓から出る区間は、これで推定が確定する
            tnew = j >= method.lag ? exp.obs_steps[j-method.lag+1] : 0
            record!(xs, ss, t0, E0)
            E0, path = propagate_steps(model, E0, tnew - t0)
            foreach(((i, E),) -> record!(xs, ss, t0 + i, E), enumerate(path))
            t0 = tnew
            Enow = propagate_ensemble(model, E0, s - t0)
            record!(xf, sf, s, Enow)
            tprev = s
        end
        # 最後の窓と、最後の観測より後の予報
        record!(xs, ss, t0, E0)
        _, path = propagate_steps(model, E0, ns - t0)
        foreach(((i, E),) -> record!(xs, ss, t0 + i, E), enumerate(path))
        _, path = propagate_steps(model, Enow, ns - tprev)
        foreach(((i, E),) -> record!(xf, sf, tprev + i, E), enumerate(path))
    end
    return DAResult("IEnKS", xs; spread=ss, elapsed=t,
                    info=Dict{Symbol,Any}(:filter => xf, :filter_spread => sf, :iterations => niter))
end
