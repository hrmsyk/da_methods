# 4 次元アンサンブル変分法（4DEnVar）
#
# 同化窓の中の各時刻の摂動 X_t（アンサンブルを非線形モデルで積分して得る）を使い、窓内のすべての観測で
#   δx_t = Σ_j X_t,j ∘ α_j                （α は窓の間で時間変化しない重み。局所化しなければ δx_t = X_t w）
# の形の修正量を求める（Liu et al. 2008; Lorenc 2003）。4D-Var が随伴モデルで計算する時間方向の共分散を、
# アンサンブルの標本共分散 P_ts = ρ ∘ (X_t X_sᵀ) / (m − 1) で置き換えるので、接線形・随伴モデルが要らない。
# コスト関数は 2 次なので、最小点をカルマンゲインの形で直接求める。摂動は 4 次元の（L）ETKF で更新する。

"""
    FourDEnVar(; m=10, inflation=1.0, window=4, loc_radius=Inf)

4DEnVar。
- `m`          : アンサンブル数
- `inflation`  : 乗算的インフレーション係数 ρ（窓全体の摂動を √ρ 倍する）
- `window`     : 同化窓の長さ（観測間隔の何倍か）。1 で局所化しなければ、同化サイクルは ETKF と同じになる
- `loc_radius` : 局所化半径（空間だけ。時間方向には局所化しない）

`DAResult.xa` は、4D-Var と同じく窓内のすべての観測を使った推定。
"""
Base.@kwdef struct FourDEnVar <: DAMethod
    m::Int = 10
    inflation::Float64 = 1.0
    window::Int = 4
    loc_radius::Float64 = Inf
end

function assimilate(method::FourDEnVar, exp::TwinExperiment; rng::AbstractRNG=Xoshiro(1))
    model, obs, nx, ns, m = exp.model, exp.obs, state_dim(exp.model), exp.nsteps, method.m
    W = method.window * exp.obs_interval
    locs = obs_locations(obs)
    Lx = localization_matrix(nx, method.loc_radius)
    Rinv = inv(obs.R)
    xa, sp = zeros(nx, ns + 1), zeros(ns + 1)
    t = @elapsed begin
        E = initial_ensemble(exp, m, rng)
        xa[:, 1] = vec(mean(E; dims=2)); sp[1] = ensemble_spread(E)
        t0 = 0
        while t0 < ns
            n = min(W, ns - t0)
            _, path = propagate_steps(model, E, n)       # 窓内の各ステップのアンサンブル
            jobs = findall(s -> t0 < s <= t0 + n, exp.obs_steps)
            mp = [mean_and_perturbations(P, isempty(jobs) ? 1.0 : method.inflation) for P in pushfirst!(path, E)]
            if isempty(jobs)
                foreach(((i, (x, X)),) -> (xa[:, t0+i] = x; sp[t0+i] = sqrt(sum(abs2, X) / (nx * (m - 1)))), enumerate(mp))
                E = path[end]
                t0 += n
                continue
            end
            nobs = length(jobs)
            hyb = [observed_ensemble(obs, mp[exp.obs_steps[j]-t0+1]...) for j in jobs]
            Yb = reduce(vcat, last.(hyb))                            # 窓内の全観測の摂動
            d = reduce(vcat, [exp.yo[:, j] - h[1] for (j, h) in zip(jobs, hyb)])
            olocs = repeat(locs, nobs)
            # 重みの元になる z = (ρ ∘ Y Yᵀ/(m−1) + R)⁻¹ d は窓全体で 1 回だけ解けばよい
            ρyy, ρxy = Lx[olocs, olocs], Lx[:, olocs]
            z = (ρyy .* (Yb * Yb' ./ (m - 1)) + kron(Matrix(1.0I, nobs, nobs), obs.R)) \ d
            Ts = ensemble_transforms(nx, Yb, zeros(length(d)), kron(Matrix(1.0I, nobs, nobs), Rinv), m, olocs, method.loc_radius)
            for (i, (x, X)) in enumerate(mp)
                Ea = apply_transforms(x + (ρxy .* (X * Yb' ./ (m - 1))) * z, X, Ts)
                xa[:, t0+i] = vec(mean(Ea; dims=2)); sp[t0+i] = ensemble_spread(Ea)
                i == n + 1 && (E = Ea)
            end
            t0 += n
        end
    end
    return DAResult("4DEnVar", xa; spread=sp, elapsed=t)
end
