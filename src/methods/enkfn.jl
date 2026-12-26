# 有限サイズ・アンサンブルカルマンフィルタ（EnKF-N）
#
# Bocquet (2011) の EnKF-N を、アンサンブル空間の主問題（primal）として実装する。
# アンサンブル数 m が有限であることによる平均と共分散の不確かさを事前分布で積分すると、
# 重み w（x = x̄ + X w、X は割らない摂動）の事前分布は正規分布ではなく
#   p(w) ∝ (ε_m + ‖w‖²)^(−m/2),   ε_m = 1 + 1/m
# となり、コスト関数は
#   J(w) = ½ (d − Y w)ᵀ R⁻¹ (d − Y w) + (m/2) log(ε_m + ‖w‖²),   d = y − H x̄,  Y = H X
# になる。ETKF の事前項 ½ (m−1)‖w‖² を置き換えたもので、インフレーションに相当する効果を
# データから自動的に決める（完全モデルではインフレーションの調整が不要になる）。
# 解析摂動は、最小点でのヘッセ行列 𝓗 を使って W = [(m−1) 𝓗⁻¹]^{1/2} とする。

"""
    EnKF_N(; m=10, loc_radius=Inf)

有限サイズ EnKF（Bocquet 2011）。インフレーション係数を持たない。
`loc_radius` を有限にすると、LETKF と同じ R 局所化で格子点ごとに解析する（局所 EnKF-N）。
"""
Base.@kwdef struct EnKF_N <: AbstractEnKF
    m::Int = 10
    loc_radius::Float64 = Inf
end

"""
    enkfn_weights(Yb, d, Rinv, m)

EnKF-N の重み：コスト J(w) を最小化した wa と変換行列 Wa を返す。
`Yb` は観測空間の予報摂動（ny×m、割らない）、`d = y − H x̄b`、`Rinv` は（重み付き）R⁻¹。
"""
function enkfn_weights(Yb, d, Rinv, m)
    εm = 1 + 1 / m
    C = Yb' * Rinv
    A = Symmetric(C * Yb)                     # Yᵀ R⁻¹ Y
    b = C * d                                 # Yᵀ R⁻¹ d
    f(w) = (dot(w, A * w) - 2dot(b, w)) / 2 + m / 2 * log(εm + dot(w, w))
    g!(G, w) = (G .= A * w .- b .+ (m / (εm + dot(w, w))) .* w)
    res = Optim.optimize(f, g!, zeros(m), Optim.LBFGS(),
                         Optim.Options(g_abstol=1e-10, iterations=200))
    wa = Optim.minimizer(res)
    s = εm + dot(wa, wa)
    Hess = Matrix(A) + (m / s) * I - (2m / s^2) * (wa * wa')
    F = eigen(Symmetric(Hess))
    if minimum(F.values) <= 0
        # 最小点でヘッセ行列が正定値でないとき（まれ）はガウス・ニュートン近似を使う
        F = eigen(Symmetric(Matrix(A) + (m / s) * I))
    end
    Wa = F.vectors * Diagonal(sqrt.((m - 1) ./ F.values)) * F.vectors'
    return wa, Wa
end

function analysis!(st::EnsembleState, method::EnKF_N, obs::AbstractObs, y, rng)
    nx, m = size(st.E)
    xm, X = mean_and_perturbations(st.E, 1.0)
    yb, Yb = observed_ensemble(obs, xm, X)
    d = y - yb
    Rinv = inv(obs.R)
    if isinf(method.loc_radius)
        wa, Wa = enkfn_weights(Yb, d, Rinv, m)
        st.E = xm .+ X * (wa .+ Wa)
        return st
    end
    locs = obs_locations(obs)
    Ea = similar(st.E)
    for i in 1:nx
        w = [gaspari_cohn(cyclic_distance(i, l, nx) / method.loc_radius) for l in locs]
        sel = findall(>(0), w)
        if isempty(sel)
            Ea[i, :] = xm[i] .+ X[i, :]
            continue
        end
        sw = sqrt.(w[sel])
        Rloc = sw .* Rinv[sel, sel] .* sw'
        wa, Wa = enkfn_weights(Yb[sel, :], d[sel], Rloc, m)
        Ea[i, :] = xm[i] .+ X[i:i, :] * (wa .+ Wa)
    end
    st.E = Ea
    return st
end

assimilate(method::EnKF_N, exp::TwinExperiment; rng::AbstractRNG=Xoshiro(1)) =
    run_filter(method, exp, "EnKF-N"; rng)
