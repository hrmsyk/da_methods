# ハイブリッド・アンサンブル変分法（ハイブリッド 3DEnVar）
#
# 背景誤差共分散を、時間的に一定の B（3D-Var）とアンサンブルの標本共分散 Pᵉ の重み付き和
#   B_hyb = (1 − β) B + β (ρ ∘ Pᵉ)
# にする（Hamill & Snyder 2000; Lorenc 2003; Buehner 2005）。ρ ∘ は Gaspari–Cohn 関数による
# 局所化（シューア積）。平均は B_hyb を使った 3D-Var のコスト関数
#   J(x) = ½ (x − x̄ᶠ)ᵀ B_hyb⁻¹ (x − x̄ᶠ) + ½ (y − Hx)ᵀ R⁻¹ (y − Hx)
# の最小点で、観測演算子が線形なのでカルマンゲインの形で直接求める。
# アンサンブルの摂動は ETKF（局所化するときは LETKF）で更新し、ハイブリッドの解析平均に
# 付け替える（hybrid ETKF–3DVar, Wang et al. 2008 と同じ構成）。
# β = 0 で一定の B の 3D-Var、β = 1 でアンサンブルだけの EnKF（平均の式）になる。

"""
    HybridEnVar(B; β=0.5, m=10, inflation=1.0, loc_radius=Inf)

ハイブリッド 3DEnVar。
- `B`          : 時間的に一定の背景誤差共分散（3D-Var と同じもの）
- `β`          : アンサンブル共分散の重み（0 ≤ β ≤ 1）
- `m`          : アンサンブル数
- `inflation`  : 乗算的インフレーション係数 ρ
- `loc_radius` : 局所化半径（`Inf` なら局所化しない）
"""
struct HybridEnVar{TB<:AbstractMatrix} <: AbstractEnKF
    B::TB
    β::Float64
    m::Int
    inflation::Float64
    loc_radius::Float64
end
HybridEnVar(B::AbstractMatrix; β::Real=0.5, m::Integer=10, inflation::Real=1.0, loc_radius::Real=Inf) =
    HybridEnVar(B, Float64(β), Int(m), Float64(inflation), Float64(loc_radius))

"""成分どうしの距離にもとづく Gaspari–Cohn の局所化行列（`L = Inf` なら全要素 1）。"""
function localization_matrix(nx::Integer, L::Real)
    isinf(L) && return ones(nx, nx)
    return [gaspari_cohn(cyclic_distance(i, j, nx) / L) for i in 1:nx, j in 1:nx]
end

"""
    etkf_perturbations(X, Yb, Rinv, m, locs, L)

ETKF（`L = Inf`）または LETKF の変換で解析摂動を作る（平均の更新は含まない）。
"""
function etkf_perturbations(X, Yb, Rinv, m, locs, L)
    nx = size(X, 1)
    dz = zeros(size(Yb, 1))
    if isinf(L)
        _, Wa = etkf_weights(Yb, dz, Rinv, m)
        return X * Wa
    end
    Xa = similar(X)
    for i in 1:nx
        w = [gaspari_cohn(cyclic_distance(i, l, nx) / L) for l in locs]
        sel = findall(>(0), w)
        if isempty(sel)
            Xa[i, :] = X[i, :]
            continue
        end
        sw = sqrt.(w[sel])
        _, Wa = etkf_weights(Yb[sel, :], dz[sel], sw .* Rinv[sel, sel] .* sw', m)
        Xa[i, :] = X[i:i, :] * Wa
    end
    return Xa
end

function analysis!(st::EnsembleState, method::HybridEnVar, obs::LinearObs, y, rng)
    nx, m = size(st.E)
    xm, X = mean_and_perturbations(st.E, method.inflation)
    H, R = obs.H, obs.R
    Pe = localization_matrix(nx, method.loc_radius) .* (X * X' ./ (m - 1))
    Bh = (1 - method.β) .* method.B .+ method.β .* Pe
    K = Bh * H' / (H * Bh * H' + R)
    xa = xm + K * (y - H * xm)
    Xa = etkf_perturbations(X, H * X, inv(R), m, obs_locations(obs), method.loc_radius)
    st.E = xa .+ Xa
    return st
end

assimilate(method::HybridEnVar, exp::TwinExperiment; rng::AbstractRNG=Xoshiro(1)) =
    run_filter(method, exp, "Hybrid-EnVar"; rng)
