# リヤプノフ指数：アトラクタの「実質的な次元」を測る
#
# 微小な誤差が、方向ごとに平均してどれだけの速さで成長・減衰するかを表す。
# 直交する摂動 E を接線形モデルで進め、QR 分解で直交化し直すことを繰り返す（Benettin et al. 1980）：
#   M E_k = E_{k+1} R_{k+1},   λ_i = ⟨log (R_{k+1})_ii⟩ / (経過時間)
# E の先頭 i 列は、誤差が最も成長しやすい i 次元の部分空間（後ろ向きリヤプノフベクトル）に近づく。

"""
    tl_columns(model, x, X)

状態 `x` を 1 ステップ進めた状態と、摂動の各列 `X`（nx×m）に接線形モデルを 1 ステップ作用させた行列を返す。
"""
function tl_columns(model::AbstractModel, x, X::AbstractMatrix)
    Y = similar(X)
    for j in axes(X, 2)
        Y[:, j] = tl_step(model, x, view(X, :, j))
    end
    return Vector(step_rk4(model, x)), Y
end

"""QR 分解の Q（nx×m）と、対角成分が正になるように符号をそろえた R の対角成分。"""
function orthonormalize(X::AbstractMatrix)
    F = qr(X)
    r = diag(F.R)
    s = ifelse.(r .< 0, -1.0, 1.0)
    return Matrix(F.Q) .* s', abs.(r)
end

"""
    lyapunov_spectrum(model; k=state_dim(model), nblocks=5000, block=2, spinup=1000, rng=Xoshiro(1))

大きい順に `k` 個のリヤプノフ指数（モデル時間あたり）。`block` ステップごとに QR 分解で直交化し、
最初の 1/10 は方向がそろうまでの助走として平均から除く。
"""
function lyapunov_spectrum(model::AbstractModel; k::Integer=state_dim(model), nblocks::Integer=5000,
                           block::Integer=2, spinup::Integer=1000, rng::AbstractRNG=Xoshiro(1))
    x = spinup_state(model; spinup)
    E, _ = orthonormalize(randn(rng, state_dim(model), k))
    s = zeros(k)
    nskip = nblocks ÷ 10
    for b in 1:nskip+nblocks
        for _ in 1:block
            x, E = tl_columns(model, x, E)
        end
        E, r = orthonormalize(E)
        b > nskip && (s .+= log.(r))
    end
    return s ./ (nblocks * block * model.dt)
end

"""
    kaplan_yorke_dimension(λ)

大きい順に並べたリヤプノフ指数 `λ` から求めるアトラクタの次元（カプラン・ヨーク次元）。
和 λ₁ + … + λ_j が 0 以上である最大の j に、残りの割合 (λ₁ + … + λ_j) / |λ_{j+1}| を足す。
"""
function kaplan_yorke_dimension(λ::AbstractVector)
    s = cumsum(λ)
    s[1] < 0 && return 0.0
    j = findlast(>=(0), s)
    return j == length(λ) ? Float64(j) : j + s[j] / abs(λ[j+1])
end
