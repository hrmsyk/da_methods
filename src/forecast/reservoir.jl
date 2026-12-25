# リザバーコンピューティングによる予測（自律モードの ESN; Jaeger & Haas 2004, Pathak et al. 2018）

"""
    ESN(; n=300, spectral_radius=0.9, input_scale=0.3, leak=1.0, bias_scale=1.0,
        nonlinear_fraction=1.0, ridge=1e-11, washout=100)

エコーステートネットワーク。固定したランダムな再帰結合ネットワークに時系列を入力し、
その状態の線形結合で次の変化量を予測する。学習はリードアウトのリッジ回帰だけ。
パラメータの意味は `ReservoirObserver` と同じ。
"""
Base.@kwdef struct ESN <: ForecastMethod
    n::Int = 300
    spectral_radius::Float64 = 0.9
    input_scale::Float64 = 0.3
    leak::Float64 = 1.0
    bias_scale::Float64 = 1.0
    nonlinear_fraction::Float64 = 1.0
    ridge::Float64 = 1e-11
    washout::Int = 100
end
method_label(::ESN) = "RC"

struct ESNCore
    res::Reservoir
    Wout::Matrix{Float64}      # 出力 × (1 + 入力 + ノード)
end
memory_dim(c::ESNCore) = size(c.res.W, 1)
warmup_steps(::ESNCore) = 50

function core_step(c::ESNCore, U::AbstractMatrix, M::AbstractMatrix)
    r = reservoir_step(c.res, M, U)
    return c.Wout * vcat(ones(1, size(U, 2)), U, r), r
end

function fit_core(m::ESN, Us, Ds, rng)
    nin, nseq, T = size(Us)
    T > m.washout || throw(ArgumentError("学習データの長さ $T が washout=$(m.washout) 以下です"))
    res = Reservoir(rng, m, nin)
    nf = 1 + nin + m.n
    G, B = zeros(nf, nf), zeros(size(Ds, 1), nf)
    r = zeros(m.n, nseq)
    # 計画行列をすべて持つと大きいので、まとまりごとに ΦΦᵀ と DΦᵀ を足し込む
    chunk = max(1, 2000 ÷ nseq)
    Φ = ones(nf, chunk * nseq)
    D = zeros(size(Ds, 1), chunk * nseq)
    c = 0
    flush!() = c > 0 && (Φv = view(Φ, :, 1:c*nseq); mul!(G, Φv, Φv', 1.0, 1.0);
                         mul!(B, view(D, :, 1:c*nseq), Φv', 1.0, 1.0); c = 0)
    for t in 1:T
        u = view(Us, :, :, t)
        r = reservoir_step(res, r, u)
        t > m.washout || continue
        cols = c*nseq+1:(c+1)*nseq
        Φ[2:nin+1, cols] = u
        Φ[nin+2:end, cols] = r
        D[:, cols] = view(Ds, :, :, t)
        c += 1
        c == chunk && flush!()
    end
    flush!()
    λ = m.ridge * (T - m.washout) * nseq
    for i in 2:nf
        G[i, i] += λ
    end
    return ESNCore(res, Matrix((cholesky(Symmetric(G)) \ B')'))
end
