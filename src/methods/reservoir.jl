# リザバーコンピューティング（RC）による状態推定：リザバー観測器
#
# 固定したランダムな再帰結合ネットワーク（リザバー、エコーステートネットワーク ESN）に観測の
# 時系列を入力し、リザバーの状態の線形結合（リードアウト）でモデルの全変数を推定する
# （reservoir observer, Lu et al. 2017）。学習するのはリードアウトの重みだけで、リッジ回帰 1 回で済む。
#
#   r(k)  = (1 − a) r(k−1) + a φ(W r(k−1) + W_in u(k) + b)       u(k)：標準化した観測
#   x̂(t_k + j Δt) = x̄ + W_out,j [1; r(k)]                       j = 0, …, （観測間隔 − 1）
#
# 観測のない時刻の推定も予報モデルを使わず、観測時刻からの経過ステップ j ごとの重みで直接求める。
# 学習データは予報モデルの長期積分と、それに観測誤差を加えた模擬観測で、同化実験の真値は使わない
# （3D-Var の B を気候学的共分散から作るのと同じ情報源）。

"""
    ReservoirObserver(; n=300, spectral_radius=0.9, input_scale=0.3, leak=1.0, bias_scale=1.0,
                      nonlinear_fraction=1.0, ridge=1e-7, ntrain=10000, washout=200, loc_radius=Inf)

リザバーコンピューティングによる状態推定（リザバー観測器, Lu et al. 2017）。
解析のたびに予報モデルを積分する代わりに、観測の履歴から状態を直接推定する。

- `n`                  : リザバーのノード数
- `spectral_radius`    : 結合行列 W のスペクトル半径（記憶の長さを決める）
- `input_scale`        : 標準化した観測に掛ける入力重みの大きさ（非線形性の強さを決める）
- `leak`               : 漏れ率 a（1 で通常の ESN、小さいほどゆっくり変化する）
- `bias_scale`         : バイアス b の大きさ（tanh の奇対称性を破るために必要）
- `nonlinear_fraction` : tanh ノードの割合 p。1 未満なら残りを線形ノードにした混合リザバー（Inubushi & Yoshimura 2017）
- `ridge`              : リッジ回帰の正則化係数（1 サンプルあたり）
- `ntrain`, `washout`  : 学習に使う観測の回数と、初期状態の影響を除くために捨てる回数
- `loc_radius`         : 有限にすると、状態の成分ごとに、この距離以内の観測だけを入力とする別々の
                         リザバーを使う（並列リザバー, Pathak et al. 2018 と同じ考え方の局所化）

`assimilate(method, exp; rng)` は学習と推定を続けて行う。`rng` はリザバーの重みと学習データを決める。
`elapsed` は推定だけの時間で、学習の時間は `info[:train_time]` に入る。
学習済みのものを使い回すには `train_reservoir` を使う。
"""
Base.@kwdef struct ReservoirObserver <: DAMethod
    n::Int = 300
    spectral_radius::Float64 = 0.9
    input_scale::Float64 = 0.3
    leak::Float64 = 1.0
    bias_scale::Float64 = 1.0
    nonlinear_fraction::Float64 = 1.0
    ridge::Float64 = 1e-7
    ntrain::Int = 10000
    washout::Int = 200
    loc_radius::Float64 = Inf
end

"""
    Reservoir(rng, method, nin; W)

固定重みのリザバー。`W`：結合行列、`Win`：入力重み、`b`：バイアス、
`linear`：線形ノードの番号、`a`：漏れ率。
"""
struct Reservoir
    W::Matrix{Float64}
    Win::Matrix{Float64}
    b::Vector{Float64}
    linear::Vector{Int}
    a::Float64
end

"""スペクトル半径を `ρ` にそろえた n×n のランダム結合行列（要素は正規分布）。"""
function reservoir_matrix(rng::AbstractRNG, n::Integer, ρ::Real)
    W = randn(rng, n, n)
    return W .* (ρ / maximum(abs, eigvals(W)))
end

function Reservoir(rng::AbstractRNG, method, nin::Integer;
                   W=reservoir_matrix(rng, method.n, method.spectral_radius))
    n = method.n
    Win = method.input_scale .* (2 .* rand(rng, n, nin) .- 1)
    b = method.bias_scale .* (2 .* rand(rng, n) .- 1)
    nlin = n - round(Int, method.nonlinear_fraction * n)
    return Reservoir(W, Win, b, sort(randperm(rng, n)[1:nlin]), method.leak)
end

"""
    reservoir_step(res, r, u)

リザバーの状態 `r` を、入力 `u` で 1 ステップ進める（行列を渡すと各列を別々のリザバーとして進める）。
"""
function reservoir_step(res::Reservoir, r::AbstractVecOrMat, u::AbstractVecOrMat)
    v = muladd(res.W, r, res.Win * u) .+ res.b
    φ = tanh.(v)
    isempty(res.linear) || (φ[res.linear, :] .= v[res.linear, :])
    return (1 - res.a) .* r .+ res.a .* φ
end

"""
    conditional_lyapunov(res, U; washout=100, rng)

入力系列 `U`（各列が 1 時刻の入力）で駆動したリザバーの条件付き（最大）リヤプノフ指数（1 ステップあたり）。
負なら、初期状態によらず同じ入力に対して同じ状態へ収束する（共通入力信号同期、エコーステート性）。
"""
function conditional_lyapunov(res::Reservoir, U::AbstractMatrix; washout::Integer=100,
                              rng::AbstractRNG=Xoshiro(0))
    n = size(res.W, 1)
    size(U, 2) > washout || throw(ArgumentError("入力の長さが washout 以下です"))
    r, δ = zeros(n), normalize(randn(rng, n))
    s = 0.0
    for k in axes(U, 2)
        v = res.W * r .+ res.Win * view(U, :, k) .+ res.b
        dφ = 1 .- tanh.(v) .^ 2
        dφ[res.linear] .= 1
        δ = (1 - res.a) .* δ .+ res.a .* dφ .* (res.W * δ)
        g = norm(δ)
        δ ./= g
        k > washout && (s += log(g))
        r = reservoir_step(res, r, view(U, :, k))
    end
    return s / (size(U, 2) - washout)
end

# 1 個のリザバーが担当する範囲：入力に使う観測の番号と、推定する状態成分の番号
struct ReservoirUnit
    res::Reservoir
    obs_idx::Vector{Int}
    targets::Vector{Int}
    Wout::Matrix{Float64}     # (length(targets)·観測間隔) × (n + 1)
end

"""
    TrainedReservoir

`train_reservoir` で作る学習済みのリザバー観測器。`assimilate(trained, exp)` で推定に使う。
学習したときと同じモデル・観測演算子・観測間隔の実験にだけ使える。
"""
struct TrainedReservoir{M,O} <: DAMethod
    model::M
    obs::O
    obs_interval::Int
    units::Vector{ReservoirUnit}
    ymean::Vector{Float64}
    ystd::Vector{Float64}
    train_time::Float64
end

"""リザバーごとの（入力に使う観測, 推定する成分）。局所化しないときは 1 個のリザバーで全成分を推定する。"""
function reservoir_layout(obs::LinearObs, nx::Integer, loc_radius::Real)
    isinf(loc_radius) && return [(collect(1:obs_dim(obs)), collect(1:nx))]
    locs = obs_locations(obs)
    return map(1:nx) do i
        sel = findall(l -> cyclic_distance(i, l, nx) <= loc_radius, locs)
        isempty(sel) && throw(ArgumentError("成分 $i から距離 $loc_radius 以内に観測がありません"))
        (sel, [i])
    end
end

"""
    train_reservoir(method, model, obs, obs_interval; rng=Xoshiro(1), x_init=nothing)

予報モデルの長期積分と模擬観測からリードアウトの重みを学習し、`TrainedReservoir` を返す。
`x_init` を省くと、既定の初期値に乱数の摂動を加えて積分したアトラクタ上の点から始める。
"""
function train_reservoir(method::ReservoirObserver, model, obs::LinearObs, obs_interval::Integer;
                         rng::AbstractRNG=Xoshiro(1), x_init=nothing)
    nx, ny, q = state_dim(model), obs_dim(obs), Int(obs_interval)
    K = method.washout + method.ntrain
    t = @elapsed begin
        x0 = x_init === nothing ? default_x0(model) .+ randn(rng, nx) : x_init
        X = trajectory(model, forecast(model, x0, 1000), (K + 1) * q - 1)   # 列 s+1 がステップ s
        Y = observe(obs, X[:, q+1:q:end]) + cholesky(Symmetric(obs.R)).L * randn(rng, ny, K)
        ymean, ystd = vec(mean(Y; dims=2)), vec(std(Y; dims=2))
        U = (Y .- ymean) ./ ystd
        layout = reservoir_layout(obs, nx, method.loc_radius)
        W = reservoir_matrix(rng, method.n, method.spectral_radius)
        units = map(layout) do (sel, targets)
            res = Reservoir(rng, method, length(sel); W)
            # 計画行列 Φ（各列が 1 時刻の [1; r]）と、対応する真の状態 Z
            Φ = ones(method.n + 1, method.ntrain)
            Z = zeros(length(targets) * q, method.ntrain)
            r = zeros(method.n)
            for k in 1:K
                r = reservoir_step(res, r, view(U, sel, k))
                k > method.washout || continue
                Φ[2:end, k-method.washout] = r
                Z[:, k-method.washout] = vec(view(X, targets, k*q+1:(k+1)*q))
            end
            # リッジ回帰 W_out = Z Φᵀ (Φ Φᵀ + λ K I)⁻¹（定数項には罰則を掛けない）
            G = Φ * Φ'
            for i in 2:method.n+1
                G[i, i] += method.ridge * method.ntrain
            end
            Wout = Matrix((cholesky(Symmetric(G)) \ (Φ * Z'))')
            ReservoirUnit(res, sel, targets, Wout)
        end
    end
    return TrainedReservoir(model, obs, q, units, ymean, ystd, t)
end

function assimilate(tr::TrainedReservoir, exp::TwinExperiment; rng::AbstractRNG=Xoshiro(1))
    (exp.model == tr.model && exp.obs_interval == tr.obs_interval &&
     exp.obs.H == tr.obs.H && exp.obs.R == tr.obs.R) ||
        throw(ArgumentError("学習したときとモデル・観測・観測間隔が異なります。train_reservoir をやり直してください"))
    q, ns = tr.obs_interval, exp.nsteps
    xa = zeros(state_dim(exp.model), ns + 1)
    t = @elapsed begin
        xa[:, 1:min(q, ns + 1)] .= exp.xb0      # 最初の観測までは第一推定値のまま
        U = (exp.yo .- tr.ymean) ./ tr.ystd
        for unit in tr.units
            r = zeros(size(unit.res.W, 1))
            for (k, s) in enumerate(exp.obs_steps)
                r = reservoir_step(unit.res, r, view(U, unit.obs_idx, k))
                z = reshape(unit.Wout * vcat(1.0, r), length(unit.targets), q)
                cols = s+1:min(s + q, ns + 1)
                xa[unit.targets, cols] = view(z, :, 1:length(cols))
            end
        end
    end
    return DAResult("RC-obs", xa; elapsed=t, info=Dict{Symbol,Any}(:train_time => tr.train_time))
end

assimilate(method::ReservoirObserver, exp::TwinExperiment; rng::AbstractRNG=Xoshiro(1)) =
    assimilate(train_reservoir(method, exp.model, exp.obs, exp.obs_interval; rng), exp)
