# 低周波と高周波に分けて学習する予測手法
#
# 時系列 x(t) を、ゆっくり変わる成分 L(t)（低周波）と残り H(t) = x(t) − L(t)（高周波）に分ける。
#
# 予測に使うには、時刻 t の L(t) を t までの値だけから計算しなければならない。全期間をフーリエ変換して
# 分けると、L(t) に t より後の値が混ざり、予測の精度が見かけ上よくなる。そこで、直近 W 個の値だけを使う
#
#   L(t) = Σ_{i=0}^{W-1} w_i x(t−i),   Σ w_i = 1
#
# の形の分け方だけを予測に使う。重み w の選び方：
#   window_fft_weights  直近 W 個を折り返してフーリエ変換し、周期が cutoff 以上の成分だけを残した最後の値
#   delay_weights       L(t) = x(t−d)。周波数では分けず、過去の値を入力に加えるだけの対照
#
# 学習のしかたは 3 通り：
#   BandSplit                L と H をそれぞれ標準化し、並べて 1 つの予測モデルに入力する
#   train_band_forecaster    L と H を別々の予測モデルで予測し、足し合わせる
#   train_lowpass_forecaster H をノイズとみなして捨て、L だけで学習・予測する

"""
    window_fft_weights(W, cutoff)

直近 `W` 個の値を時間方向に折り返して（長さ 2W の周期列にして）フーリエ変換し、周期が `cutoff` ステップ以上の成分だけを
残したときの、最後の時刻の値を与える重み（新しい順）。折り返すのは、両端の値の食い違いによる偽の振動を防ぐため。
"""
function window_fft_weights(W::Integer, cutoff::Real)
    2 < cutoff <= 2W || throw(ArgumentError("cutoff=$cutoff は 2 より大きく 2W=$(2W) 以下にしてください"))
    kmax = min(floor(Int, 2W / cutoff), W - 1)
    c(k, j) = cospi(k * (j - 0.5) / W)
    return [(1 + 2 * sum(c(k, W) * c(k, W - i) for k in 1:kmax; init=0.0)) / W for i in 0:W-1]
end

"""`d` ステップ前の値だけを取り出す重み。"""
delay_weights(d::Integer) = [zeros(d); 1.0]

"""
    split_bands(X, w)

行列 `X`（成分×時刻）を、各時刻までの値だけを使って低周波 `L` と高周波 `H = X - L` に分ける。
最初の時刻より前は、最初の値が続いていたとみなす。
"""
function split_bands(X::AbstractMatrix, w::AbstractVector)
    L = zeros(size(X))
    for t in axes(X, 2), (i, wi) in enumerate(w)
        s = max(t - i + 1, 1)
        @views L[:, t] .+= wi .* X[:, s]
    end
    return L, X - L
end

"""
    split_bands_full(X, cutoff)

全期間を一度にフーリエ変換して（両端は折り返す）、周期が `cutoff` ステップ以上の成分とそれ以外に分ける。
各時刻の値に**後の時刻の値も使う**ので、予測の入力に使うと精度が見かけ上よくなる。その影響を調べるための関数。
"""
function split_bands_full(X::AbstractMatrix, cutoff::Real)
    T = size(X, 2)
    kmax = min(floor(Int, 2T / cutoff), T - 1)
    C = [sqrt((k == 0 ? 1 : 2) / T) * cospi(k * (t - 0.5) / T) for t in 1:T, k in 0:kmax]
    L = (X * C) * C'
    return L, X - L
end

"""
    BandSplit(method; weights)

入力を低周波と高周波に分け、それぞれを標準化して並べたものを `method`（ESN や LSTM など）に入力する予測手法。
分けるのは入力だけで、予測するのは元の変数の変化量。`weights` は `window_fft_weights` などで作る。
"""
struct BandSplit{M<:ForecastMethod} <: ForecastMethod
    method::M
    weights::Vector{Float64}
end
BandSplit(method::ForecastMethod; weights::AbstractVector) = BandSplit(method, collect(Float64, weights))
method_label(m::BandSplit) = method_label(m.method) * "+bands"

struct BandSplitCore{C}
    inner::C
    w::Vector{Float64}
    sL::Vector{Float64}      # 各帯域の標準偏差（入力の成分ごと）
    sH::Vector{Float64}
end
memory_dim(c::BandSplitCore) = memory_dim(c.inner) + length(c.sL) * (length(c.w) - 1)
warmup_steps(c::BandSplitCore) = warmup_steps(c.inner) + length(c.w) - 1

function core_step(c::BandSplitCore, U::AbstractMatrix, M::AbstractMatrix)
    nin, ni = size(U, 1), memory_dim(c.inner)
    past = M[ni+1:end, :]                       # 過去の入力（新しい順に並べたもの）
    L = c.w[1] .* U
    for i in 1:length(c.w)-1
        L .+= c.w[i+1] .* view(past, (i-1)*nin+1:i*nin, :)
    end
    D, Mi = core_step(c.inner, vcat(L ./ c.sL, (U .- L) ./ c.sH), M[1:ni, :])
    return D, vcat(Mi, vcat(U, past)[1:size(past, 1), :])
end

function fit_core(m::BandSplit, Us, Ds, rng)
    nin, nseq, T = size(Us)
    L, H = split_bands(reshape(Us, nin * nseq, T), m.weights)
    L, H = reshape(L, nin, nseq, T), reshape(H, nin, nseq, T)
    scale(Z) = max.(vec(std(Z; dims=(2, 3))), 1e-12)
    sL, sH = scale(L), scale(H)
    return BandSplitCore(fit_core(m.method, cat(L ./ sL, H ./ sH; dims=1), Ds, rng), m.weights, sL, sH)
end

"""
    BandSumForecaster

`train_band_forecaster` で作る、低周波と高周波を別々に予測して足し合わせる予測モデル。
"""
struct BandSumForecaster{F<:Forecaster,G<:Forecaster}
    name::String
    low::F
    high::G
    w::Vector{Float64}
    nx::Int
    dt::Float64
    train_time::Float64
end

"""
    train_band_forecaster(method, X, dt; weights, method_high=method, stencil=nothing, rng=Xoshiro(1))
    train_band_forecaster(method, L, H, dt; weights, ...)

低周波を `method`、高周波を `method_high` で別々に学習する。2 つの帯域は予測中も互いに影響しない。
2 番目の形は、分け終わった系列 `L`, `H` を直接渡す（分け方の影響を調べるとき用）。
"""
function train_band_forecaster(method::ForecastMethod, X::AbstractMatrix, dt::Real; weights::AbstractVector, kw...)
    return train_band_forecaster(method, split_bands(X, weights)..., dt; weights, kw...)
end
function train_band_forecaster(method::ForecastMethod, L::AbstractMatrix, H::AbstractMatrix, dt::Real;
                               weights::AbstractVector, method_high::ForecastMethod=method,
                               stencil::Union{Nothing,Integer}=nothing, rng::AbstractRNG=Xoshiro(1))
    low = train_forecaster(method, L, dt; stencil, rng)
    high = train_forecaster(method_high, H, dt; stencil, rng)
    return BandSumForecaster(method_label(method) * "+bandsum", low, high, collect(Float64, weights), size(L, 1),
                             Float64(dt), low.train_time + high.train_time)
end

function forecast(f::BandSumForecaster, H::AbstractArray{<:Real,3}, nsteps::Integer)
    parts = [split_bands(view(H, :, :, j), f.w) for j in axes(H, 3)]
    return forecast(f, cat(first.(parts)...; dims=3), cat(last.(parts)...; dims=3), nsteps)
end
forecast(f::BandSumForecaster, H::AbstractVecOrMat, nsteps::Integer) =
    forecast(f, reshape(H, size(H, 1), size(H, 2), 1), nsteps)[:, :, 1]

"""分け終わった低周波と高周波の履歴（それぞれ nx×時刻×本数）から予測する。"""
forecast(f::BandSumForecaster, HL::AbstractArray{<:Real,3}, HH::AbstractArray{<:Real,3}, nsteps::Integer) =
    forecast(f.low, HL, nsteps) .+ forecast(f.high, HH, nsteps)

"""
    LowpassForecaster

`train_lowpass_forecaster` で作る、高周波をノイズとみなして取り除いてから予測するモデル。
"""
struct LowpassForecaster{F<:Forecaster}
    name::String
    forecaster::F
    cutoff::Float64
    nx::Int
    dt::Float64
    train_time::Float64
end

"""
    train_lowpass_forecaster(method, Y, dt; cutoff, stencil=nothing, rng=Xoshiro(1))

ノイズのある観測 `Y` から周期 `cutoff` ステップ未満の成分を取り除き、残りだけで `method` を学習する。
学習データはすべて過去のものなので、全期間を一度にフーリエ変換してよい。予測するときは、渡された履歴
（予測を始める時刻まで）だけをフーリエ変換して同じ処理をするので、未来の値は使わない。
"""
function train_lowpass_forecaster(method::ForecastMethod, Y::AbstractMatrix, dt::Real; cutoff::Real, kw...)
    t = @elapsed f = train_forecaster(method, split_bands_full(Y, cutoff)[1], dt; kw...)
    return LowpassForecaster(method_label(method) * "+lowpass", f, Float64(cutoff), f.nx, f.dt, t)
end

function forecast(f::LowpassForecaster, H::AbstractArray{<:Real,3}, nsteps::Integer)
    L = cat((split_bands_full(H[:, :, j], f.cutoff)[1] for j in axes(H, 3))...; dims=3)
    return forecast(f.forecaster, L, nsteps)
end
forecast(f::LowpassForecaster, H::AbstractVecOrMat, nsteps::Integer) =
    forecast(f, reshape(H, size(H, 1), size(H, 2), 1), nsteps)[:, :, 1]
