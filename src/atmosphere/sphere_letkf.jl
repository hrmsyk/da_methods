# 球面上の大気モデルのための LETKF
#
# Lorenz モデル用の `LETKF` は成分番号の差を距離とみなす。ここでは球面上の水平距離と
# 鉛直方向の距離（気圧の対数の差）で局所化する（Hunt et al. 2007; Miyoshi & Yamane 2007）。
# モデルには依存せず、行列（nx × m のアンサンブル）だけを受け取る。

"""
    AtmosGrid(lon, lat, σ)

水平格子点の経度・緯度 [度] と、鉛直層の σ（気圧 / 地表気圧、上から下の順）。
状態ベクトルは u, v, T, q（それぞれ 水平格子点数 × 層数）と地表気圧 ps を、この順に並べたもの。
"""
struct AtmosGrid
    lon::Vector{Float64}
    lat::Vector{Float64}
    σ::Vector{Float64}
end

const ATMOS_VARS = (:u, :v, :T, :q)

ncolumns(g::AtmosGrid) = length(g.lon)
nlevels(g::AtmosGrid) = length(g.σ)
state_dim(g::AtmosGrid) = ncolumns(g) * (4nlevels(g) + 1)

"""
    state_range(grid, var[, k])

状態ベクトルのうち、変数 `var`（`:u, :v, :T, :q, :ps`）の第 `k` 層（省略すると全層）が占める範囲。
"""
function state_range(g::AtmosGrid, var::Symbol)
    nc, nl = ncolumns(g), nlevels(g)
    var === :ps && return (4nc * nl + 1):(4nc * nl + nc)
    i = findfirst(==(var), ATMOS_VARS)
    i === nothing && throw(ArgumentError("unknown variable: $var"))
    return ((i - 1) * nc * nl + 1):(i * nc * nl)
end
function state_range(g::AtmosGrid, var::Symbol, k::Integer)
    var === :ps && return state_range(g, :ps)
    1 <= k <= nlevels(g) || throw(ArgumentError("level $k is out of range"))
    return state_range(g, var)[((k - 1) * ncolumns(g) + 1):(k * ncolumns(g))]
end

"""球面上の 2 点（経度・緯度は度）の大円距離 [km]。"""
function great_circle(lon1, lat1, lon2, lat2; radius=6371.0)
    a = sind((lat2 - lat1) / 2)^2 + cosd(lat1) * cosd(lat2) * sind((lon2 - lon1) / 2)^2
    return 2radius * asin(min(1.0, sqrt(a)))
end

"""
    area_rmse(grid, xa, xt, var[, k])

面積（緯度の余弦）で重みを付けた二乗平均平方根誤差。
"""
function area_rmse(g::AtmosGrid, xa::AbstractVector, xt::AbstractVector, var::Symbol, k...)
    r = state_range(g, var, k...)
    s = w = 0.0
    for (n, i) in enumerate(r)
        c = cosd(g.lat[mod1(n, ncolumns(g))])
        s += c * abs2(xa[i] - xt[i])
        w += c
    end
    return sqrt(s / w)
end

"""アンサンブル `E`（nx × m）の、面積で重みを付けたスプレッド。"""
function area_spread(g::AtmosGrid, E::AbstractMatrix, var::Symbol, k...)
    r = state_range(g, var, k...)
    s = w = 0.0
    for (n, i) in enumerate(r)
        c = cosd(g.lat[mod1(n, ncolumns(g))])
        s += c * var_row(E, i)
        w += c
    end
    return sqrt(s / w)
end
var_row(E, i) = var(view(E, i, :))

"""
    StationObs(grid; stations, σ=(u=1.0, v=1.0, T=1.0, q=1e-3, ps=1.0), q_levels)

観測所の真上で、全層の u, v [m/s] と T [K]、`q_levels` の層の q [kg/kg]、地表気圧 [hPa] を測る観測
（ラジオゾンデに相当）。`stations` は観測所のある水平格子点の番号。`σ` は観測誤差の標準偏差。
"""
struct StationObs
    stations::Vector{Int}
    idx::Vector{Int}          # 状態ベクトルの中の位置
    station::Vector{Int}      # 何番目の観測所か
    lnσ::Vector{Float64}      # 高さ（σ の対数、地表気圧は 0）
    σo::Vector{Float64}
end
function StationObs(g::AtmosGrid; stations, σ=(u=1.0, v=1.0, T=1.0, q=1e-3, ps=1.0),
                    q_levels=findall(>=(0.5), g.σ))
    idx, st, lnσ, σo = Int[], Int[], Float64[], Float64[]
    for (s, c) in enumerate(stations)
        for v in ATMOS_VARS, k in (v === :q ? q_levels : 1:nlevels(g))
            push!(idx, state_range(g, v, k)[c]); push!(st, s)
            push!(lnσ, log(g.σ[k])); push!(σo, getfield(σ, v))
        end
        push!(idx, state_range(g, :ps)[c]); push!(st, s); push!(lnσ, 0.0); push!(σo, σ.ps)
    end
    return StationObs(collect(Int, stations), idx, st, lnσ, σo)
end
obs_dim(o::StationObs) = length(o.idx)
"""真値 `x` に観測誤差を加えた観測。"""
observe(o::StationObs, x::AbstractVector, rng::AbstractRNG) = x[o.idx] .+ o.σo .* randn(rng, obs_dim(o))

"""
    thin_stations(grid, spacing)

互いの距離が `spacing` [km] 以上になるように選んだ水平格子点の番号（ほぼ一様な観測網）。
"""
function thin_stations(g::AtmosGrid, spacing; rng::AbstractRNG=Xoshiro(1))
    chosen = Int[]
    for i in randperm(rng, ncolumns(g))
        all(j -> great_circle(g.lon[i], g.lat[i], g.lon[j], g.lat[j]) >= spacing, chosen) && push!(chosen, i)
    end
    return sort!(chosen)
end

"""
    SphereLETKF(; loc_h=1000.0, loc_v=0.5, inflation=1.0, rtps=0.0)

球面上の LETKF。

- `loc_h`：水平の局所化半径 [km]、`loc_v`：鉛直の局所化半径（気圧の対数の差）。
  R⁻¹ に Gaspari–Cohn 関数を掛け、どちらも半径の 2 倍で重みが 0 になる。
  両方を `Inf` にすると局所化なし（ETKF と一致）
- `inflation`：予報誤差共分散に掛ける係数 ρ（一様な乗算的インフレーション）
- `rtps`：解析後のスプレッドを予報時のスプレッドへ戻す割合 α（Whitaker & Hamill 2012）。
  観測の多い場所ほど大きく膨らませるので、観測の少ない場所でスプレッドが際限なく増えない
"""
Base.@kwdef struct SphereLETKF
    loc_h::Float64 = 1000.0
    loc_v::Float64 = 0.5
    inflation::Float64 = 1.0
    rtps::Float64 = 0.0
end

"""
`etkf_weights` と同じ重みを、観測誤差で割った摂動 `Z`（m × 観測数）と差 `d` から求める。
固有値分解を 1 回で済ませ、多数の格子点で繰り返す計算を速くしたもの。
"""
function scaled_etkf_weights(Z, d)
    m = size(Z, 1)
    λ, V = eigen!(Symmetric(BLAS.syrk('U', 'N', 1.0, Z)))
    λ .= max.(λ, 0) .+ (m - 1)
    wa = V * ((V' * (Z * d)) ./ λ)
    Wa = (V .* sqrt.((m - 1) ./ λ)') * V'
    return wa, Wa
end

"""
    analysis!(E, method::SphereLETKF, grid, obs, y)

予報アンサンブル `E`（nx × m）を、観測 `y` による解析アンサンブルで上書きする。
水平格子点ごとに並列に計算する（`julia -t 4` などで起動すると速くなる）。
"""
function analysis!(E::AbstractMatrix, method::SphereLETKF, args...)
    # 小さな行列の計算を格子点ごとに並列化するので、行列計算ライブラリ側の並列化は止めておく
    nblas = BLAS.get_num_threads()
    BLAS.set_num_threads(1)
    try
        return letkf_analysis!(E, method, args...)
    finally
        BLAS.set_num_threads(nblas)
    end
end

function letkf_analysis!(E::AbstractMatrix, method::SphereLETKF, g::AtmosGrid, obs::StationObs, y::AbstractVector)
    nx, m = size(E)
    nx == state_dim(g) || throw(DimensionMismatch("size(E, 1) = $nx, state_dim(grid) = $(state_dim(g))"))
    nc, nl = ncolumns(g), nlevels(g)
    xm = vec(mean(E; dims=2))
    X = sqrt(method.inflation) .* (E .- xm)
    # 観測空間の摂動と平均との差（観測誤差で割っておく）
    YbT = permutedims(X[obs.idx, :] ./ obs.σo)          # m × 観測数
    d = (y .- xm[obs.idx]) ./ obs.σo
    byst = [Int[] for _ in obs.stations]
    foreach(((j, s),) -> push!(byst[s], j), enumerate(obs.station))
    lnσ = log.(g.σ)
    rows = [Int[] for _ in 1:nl]           # 層ごとの、状態ベクトルの中のオフセット
    for k in 1:nl, v in 1:4
        push!(rows[k], ((v - 1) * nl + (k - 1)) * nc)
    end
    push!(rows[nl], 4nc * nl)              # 地表気圧は最下層の重みで更新する
    # 局所化しない場合は、全格子点で同じ重みになるので一度だけ計算する（ETKF と一致）
    everywhere = isinf(method.loc_h) && isinf(method.loc_v)
    wa0, Wa0 = everywhere ? scaled_etkf_weights(YbT, d) : (zeros(0), zeros(0, 0))
    Threads.@threads for c in 1:nc
        near, wh = Int[], Float64[]
        everywhere || for (s, i) in enumerate(obs.stations)
            w = gaspari_cohn(great_circle(g.lon[c], g.lat[c], g.lon[i], g.lat[i]) / method.loc_h)
            w > 0 && (append!(near, byst[s]); append!(wh, fill(w, length(byst[s]))))
        end
        for k in 1:nl
            w = [wh[n] * gaspari_cohn((obs.lnσ[j] - lnσ[k]) / method.loc_v) for (n, j) in enumerate(near)]
            sel = findall(>(0), w)
            if isempty(sel) && !everywhere
                for o in rows[k]
                    @views E[o + c, :] .= xm[o + c] .+ X[o + c, :]
                end
                continue
            end
            j, sw = near[sel], sqrt.(w[sel])
            wa, Wa = everywhere ? (wa0, Wa0) : scaled_etkf_weights(YbT[:, j] .* sw', sw .* d[j])
            for o in rows[k]
                xb = X[o + c, :]
                xa = Wa' * xb                      # 解析摂動
                if method.rtps > 0
                    sa, sb = std(xa), std(xb)
                    sa > 0 && (xa .*= 1 + method.rtps * (sb - sa) / sa)
                end
                @views E[o + c, :] .= xm[o + c] .+ dot(xb, wa) .+ xa
            end
        end
    end
    return E
end
