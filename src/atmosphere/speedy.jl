# SpeedyWeather.jl の大気モデルでの双子実験
#
# モデルとの接続（SpeedyRun の作成、時間積分、格子点値との変換）は拡張
# ext/DAMethodsSpeedyWeatherExt.jl にあり、`using SpeedyWeather` で有効になる。
# 同化サイクルはモデルに依存しないので、ここに置く。

"""
    SpeedyRun(; truncation=32, nlayers=8, temperature_equator=302, temperature_poles=253, NF=Float32)

SpeedyWeather.jl の湿潤プリミティブ方程式モデル（`using SpeedyWeather` が必要）。全球が海の「水惑星」で、
海面水温は緯度だけの関数として固定する。地形や植生などの外部データをダウンロードせずに動く。
アンサンブルのメンバーごとに 1 つ作る。

    SpeedyRun(model)

自分で組み立てた `PrimitiveWetModel` を使う（地形や海陸分布のある設定など）。
海面水温や土壌水分が時間変化する設定では、それらは同化の対象にならない。
"""
struct SpeedyRun{S}
    sim::S
    SpeedyRun{S}(sim::S) where {S} = new{S}(sim)
end

"""状態（スペクトル係数と時刻）の写しを取り出す。"""
function save_state end
"""`save_state` で取り出した状態を書き込む。時間積分は次の `advance!` で改めて始まる。"""
function load_state! end
"""`hours` 時間だけ予報する。"""
function advance! end
"""現在の状態の格子点値を、`AtmosGrid` の並びのベクトル `x` に書き込む。地表気圧の単位は hPa。"""
function grid_state! end
"""格子点での修正量 `dx`（`AtmosGrid` の並び）をスペクトル係数に加える。"""
function add_increment! end

grid_state(run) = grid_state!(zeros(state_dim(AtmosGrid(run))), run)

"""
    AtmosTwin

大気モデルの双子実験。`xt` は同化時刻ごとの真値の格子点値（nx × (サイクル数 + 1)）、`yo` は観測。
"""
struct AtmosTwin{O}
    grid::AtmosGrid
    obs::O
    xt::Matrix{Float32}
    yo::Matrix{Float64}
    interval::Int          # 同化の間隔 [時間]
end

"""
    make_atmos_twin(truth, obs; ncycles=40, interval=6, rng=Xoshiro(1))

`truth`（`SpeedyRun`）を今の状態から積分して真値とし、`interval` 時間ごとに観測を作る。
"""
function make_atmos_twin(truth, obs; ncycles::Integer=40, interval::Integer=6, rng::AbstractRNG=Xoshiro(1))
    g = AtmosGrid(truth)
    xt = zeros(Float32, state_dim(g), ncycles + 1)
    yo = zeros(obs_dim(obs), ncycles)
    x = grid_state(truth)
    xt[:, 1] = x
    for c in 1:ncycles
        advance!(truth, interval)
        grid_state!(x, truth)
        xt[:, c + 1] = x
        yo[:, c] = observe(obs, x, rng)
    end
    return AtmosTwin(g, obs, xt, yo, interval)
end

"""
    assimilate(method, members, exp::AtmosTwin; save_mean=false)

`members`（`SpeedyRun` のベクトル）を初期アンサンブルとして同化サイクルを回す。
`method = nothing` なら同化せずに予報だけを続ける（比較の基準）。

返り値は、同化時刻ごとのアンサンブル平均の RMSE とスプレッド（変数ごとの `Dict`、層 × 時刻）。
`rmse_f`, `spread_f` は同化の直前（予報）、`rmse_a`, `spread_a` は直後（解析）の値で、
どちらも観測のない地点を含む全球で測る。
"""
function assimilate(method::Union{SphereLETKF, Nothing}, members::AbstractVector, exp::AtmosTwin; save_mean::Bool=false)
    g, m, nt = exp.grid, length(members), size(exp.yo, 2)
    E = zeros(state_dim(g), m)
    levels(v) = v === :ps ? 1 : nlevels(g)
    table() = Dict(v => zeros(levels(v), nt + 1) for v in (ATMOS_VARS..., :ps))
    out = (rmse_f=table(), spread_f=table(), rmse_a=table(), spread_a=table())
    means = save_mean ? zeros(Float32, state_dim(g), nt + 1) : nothing
    function record!(R, S, t)
        xm = vec(mean(E; dims=2))
        for v in (ATMOS_VARS..., :ps), k in 1:levels(v)
            R[v][k, t] = area_rmse(g, xm, view(exp.xt, :, t), v, k)
            S[v][k, t] = area_spread(g, E, v, k)
        end
        return xm
    end
    collect_states!() = Threads.@threads for i in 1:m
        grid_state!(view(E, :, i), members[i])
    end
    elapsed = @elapsed for t in 1:(nt + 1)
        t > 1 && Threads.@threads for i in 1:m
            advance!(members[i], exp.interval)
        end
        collect_states!()
        xm = record!(out.rmse_f, out.spread_f, t)
        if t > 1 && method !== nothing
            Ef = copy(E)
            analysis!(E, method, g, exp.obs, view(exp.yo, :, t - 1))
            Threads.@threads for i in 1:m
                add_increment!(members[i], view(E, :, i) .- view(Ef, :, i))
            end
            collect_states!()               # 球面調和関数の打ち切りを通した後の解析値で評価する
        end
        xm = record!(out.rmse_a, out.spread_a, t)
        save_mean && (means[:, t] = xm)
    end
    return (; out..., mean=means, elapsed)
end
