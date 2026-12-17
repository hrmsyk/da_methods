# 評価指標

"""
    rmse(xa, xt)

各時刻の二乗平均平方根誤差。`xa`, `xt` は nx×nt 行列（ベクトルなら 1 時刻分）。
"""
rmse(xa::AbstractVector, xt::AbstractVector) = sqrt(mean(abs2, xa .- xt))
rmse(xa::AbstractMatrix, xt::AbstractMatrix) = vec(sqrt.(mean(abs2, xa .- xt; dims=1)))

"""
    mean_rmse(xa, xt; skip=0)

先頭 `skip` 時刻（スピンアップ）を除いた RMSE の時間平均。
"""
mean_rmse(xa::AbstractMatrix, xt::AbstractMatrix; skip::Integer=0) =
    mean(rmse(xa[:, skip+1:end], xt[:, skip+1:end]))

"""
    ensemble_spread(E)

アンサンブル `E`（nx×m）のスプレッド：成分ごとの不偏分散の平均の平方根。
"""
ensemble_spread(E::AbstractMatrix) = sqrt(mean(var(E; dims=2)))

"""
    mean_rmse(res::DAResult, exp::TwinExperiment; skip=0)
"""
mean_rmse(res::DAResult, exp::TwinExperiment; skip::Integer=0) = mean_rmse(res.xa, exp.xt; skip)
