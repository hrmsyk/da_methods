# 低周波と高周波に分けて学習する予測手法のテスト

@testset "周波数による分割" begin
    X = cumsum(randn(Xoshiro(1), 3, 400); dims=2)
    w = window_fft_weights(20, 10)
    @test sum(w) ≈ 1                                         # 一定の値は低周波にそのまま残る
    L, H = split_bands(X, w)
    @test L + H ≈ X
    # 各時刻の値は、直近 20 個だけを折り返してフーリエ変換した結果の最後の値に等しい
    @test L[:, 150] ≈ split_bands_full(X[:, 131:150], 10)[1][:, end]
    # 後の時刻の値を変えても、前の時刻の分割は変わらない。全期間を一度に分けると変わる
    X2 = copy(X); X2[:, 201:end] .= 0
    @test split_bands(X2, w)[1][:, 1:200] == L[:, 1:200]
    @test !(split_bands_full(X2, 10)[1][:, 1:200] ≈ split_bands_full(X, 10)[1][:, 1:200])
    # 周期 50 の波は低周波に、周期 4 の波は高周波に入る
    t = 1:400
    slow, fast = sinpi.(2t ./ 50), 0.5 .* sinpi.(2t ./ 4)
    Lf, Hf = split_bands_full(permutedims(slow .+ fast), 10)
    @test maximum(abs, vec(Lf)[50:350] .- slow[50:350]) < 0.05
    @test maximum(abs, vec(Hf)[50:350] .- fast[50:350]) < 0.05
    @test split_bands(X, delay_weights(3))[1][:, 10] == X[:, 7]
    @test_throws ArgumentError window_fft_weights(20, 1)
end

@testset "帯域に分けて学習する予測モデル" begin
    m = Lorenz63()
    X = trajectory(m, forecast(m, [1.0, 2.0, 20.0], 2000), 4000)
    w = window_fft_weights(20, 10)
    # 予測中に順次分けた帯域が、系列を先に分けたものと一致する
    f = train_forecaster(BandSplit(VAR(p=1); weights=w), X, m.dt)
    L, H = split_bands((X[:, 1:300] .- f.μ) ./ f.σ, w)
    c = f.core
    D, _ = DAMethods.core_step(c.inner, vcat(L[:, 300:300] ./ c.sL, H[:, 300:300] ./ c.sH), zeros(0, 1))
    @test forecast(f, X[:, 1:300], 1)[:, 2] ≈ X[:, 300] + f.σd .* vec(D)

    esn = ESN(n=100, ridge=1e-9)
    Xt = trajectory(m, forecast(m, [1.0, 3.0, 25.0], 3000), 3000)
    persistence = sqrt(mean(abs2, Xt[:, 6:end] .- Xt[:, 1:end-5]))
    models = [train_forecaster(BandSplit(esn; weights=w), X, m.dt), train_band_forecaster(esn, X, m.dt; weights=w)]
    @test getfield.(models, :name) == ["RC+bands", "RC+bandsum"]
    hist = cat(Xt[:, 1:200], Xt[:, 501:700]; dims=3)
    for g in models
        @test forecast_skill(g, Xt; nlead=50, nstart=20).rmse[6] < persistence / 2
        @test forecast(g, hist, 5)[:, :, 2] ≈ forecast(g, Xt[:, 501:700], 5)
    end
    # 高周波を捨てる予測は、ノイズのある履歴の誤差を減らして始まる
    g = train_lowpass_forecaster(ESN(n=100, ridge=1e-4), X .+ randn(Xoshiro(2), size(X)), m.dt; cutoff=10)
    @test g.name == "RC+lowpass"
    Y = Xt .+ randn(Xoshiro(3), size(Xt))
    s = forecast_skill(g, Y; nlead=5, nstart=20, truth=Xt)
    @test s.rmse[1] < 0.9 * forecast_skill(models[1], Y; nlead=5, nstart=20, truth=Xt).rmse[1]
end
