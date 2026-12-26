# データから学習する手法（リザバー観測器と予測モデル）のテスト

@testset "リザバー観測器" begin
    m = Lorenz63()
    obs = LinearObs(3; σo=sqrt(2.0))
    e = make_twin(m; nsteps=2000, obs_interval=8, obs, rng=Xoshiro(0))
    r = assimilate(ReservoirObserver(n=200, ntrain=5000), e)
    @test size(r.xa) == size(e.xt)
    @test mean_rmse(r, e; skip=300) < sqrt(2.0) * 0.7           # 観測誤差より十分小さい
    @test r.info[:train_time] > 0
    # x だけの観測から y, z も推定できる（Lu et al. 2017）
    ex = make_twin(m; nsteps=2000, obs_interval=8, obs=LinearObs(3; idx=[1], σo=0.1), rng=Xoshiro(0))
    rx = assimilate(ReservoirObserver(n=200, ntrain=5000), ex)
    @test mean_rmse(rx, ex; skip=300) < 1.5
    # 学習済みの観測器は条件の違う実験には使えない
    tr = train_reservoir(ReservoirObserver(n=50, ntrain=500), m, obs, 8)
    @test assimilate(tr, e).xa == assimilate(tr, e).xa
    @test_throws ArgumentError assimilate(tr, ex)

    # スペクトル半径
    W = DAMethods.reservoir_matrix(Xoshiro(1), 80, 0.7)
    @test maximum(abs, eigvals(W)) ≈ 0.7
    # 条件付きリヤプノフ指数：負なら異なる初期状態が同じ状態へ収束し、正なら収束しない
    U = randn(Xoshiro(2), 1, 600)
    for (ρ, sgn) in ((0.8, -1), (3.0, 1))
        res = DAMethods.Reservoir(Xoshiro(3), ReservoirObserver(n=80, spectral_radius=ρ, bias_scale=0.0), 1)
        λ = conditional_lyapunov(res, U)
        @test sign(λ) == sgn
        r1, r2 = randn(Xoshiro(4), 80), randn(Xoshiro(5), 80)
        for k in axes(U, 2)
            r1, r2 = DAMethods.reservoir_step(res, r1, U[:, k]), DAMethods.reservoir_step(res, r2, U[:, k])
        end
        @test (norm(r1 - r2) < 1e-6) == (sgn < 0)
    end
    # 線形ノードだけのリザバーでは、指数は入力によらず log(スペクトル半径)
    res = DAMethods.Reservoir(Xoshiro(3), ReservoirObserver(n=80, spectral_radius=0.8, nonlinear_fraction=0.0), 1)
    @test length(res.linear) == 80
    @test conditional_lyapunov(res, U) ≈ log(0.8) atol = 0.02
    # 局所化したリザバー（Lorenz-96）
    m96 = Lorenz96(n=12)
    e96 = make_twin(m96; nsteps=300, obs_interval=1, obs=LinearObs(12; σo=1.0), rng=Xoshiro(1))
    r96 = assimilate(ReservoirObserver(n=100, ntrain=2000, input_scale=0.1, ridge=1e-4, loc_radius=2.0), e96)
    @test mean_rmse(r96, e96; skip=100) < 0.9
end

@testset "データから学習する予測モデル" begin
    m = Lorenz63()
    X = trajectory(m, forecast(m, [1.0, 2.0, 20.0], 2000), 3000)
    fits = Dict(f.name => f for f in [train_forecaster(c, m; ntrain=4000, rng=Xoshiro(7)) for c in
        (AR(p=5), VAR(p=5), NVAR(), Analog(), ESN(n=150), MLP(hidden=(32, 32), iterations=3000),
         LSTM(hidden=16, iterations=400))])
    persistence = sqrt(mean(abs2, X[:, 11:end] .- X[:, 1:end-10]))
    for (name, f) in fits
        s = forecast_skill(f, X; nlead=100, nstart=20)
        @test s.rmse[1] == 0 && length(s.rmse) == 101 && length(s.valid) == 20
        @test s.rmse[11] < persistence / 2           # 0.1 時間先は持続予報の半分以下の誤差
        # まとめて計算しても 1 本ずつでも同じ
        H = cat(X[:, 1:60], X[:, 501:560]; dims=3)
        @test forecast(f, H, 5)[:, :, 2] ≈ forecast(f, X[:, 501:560], 5)
    end
    vt(name) = mean(forecast_skill(fits[name], X; nlead=800, nstart=20).valid)
    @test vt("NVAR") > 3 && vt("RC") > 3
    @test vt("VAR") < 1                              # 線形モデルはカオスを予測できない

    # VAR は、線形モデルから作ったデータの係数を復元する
    A = [0.9 0.2; -0.2 0.9]
    Y = reduce(hcat, accumulate((x, _) -> A * x + [0.1, 0.0] + 0.1randn(Xoshiro(hash(x)), 2), 1:3000; init=[1.0, 0.0]))
    f = train_forecaster(VAR(p=1), Y, 1.0)
    J = hcat([forecast(f, e, 1)[:, 2] - forecast(f, zeros(2), 1)[:, 2] for e in ([1.0, 0.0], [0.0, 1.0])]...)
    @test J ≈ A atol = 0.03

    # 多項式の説明変数：1 + n + n(n+1)/2 個
    Φ = DAMethods.polynomial_features([2.0; 3.0;;], 2)
    @test vec(Φ) == [1, 2, 3, 4, 6, 9]
    @test size(DAMethods.polynomial_features(rand(4, 2), 3), 1) == binomial(4 + 3, 3)

    # 逆伝播の勾配が差分と一致する
    rng = Xoshiro(1)
    for (c, U, D, ps) in ((DAMethods.MLPCore(rng, (3, 5, 4, 2)), randn(rng, 3, 7), randn(rng, 2, 7), c -> [c.W..., c.b...]),
                          (DAMethods.LSTMCore(rng, 3, 4, 2), randn(rng, 3, 5, 6), randn(rng, 2, 5, 6), c -> [c.W, c.b, c.V, c.c]))
        _, g = DAMethods.loss_and_gradient(c, U, D)
        for (p, gp) in zip(ps(c), g)
            gn = map(eachindex(p)) do k
                v = p[k]
                p[k] = v + 1e-5; a = DAMethods.loss_and_gradient(c, U, D)[1]
                p[k] = v - 1e-5; b = DAMethods.loss_and_gradient(c, U, D)[1]
                p[k] = v
                (a - b) / 2e-5
            end
            @test vec(gp) ≈ gn atol = 1e-7
        end
    end

    @testset "ETKF への組み込み" begin
        e = make_twin(m; nsteps=2000, obs_interval=8, obs=LinearObs(3; σo=sqrt(2.0)), rng=Xoshiro(0))
        ref = mean_rmse(assimilate(ETKF(inflation=1.05), e), e; skip=300)
        for name in ("NVAR", "RC")
            r = assimilate(ForecasterETKF(fits[name]; inflation=1.05), e)
            @test r.method == "ETKF+$name"
            @test mean_rmse(r, e; skip=300) < 1.5ref
            @test length(r.spread) == e.nsteps + 1
        end
        @test_throws ArgumentError ForecasterETKF(fits["RC"]; loc_radius=2.0)
        # 近傍だけを使う学習と局所化（Lorenz-96）
        m96 = Lorenz96()
        f96 = train_forecaster(NVAR(p=1, degree=3), m96; ntrain=2000, stencil=3)
        e96 = make_twin(m96; nsteps=300, obs_interval=1, obs=LinearObs(40; σo=1.0), rng=Xoshiro(1))
        r96 = assimilate(ForecasterETKF(f96; inflation=1.1, loc_radius=4.0), e96)
        @test r96.method == "LETKF+NVAR"
        @test mean_rmse(r96, e96; skip=100) < 0.6
        @test_throws DimensionMismatch assimilate(ForecasterETKF(f96), e)
    end
end
