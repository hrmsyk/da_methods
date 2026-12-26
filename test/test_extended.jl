# スムーザー、逐次型フィルタ、非線形な観測、弱拘束 4D-Var、4DEnVar、ノイズ入りデータからの学習、ハイブリッド予測のテスト

@testset "拡張した同化手法" begin
    m = Lorenz63()
    σo = sqrt(2.0)
    obs = LinearObs(3; σo)
    e = make_twin(m; nsteps=2000, obs_interval=8, obs, rng=Xoshiro(0))
    es = make_twin(m; nsteps=203, obs_interval=8, obs, rng=Xoshiro(3))     # 最後の観測の後に端数のステップがある
    Bc = climatology_cov(m; nsamples=2000)
    skip = 300
    err(r) = mean_rmse(r, e; skip)
    ferr(r) = mean_rmse(r.info[:filter], e.xt; skip)

    @testset "EnKS" begin
        etkf = assimilate(ETKF(m=10, inflation=1.05), e)
        r = assimilate(EnKS(m=10, inflation=1.05, lag=5), e)
        @test r.info[:filter] ≈ etkf.xa rtol = 1e-10           # フィルタとしての推定は ETKF のまま
        @test err(r) < 0.8err(etkf)                            # 後の観測で過去の推定がよくなる
        @test mean(r.spread) < mean(etkf.spread)
        r0 = assimilate(EnKS(m=10, inflation=1.05, lag=0), es)
        @test r0.xa ≈ assimilate(ETKF(m=10, inflation=1.05), es).xa rtol = 1e-10
        # 線形・ガウスなら、EnKS の平均は全観測を一度に使ったベイズ推定と一致する（1 回の観測で確認）
        E0 = randn(Xoshiro(1), 3, 12)
        A = [0.9 0.3 0.0; -0.3 0.9 0.1; 0.0 0.0 1.0]
        E1 = A * E0
        y = [1.0, -0.5, 0.3]
        x1, X1 = DAMethods.mean_and_perturbations(E1, 1.0)
        Ts = DAMethods.ensemble_transforms(3, X1, y - x1, inv(obs.R), 12, 1:3, Inf)
        x0, X0 = DAMethods.mean_and_perturbations(E0, 1.0)
        P0 = cov(E0; dims=2)
        K = P0 * A' / (A * P0 * A' + obs.R)
        @test vec(mean(DAMethods.apply_transforms(x0, X0, Ts); dims=2)) ≈ x0 + K * (y - A * x0)
        # 局所化（Lorenz-96）
        m96 = Lorenz96()
        e96 = make_twin(m96; nsteps=300, obs_interval=1, obs=LinearObs(40; σo=1.0), rng=Xoshiro(1))
        rl = assimilate(LETKF(m=10, inflation=1.05, loc_radius=4.0), e96)
        rs = assimilate(EnKS(m=10, inflation=1.05, loc_radius=4.0, lag=4), e96)
        @test rs.info[:filter] ≈ rl.xa rtol = 1e-8
        @test mean_rmse(rs, e96; skip=100) < mean_rmse(rl, e96; skip=100)
    end

    @testset "IEnKS" begin
        # lag = 1 のフィルタとしての推定は IEnKF と一致する
        r1 = assimilate(IEnKS(m=10, inflation=1.02, lag=1), es)
        @test r1.info[:filter] ≈ assimilate(IEnKF(m=10, inflation=1.02), es).xa rtol = 1e-8
        @test r1.xa[:, end] ≈ r1.info[:filter][:, end]
        r = assimilate(IEnKS(m=10, inflation=1.02, lag=4), e)
        @test err(r) < ferr(r) < err(assimilate(ETKF(m=10, inflation=1.05), e))
        @test err(r) < err(assimilate(EnKS(m=10, inflation=1.05, lag=4), e))
        @test_throws ArgumentError IEnKS(lag=0)
    end

    @testset "解き直しを加えた LETKF" begin
        # 局所化しなければ、反復を 1 回で止めた IEnKF と一致する
        @test assimilate(ResolveLETKF(m=10), es).xa ≈ assimilate(IEnKF(m=10, maxiter=1), es).xa rtol = 1e-8
        # 観測間隔が長いと、解き直しで ETKF より精度がよくなる
        e16 = make_twin(m; nsteps=6000, obs_interval=16, obs, rng=Xoshiro(0))
        @test mean_rmse(assimilate(ResolveLETKF(m=10, inflation=1.05), e16), e16; skip) <
              0.8mean_rmse(assimilate(ETKF(m=10, inflation=1.1), e16), e16; skip)
        # 局所化（Lorenz-96）
        e96 = make_twin(Lorenz96(); nsteps=1200, obs_interval=4, obs=LinearObs(40; σo=1.0), rng=Xoshiro(1))
        l96(meth) = mean_rmse(assimilate(meth, e96), e96; skip=200)
        @test l96(ResolveLETKF(m=10, inflation=1.2, loc_radius=8.0)) < 0.95l96(LETKF(m=10, inflation=1.2, loc_radius=6.0))
        # 観測がない領域があっても、部分観測でも計算できる
        ep = make_twin(Lorenz96(); nsteps=40, obs_interval=4, obs=LinearObs(40; idx=1:10, σo=1.0), rng=Xoshiro(1))
        @test all(isfinite, assimilate(ResolveLETKF(m=10, loc_radius=2.0), ep).xa)
    end

    @testset "EAKF と RHF" begin
        for meth in (EAKF(m=10, inflation=1.05), RHF(m=20, inflation=1.05))
            r = assimilate(meth, e)
            @test err(r) < σo / 2
        end
        # EAKF は、観測誤差が無相関ならカルマンフィルタの平均・共分散と一致する
        E = randn(Xoshiro(1), 3, 20) .+ [1.0, 2.0, 3.0]
        st = DAMethods.EnsembleState(copy(E))
        y = [0.5, 1.0, 1.5]
        DAMethods.analysis!(st, EAKF(m=20), obs, y, Xoshiro(2))
        Pf, xf = cov(E; dims=2), vec(mean(E; dims=2))
        K = Pf / (Pf + obs.R)
        @test vec(mean(st.E; dims=2)) ≈ xf + K * (y - xf)
        @test cov(st.E; dims=2) ≈ (I - K) * Pf
        # RHF：大きなアンサンブルでは、正規分布の事前分布に対して正しい事後分布になる
        z = randn(Xoshiro(3), 5000) .+ 1
        zm, s2 = mean(z), var(z)
        for yo in (0.5, 3.0, 12.0, -12.0)
            za = DAMethods.observation_update(RHF(), z, yo, 0.5)
            @test all(isfinite, za) && sortperm(za) == sortperm(z)
            @test mean(za) ≈ (zm * 0.5 + yo * s2) / (0.5 + s2) atol = 0.3
        end
        # RHF：二峰性の事前分布で、観測に近い峰だけを残す（EAKF は中間に動かしてしまう）
        z = vcat(randn(Xoshiro(4), 50) .* 0.2 .- 3, randn(Xoshiro(5), 50) .* 0.2 .+ 3)
        inbetween(za) = count(x -> -2 < x < 2, za)
        @test inbetween(DAMethods.observation_update(RHF(), z, 2.5, 1.0)) <= 2
        @test inbetween(DAMethods.observation_update(EAKF(), z, 2.5, 1.0)) > 20
        @test_throws ArgumentError assimilate(RHF(), make_twin(m; nsteps=20, obs=LinearObs([1.0 0 0; 0 1 0], [1.0 0.5; 0.5 1.0])))
    end

    @testset "非線形な観測" begin
        nl = NonlinearObs(x -> x^2 / 10, 3; idx=[1, 3], σo=0.5)
        @test obs_dim(nl) == 2
        @test observe(nl, [1.0, 2.0, 3.0]) ≈ [0.1, 0.9]
        @test obs_jacobian(nl, [1.0, 2.0, 3.0]) ≈ [0.2 0 0; 0 0 0.6]
        # 恒等写像なら、すべての手法で LinearObs と同じ結果になる
        el = make_twin(m; nsteps=200, obs_interval=8, obs=LinearObs(3; σo), rng=Xoshiro(3))
        en = make_twin(m; nsteps=200, obs_interval=8, obs=NonlinearObs(identity, 3; σo), rng=Xoshiro(3))
        @test el.yo ≈ en.yo
        for meth in (EKF(inflation=1.01), EnKF_PO(), ETKF(), LETKF(loc_radius=1.0), EnKF_N(), IEnKF(), ParticleFilter(),
                     LocalParticleFilter(), EnKS(), IEnKS(), ResolveLETKF(), EAKF(), RHF(), FourDEnVar(), FourDVar(0.01Bc), WeakFourDVar(0.01Bc, 1e-4Bc))
            @test assimilate(meth, el).xa ≈ assimilate(meth, en).xa rtol = 1e-5
        end
        # 4D-Var の随伴による勾配（非線形な観測）
        w = Var4DWindow(m, nl, 16, [8, 16], [2.0 3.0; 40.0 50.0], e.xb0, inv(0.05Bc), inv(nl.R))
        @test var4d_gradient(w, e.xb0, :adjoint) ≈ var4d_gradient(w, e.xb0, :forwarddiff) rtol = 1e-8
    end

    @testset "弱拘束 4D-Var" begin
        win = Var4DWindow(m, obs, 34, [8, 16, 24, 32], e.yo[:, 1:4], e.xb0, inv(0.05Bc), inv(obs.R))
        LB = Matrix(cholesky(Symmetric(0.05Bc)).L)
        V = 0.3 .* randn(Xoshiro(1), 3, 5)
        g = DAMethods.weak4d_gradient(win, LB, 0.1LB, V)
        @test g ≈ DAMethods.ForwardDiff.gradient(v -> DAMethods.weak4d_cost(win, LB, 0.1LB, v), V) rtol = 1e-10
        # Q → 0 で強拘束 4D-Var に一致する
        rs = assimilate(FourDVar(0.01Bc), es)
        rw = assimilate(WeakFourDVar(0.01Bc, 1e-12Bc), es)
        @test rs.xa ≈ rw.xa rtol = 1e-4
        # モデル誤差があるときは、長い窓で強拘束より精度がよい
        bad = Lorenz63(ρ=30.0)
        eb = make_twin(bad; truth_model=m, nsteps=2000, obs_interval=8, obs=LinearObs(3; σo=0.5), rng=Xoshiro(0))
        s8 = mean_rmse(assimilate(FourDVar(0.01Bc; window=8), eb), eb; skip)
        w8 = mean_rmse(assimilate(WeakFourDVar(0.01Bc, 1e-3Bc; window=8), eb), eb; skip)
        @test w8 < 0.8s8
    end

    @testset "4DEnVar" begin
        # 窓が観測 1 回分なら、同化サイクルは ETKF と同じ（最後の観測より後の推定が一致する）
        r1 = assimilate(FourDEnVar(m=10, inflation=1.05, window=1), es)
        re = assimilate(ETKF(m=10, inflation=1.05), es)
        @test r1.xa[:, end] ≈ re.xa[:, end] rtol = 1e-8
        # 途中の時刻は、インフレーションがなければ lag = 1 の EnKS と一致する
        r1 = assimilate(FourDEnVar(m=10, window=1), es)
        @test r1.xa ≈ assimilate(EnKS(m=10, lag=1), es).xa rtol = 1e-8
        r4 = assimilate(FourDEnVar(m=10, inflation=1.1, window=2), e)
        @test err(r4) < σo / 3
        m96 = Lorenz96()
        e96 = make_twin(m96; nsteps=300, obs_interval=1, obs=LinearObs(40; σo=1.0), rng=Xoshiro(1))
        @test mean_rmse(assimilate(FourDEnVar(m=10, inflation=1.1, window=2, loc_radius=4.0), e96), e96; skip=100) < 0.4
    end
end

@testset "ノイズのある観測からの学習" begin
    m = Lorenz63(dt=0.02)
    X = trajectory(m, forecast(m, [3.0, 1.0, 15.0], 1000), 3000)
    test = trajectory(m, forecast(m, [1.0, 2.0, 20.0], 2000), 6000)
    σo = 0.45
    Y = X + σo .* randn(Xoshiro(5), size(X))
    vt(f) = mean(forecast_skill(f, test; nlead=600, nstart=40).valid)
    rf = RandomFeatures(n=200, ridge=1e-6)
    raw = train_forecaster(rf, Y, m.dt)
    @test vt(train_forecaster(rf, X, m.dt)) > 2vt(raw)                     # ノイズで予測が悪くなる
    # 正しいモデルに近い予測モデルで平滑化すると、観測より誤差が小さくなる
    good = train_forecaster(rf, X, m.dt)
    Xs = smooth_observations(good, Y; σo, lag=5)
    @test size(Xs) == size(Y)
    @test rmse(vec(Xs[:, 100:end]), vec(X[:, 100:end])) < 0.4σo
    it = train_forecaster_iterative(rf, Y, m.dt; σo, niter=4, inflation=1.2)
    @test it.name == "RandomFeatures+DA"
    @test vt(it) > 1.5vt(raw)
    @test train_forecaster_iterative(rf, Y, m.dt; σo, niter=0).core.C == raw.core.C
    ra = train_forecaster_rafda(RandomFeatures(n=100, ridge=1e-6), Y, m.dt; σo, m=100, γ=0.1, inflation=1.02)
    @test ra.name == "RAFDA"
    @test vt(ra) > 1.2vt(train_forecaster(RandomFeatures(n=100, ridge=1e-6), Y, m.dt))
end

@testset "ハイブリッド予測" begin
    m, bad = Lorenz63(), Lorenz63(ρ=29.4)
    X = trajectory(m, forecast(m, [3.0, 1.0, 15.0], 1000), 1000)
    test = trajectory(m, forecast(m, [1.0, 2.0, 20.0], 2000), 8000)
    vt(f) = mean(forecast_skill(f, test; nlead=1000, nstart=30).valid)
    hyb = train_forecaster(ESN(n=100, ridge=1e-9), X, m.dt; physics=bad)
    rc = train_forecaster(ESN(n=100, ridge=1e-9), X, m.dt)
    @test hyb.name == "Hybrid-RC"
    @test vt(hyb) > vt(rc)
    # 物理モデルが正しければ、線形回帰でもほぼ完全に予測できる
    exact = train_forecaster(VAR(p=1), X, m.dt; physics=m)
    @test forecast(exact, X[:, 1], 100) ≈ trajectory(m, X[:, 1], 100) rtol = 1e-4
    # 近傍だけを使う学習と、ETKF への組み込み
    m96 = Lorenz96(n=12)
    h96 = train_forecaster(NVAR(p=1), m96; ntrain=1000, stencil=2, physics=Lorenz96(n=12, F=9.0))
    e96 = make_twin(m96; nsteps=200, obs_interval=1, obs=LinearObs(12; σo=1.0), rng=Xoshiro(1))
    @test mean_rmse(assimilate(ForecasterETKF(h96; m=15, inflation=1.1), e96), e96; skip=100) < 0.5
    @test_throws ArgumentError train_forecaster(AR(), X, m.dt; physics=bad)
    @test_throws ArgumentError train_forecaster(ESN(), X, 0.02; physics=bad)
end
