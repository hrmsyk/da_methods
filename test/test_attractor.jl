# アトラクタの制約を使う手法（リヤプノフ指数、AUS、射影、オートエンコーダ）のテスト
using DAMethods, LinearAlgebra, Random, Statistics, Test

@testset "アトラクタの制約を使う手法" begin
    m = Lorenz63()
    σo = sqrt(2.0)
    exp = make_twin(m; nsteps=2000, obs_interval=8, obs=LinearObs(3; σo), rng=Xoshiro(1))
    skip = 400

    @testset "リヤプノフ指数" begin
        λ = lyapunov_spectrum(m; nblocks=4000, block=5)
        @test λ[1] ≈ 0.906 atol = 0.05
        @test abs(λ[2]) < 0.02
        @test sum(λ) ≈ -(m.σ + 1 + m.β) atol = 1e-3      # 指数の和は体積の縮小率（発散）に等しい
        @test 2.0 < kaplan_yorke_dimension(λ) < 2.1
        @test kaplan_yorke_dimension([1.0, 0.0, -2.0]) ≈ 2.5
        @test kaplan_yorke_dimension([-1.0, -2.0]) == 0
        @test kaplan_yorke_dimension([1.0, 0.5]) == 2
    end

    @testset "EKF-AUS" begin
        # 方向の数が状態の次元と等しければ EKF と一致する
        exp_s = make_twin(m; nsteps=200, obs_interval=8, obs=LinearObs(3; σo), rng=Xoshiro(3))
        ra = assimilate(EKF_AUS(m=3, inflation=1.02), exp_s)
        re = assimilate(EKF(inflation=1.02), exp_s)
        @test ra.xa ≈ re.xa rtol = 1e-8
        @test ra.spread ≈ re.spread rtol = 1e-6
        @test mean_rmse(assimilate(EKF_AUS(m=2, inflation=1.02), exp), exp; skip) < σo / 2
        @test size(assimilate(EKF_AUS(m=1), exp_s).xa) == size(exp_s.xt)
        @test_throws ArgumentError assimilate(EKF_AUS(m=4), exp_s)
        # Lorenz-96：非負のリヤプノフ指数の数（14）より少ない方向では誤差の成長を抑えられない
        m96 = Lorenz96()
        e96 = make_twin(m96; nsteps=600, obs_interval=1, obs=LinearObs(40; σo=0.01), σb0=0.01, rng=Xoshiro(1))
        r8 = assimilate(EKF_AUS(m=8, inflation=1.05), e96)
        r18 = assimilate(EKF_AUS(m=18, inflation=1.05), e96)
        @test mean_rmse(r18, e96; skip=200) < 0.004
        @test mean_rmse(r8, e96; skip=200) > 0.1
    end

    @testset "アトラクタへの射影" begin
        # 平面上の標本なら、射影は平面への正射影になる
        P = vcat(randn(Xoshiro(1), 2, 5000), zeros(1, 5000))
        lib = AttractorLibrary(P; d=2)
        @test project(lib, [0.1, -0.2, 0.5]) ≈ [0.1, -0.2, 0.0] atol = 1e-8
        @test project(AttractorLibrary(P; d=2, strength=0.5), [0.1, -0.2, 0.5]) ≈ [0.1, -0.2, 0.25] atol = 1e-8
        @test project(AttractorLibrary(P; d=2, tol=0.2), [0.1, -0.2, 0.5]) ≈ [0.1, -0.2, 0.2] atol = 1e-8
        @test project(AttractorLibrary(P; d=2, tol=0.6), [0.1, -0.2, 0.5]) == [0.1, -0.2, 0.5]
        @test_throws ArgumentError AttractorLibrary(P; k=2, d=2)
        # 遠く離れた点もアトラクタの近くへ戻る
        L = AttractorLibrary(m; nsamples=5000)
        far = [200.0, -300.0, 500.0]
        @test attractor_distance(L, project(L, far)) < attractor_distance(L, far) / 20
        @test all(isnan, project(L, fill(NaN, 3)))
        @test size(project(L, exp.xt[:, 1:7])) == (3, 7)

        # strength = 0 なら、もとの手法と一致する
        L0 = AttractorLibrary(m; nsamples=1000, strength=0.0)
        Bc = climatology_cov(m)
        for meth in (ThreeDVar(0.02Bc), EKF(inflation=1.02), EKF_AUS(m=2, inflation=1.02), ETKF(m=10, inflation=1.05))
            r0 = assimilate(meth, exp; rng=Xoshiro(2))
            rp = assimilate(ProjectedDA(meth, L0), exp; rng=Xoshiro(2))
            @test rp.xa ≈ r0.xa
            @test rp.method == r0.method * "+proj"
        end
        r = assimilate(ProjectedDA(ThreeDVar(0.02Bc), L), exp)
        @test mean_rmse(r, exp; skip) < σo
        @test_throws ArgumentError assimilate(ProjectedDA(ParticleFilter(n=20), L), exp)

        # 予測：射影すると、標本の範囲から大きく外れない
        X = trajectory(m, spinup_state(m), 1000)
        f = train_forecaster(Analog(), X, m.dt)
        pf = ProjectedForecaster(f, AttractorLibrary(X; tol=1.0))
        P1 = forecast(pf, X[:, 1:200], 3000)
        @test size(P1) == (3, 3001)
        @test all(isfinite, P1)
        @test maximum(attractor_distance(L, P1)) < 10
        @test pf.name == "Analog+proj"
        @test length(forecast_skill(pf, X; nlead=50, nstart=3).valid) == 3
    end

    @testset "オートエンコーダ" begin
        # 誤差逆伝播法の勾配が差分と一致する
        rng = Xoshiro(3)
        enc, dec = DAMethods.MLPCore(rng, (3, 5, 2)), DAMethods.MLPCore(rng, (2, 4, 3))
        A, B, U, T = randn(rng, 2, 3), randn(rng, 3, 2), randn(rng, 3, 6), randn(rng, 3, 6)
        loss() = DAMethods.autoencoder_loss(enc, dec, A, B, U, T)[1]
        _, g = DAMethods.autoencoder_loss(enc, dec, A, B, U, T)
        params = Array{Float64}[enc.W..., enc.b..., dec.W..., dec.b...]
        for (p, gp) in zip(params, g), i in (1, length(p))
            p0, h = p[i], 1e-5
            p[i] = p0 + h; lp = loss()
            p[i] = p0 - h; lm = loss()
            p[i] = p0
            @test gp[i] ≈ (lp - lm) / 2h rtol = 1e-5 atol = 1e-8
        end

        X = trajectory(m, spinup_state(m), 20000)[:, 1:4:end]
        err(ae) = sqrt(mean(abs2, reconstruct(ae, X) .- X))
        pca = train_autoencoder(Autoencoder(latent=2, hidden=()), X)
        ae = train_autoencoder(Autoencoder(latent=2, hidden=(32, 32), iterations=1500), X)
        @test size(encode(ae, X)) == (2, size(X, 2))
        @test decode(ae, encode(ae, X[:, 1])) ≈ reconstruct(ae, X)[:, 1]
        @test err(ae) < err(pca) / 2                    # 曲がったアトラクタは平面（PCA）より良く表せる
        @test_throws ArgumentError train_autoencoder(Autoencoder(latent=4), X)

        # 次元を落とさない PCA は恒等変換なので、ETKF と一致する
        full = train_autoencoder(Autoencoder(latent=3, hidden=()), X)
        @test err(full) < 1e-10
        r_l = assimilate(LatentETKF(full; m=8, inflation=1.05), exp; rng=Xoshiro(5))
        r_e = assimilate(ETKF(m=8, inflation=1.05), exp; rng=Xoshiro(5))
        @test r_l.xa ≈ r_e.xa rtol = 1e-6

        # 低次元の座標の時系列から学習した予測モデルで予報する
        f = train_forecaster(NVAR(p=2, degree=2), encode(full, trajectory(m, spinup_state(m), 5000)), m.dt)
        r_f = assimilate(LatentETKF(full; dynamics=f, m=10, inflation=1.05), exp)
        @test r_f.method == "Latent-ETKF+NVAR"
        @test mean_rmse(r_f, exp; skip) < σo / 3
        @test_throws DimensionMismatch assimilate(LatentETKF(ae; dynamics=f), exp)
    end
end
