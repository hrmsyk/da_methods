# 同化手法のテスト

@testset "同化手法" begin
    m = Lorenz63()
    obs = LinearObs(3; σo=sqrt(2.0))
    exp = make_twin(m; nsteps=2000, obs_interval=8, obs, rng=Xoshiro(0))
    Bc = climatology_cov(m; nsamples=2000)
    σo = sqrt(2.0)
    skip = 300
    free = mean_rmse(assimilate(FreeRun(), exp), exp; skip)

    @testset "3D-Var" begin
        r = assimilate(ThreeDVar(0.05Bc), exp)
        @test mean_rmse(r, exp; skip) < σo
        @test mean_rmse(r, exp; skip) < free / 5
        # 閉じた形と L-BFGS による最小化は同じ解を与える
        exp_s = make_twin(m; nsteps=200, obs_interval=8, obs, rng=Xoshiro(3))
        ra = assimilate(ThreeDVar(0.05Bc), exp_s)
        ro = assimilate(ThreeDVar(0.05Bc; solver=:optim), exp_s)
        @test ra.xa ≈ ro.xa rtol = 1e-6
    end

    @testset "4D-Var" begin
        # 勾配：手書き随伴 = ForwardDiff = 差分
        win = Var4DWindow(m, obs, 32, [8, 16, 24, 32], exp.yo[:, 1:4], exp.xb0, inv(0.05Bc), inv(obs.R))
        x = exp.xb0 .+ 0.3
        g_adj = var4d_gradient(win, x, :adjoint)
        g_fd = var4d_gradient(win, x, :forwarddiff)
        @test g_adj ≈ g_fd rtol = 1e-8
        h = 1e-6
        g_num = [(var4d_cost(win, x + h * e) - var4d_cost(win, x - h * e)) / 2h
                 for e in eachcol(Matrix(1.0I, 3, 3))]
        @test g_adj ≈ g_num rtol = 1e-5
        @test_throws ErrorException var4d_gradient(win, x, :zygote)  # 拡張を読み込んでいないとき

        r = assimilate(FourDVar(0.05Bc; window=4), exp)
        @test mean_rmse(r, exp; skip) < σo / 2
        r_fd = assimilate(FourDVar(0.05Bc; window=4, gradient=:forwarddiff), exp)
        @test mean_rmse(r_fd, exp; skip) ≈ mean_rmse(r, exp; skip) rtol = 1e-2
    end

    @testset "EKF" begin
        r = assimilate(EKF(inflation=1.01), exp)
        @test mean_rmse(r, exp; skip) < σo / 2
        @test length(r.spread) == exp.nsteps + 1
        # 手書き接線形と自動微分の接線形で同じ結果
        exp_s = make_twin(m; nsteps=200, obs_interval=8, obs, rng=Xoshiro(3))
        r1 = assimilate(EKF(inflation=1.01), exp_s)
        r2 = assimilate(EKF(inflation=1.01, jac=:autodiff), exp_s)
        @test r1.xa ≈ r2.xa rtol = 1e-8
    end

    @testset "EnKF" begin
        for meth in (EnKF_PO(m=10, inflation=1.05), ETKF(m=10, inflation=1.05), LETKF(m=10, inflation=1.05))
            r = assimilate(meth, exp)
            @test mean_rmse(r, exp; skip) < σo / 2
            # スプレッドが誤差と同程度（極端に過小・過大でない）
            ratio = mean(r.spread[skip+1:end]) / mean_rmse(r, exp; skip)
            @test 0.5 < ratio < 2
        end
        # 局所化半径 ∞ の LETKF は ETKF と一致（同じ乱数で初期アンサンブルを作る）
        r_e = assimilate(ETKF(m=8, inflation=1.05), exp; rng=Xoshiro(5))
        r_l = assimilate(LETKF(m=8, inflation=1.05, loc_radius=Inf), exp; rng=Xoshiro(5))
        @test r_e.xa ≈ r_l.xa rtol = 1e-8
        # ETKF の解析は線形カルマンフィルタの解析平均・共分散と一致
        E = randn(Xoshiro(1), 3, 20) .+ [1.0, 2.0, 3.0]
        st = DAMethods.EnsembleState(copy(E))
        y = [0.5, 1.0, 1.5]
        DAMethods.analysis!(st, ETKF(m=20), obs, y, Xoshiro(2))
        Pf = cov(E; dims=2)
        K = Pf * obs.H' / (obs.H * Pf * obs.H' + obs.R)
        xf = vec(mean(E; dims=2))
        @test vec(mean(st.E; dims=2)) ≈ xf + K * (y - obs.H * xf)
        @test cov(st.E; dims=2) ≈ (I - K * obs.H) * Pf
        # Gaspari–Cohn 関数
        @test gaspari_cohn(0.0) == 1
        @test gaspari_cohn(2.0) == 0
        @test 0 < gaspari_cohn(1.0) < 1
    end

    @testset "粒子フィルタ" begin
        r = assimilate(ParticleFilter(n=200), exp)
        @test mean_rmse(r, exp; skip) < σo / 2
        w = [0.1, 0.2, 0.3, 0.4]
        idx = DAMethods.systematic_resample(w, Xoshiro(0))
        @test length(idx) == 4
        @test all(1 .<= idx .<= 4)
        @test issorted(idx)
        @test DAMethods.effective_sample_size(fill(0.25, 4)) ≈ 4
    end

    @testset "IEnKF" begin
        r = assimilate(IEnKF(m=10, inflation=1.02), exp)
        @test mean_rmse(r, exp; skip) < σo / 3
        # 非線形性を取り込むので、同じ設定の ETKF より誤差が小さい
        re = assimilate(ETKF(m=10, inflation=1.02), exp)
        @test mean_rmse(r, exp; skip) < mean_rmse(re, exp; skip)
    end

    @testset "EnKF-N" begin
        r = assimilate(EnKF_N(m=10), exp)
        @test mean_rmse(r, exp; skip) < σo / 3
        # 重みはコスト関数の停留点
        Yb = randn(Xoshiro(5), 3, 10); d = randn(Xoshiro(6), 3); Rinv = Matrix(0.5I, 3, 3)
        wa, Wa = DAMethods.enkfn_weights(Yb, d, Rinv, 10)
        εm = 1 + 1 / 10
        g = Yb' * Rinv * (Yb * wa - d) + 10 / (εm + dot(wa, wa)) * wa
        @test norm(g) < 1e-6
        @test Wa ≈ Wa'
    end

    @testset "ハイブリッド EnVar" begin
        r = assimilate(HybridEnVar(0.01Bc; β=0.5, m=10, inflation=1.02), exp)
        @test mean_rmse(r, exp; skip) < σo / 2
        # β = 1（アンサンブル共分散だけ）、局所化なしなら ETKF と一致する
        exp_s = make_twin(m; nsteps=200, obs_interval=8, obs, rng=Xoshiro(3))
        rh = assimilate(HybridEnVar(0.01Bc; β=1.0, m=10, inflation=1.02), exp_s; rng=Xoshiro(2))
        re = assimilate(ETKF(m=10, inflation=1.02), exp_s; rng=Xoshiro(2))
        @test rh.xa ≈ re.xa rtol = 1e-8
    end

    @testset "局所粒子フィルタ" begin
        r = assimilate(LocalParticleFilter(n=100, jitter=0.1), exp)
        @test mean_rmse(r, exp; skip) < σo / 2
        # 局所化しなければ、毎回リサンプリングする SIR 粒子フィルタと一致する
        exp_s = make_twin(m; nsteps=200, obs_interval=8, obs, rng=Xoshiro(3))
        rl = assimilate(LocalParticleFilter(n=50, jitter=0.1), exp_s; rng=Xoshiro(2))
        rp = assimilate(ParticleFilter(n=50, jitter=0.1, resample_threshold=1.01), exp_s; rng=Xoshiro(2))
        @test rl.xa ≈ rp.xa rtol = 1e-8
    end

    @testset "局所化した新手法（Lorenz-96）" begin
        m96 = Lorenz96()
        e96 = make_twin(m96; nsteps=300, obs_interval=1, obs=LinearObs(40; σo=1.0), rng=Xoshiro(1))
        r_n = assimilate(EnKF_N(m=10, loc_radius=4.0), e96)
        r_l = assimilate(LocalParticleFilter(n=100, jitter=0.2, loc_radius=2.0), e96)
        r_p = assimilate(ParticleFilter(n=100, jitter=0.1), e96)
        @test mean_rmse(r_n, e96; skip=100) < 0.5
        @test mean_rmse(r_l, e96; skip=100) < 0.7
        @test mean_rmse(r_l, e96; skip=100) < mean_rmse(r_p, e96; skip=100) / 3
    end
end
