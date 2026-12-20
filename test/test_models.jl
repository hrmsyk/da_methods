# Lorenz-96 と 2 スケール Lorenz-96、モデル誤差のある双子実験、比較用の補助関数のテスト

@testset "Lorenz-96 系のモデル" begin
    rng = Xoshiro(7)

    @testset "Lorenz-96" begin
        m96 = Lorenz96(n=40, F=8.0)
        x = spinup_state(m96; spinup=500)
        @test length(x) == 40
        @test forecast(m96, x, 1) ≈ Vector(step_rk4(m96, x)) atol = 1e-12
        # 平衡点 x = F は定常
        @test l96_tendency(fill(8.0, 40), (8.0,)) ≈ zeros(40) atol = 1e-12
        # 解析ヤコビアンと ForwardDiff
        J_ad = DAMethods.ForwardDiff.jacobian(u -> l96_tendency(u, (8.0,)), x)
        @test jacobian(m96, x) ≈ J_ad
        # 接線形 = 自動微分、随伴テスト
        @test tl_matrix(m96, x, 5) ≈ autodiff_matrix(m96, x, 5) rtol = 1e-10
        dx, λ = randn(rng, 40), randn(rng, 40)
        @test dot(tl_forecast(m96, x, dx, 10), λ) ≈ dot(dx, adj_forecast(m96, x, λ, 10)) rtol = 1e-12
        @test model_name(m96) == "Lorenz-96"
        @test length(var_names(m96)) == 40
    end

    @testset "2 スケール Lorenz-96" begin
        m2 = Lorenz96TwoScale(K=4, J=8)
        n = state_dim(m2)
        @test n == 4 + 32
        u = spinup_state(m2; spinup=400)
        J_ad = DAMethods.ForwardDiff.jacobian(v -> l96_2scale_tendency(v, DAMethods.params(m2)), u)
        @test jacobian(m2, u) ≈ J_ad
        @test tl_matrix(m2, u, 3) ≈ autodiff_matrix(m2, u, 3) rtol = 1e-9
        dx, λ = randn(rng, n), randn(rng, n)
        @test dot(tl_forecast(m2, u, dx, 5), λ) ≈ dot(dx, adj_forecast(m2, u, λ, 5)) rtol = 1e-10
        @test slow_vars(m2, u) == u[1:4]
        @test var_names(m2)[1] == "X1" && var_names(m2)[5] == "Y1,1"
        # 結合 h = 0 なら X は 1 スケール L96 と同じ時間発展
        m0 = Lorenz96TwoScale(K=8, J=4, h=0.0, F=8.0, dt=0.01)
        u0 = spinup_state(m0; spinup=100)
        @test slow_vars(m0, forecast(m0, u0, 50)) ≈ forecast(Lorenz96(n=8, F=8.0, dt=0.01), u0[1:8], 50) rtol = 1e-10
    end

    @testset "モデル誤差のある双子実験（2 スケール → L96）" begin
        truth = Lorenz96TwoScale(K=8, J=16, F=20.0, dt=0.005)
        model = Lorenz96(n=8, F=20.0, dt=0.05)
        exp = make_twin(model; truth_model=truth, nsteps=200, obs_interval=1,
                        obs=LinearObs(8; σo=1.0), spinup=100, rng=Xoshiro(0))
        @test size(exp.xt) == (8, 201)
        @test size(exp.xt_full) == (8 + 8 * 16, 201)
        @test exp.xt == exp.xt_full[1:8, :]
        @test exp.truth_model === truth
        # 予報モデルの時間刻みを割り切らない真値モデルはエラー
        @test_throws ArgumentError make_twin(model; truth_model=Lorenz96TwoScale(K=8, J=16, dt=0.03), nsteps=10)
        # 同化すると FreeRun より良くなる
        free = mean_rmse(assimilate(FreeRun(), exp), exp; skip=50)
        r = assimilate(ETKF(m=20, inflation=2.0), exp)   # モデル誤差があるので大きめのインフレーション
        @test mean_rmse(r, exp; skip=50) < free / 2
        @test mean_rmse(r, exp; skip=50) < 1.0
    end

    @testset "発散したときの扱い" begin
        m63 = Lorenz63()
        xbad = [1e8, 1e8, 1e8]
        X = trajectory(m63, xbad, 50)
        @test size(X) == (3, 51)
        @test any(isnan, X)
        @test all(isnan, forecast(m63, xbad, 50))
        exp = make_twin(m63; nsteps=40, obs_interval=8, rng=Xoshiro(0))
        win = Var4DWindow(m63, exp.obs, 40, exp.obs_steps, exp.yo, exp.xb0, Matrix(1.0I, 3, 3), Matrix(1.0I, 3, 3))
        @test var4d_cost(win, xbad) == Inf
    end

    @testset "L96 での同化と比較の補助関数" begin
        m96 = Lorenz96(n=40, F=8.0)
        exp = make_twin(m96; nsteps=300, obs_interval=1, obs=LinearObs(40; σo=1.0), rng=Xoshiro(0))
        res = compare(exp, [FreeRun(), LETKF(m=10, inflation=1.05, loc_radius=4.0), EKF(inflation=1.05)])
        @test [r.method for r in res] == ["FreeRun", "LETKF", "EKF"]
        tab = summary_table(exp, res; skip=100)
        @test tab[2].rmse < 0.5 && tab[3].rmse < 0.5
        @test tab[1].rmse > 2
        @test isnan(tab[1].spread) && isfinite(tab[2].spread)
        @test observed_vars(exp) == 1:40
        @test model_times(exp)[end] ≈ 300 * 0.05
        @test obs_times(exp) ≈ exp.obs_steps .* 0.05
        @test_throws MethodError plot_timeseries(exp, res)   # Plots を読み込んでいないとき
    end
end
