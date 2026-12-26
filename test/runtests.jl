using DAMethods
using LinearAlgebra
using Random
using Statistics
using Test

const m = Lorenz63()
const x0 = forecast(m, [1.0, 3.0, 5.0], 500)   # アトラクタ上の点

@testset "DAMethods" begin

    @testset "Lorenz-63 モデル" begin
        # OrdinaryDiffEq の RK4 と手書き RK4 の一致
        @test forecast(m, x0, 1) ≈ Vector(step_rk4(m, x0)) atol = 1e-13
        x = copy(x0)
        for _ in 1:100
            x = Vector(step_rk4(m, x))
        end
        @test forecast(m, x0, 100) ≈ x rtol = 1e-10
        # trajectory の最後の列は forecast と一致
        X = trajectory(m, x0, 50)
        @test size(X) == (3, 51)
        @test X[:, 1] == x0
        @test X[:, end] ≈ forecast(m, x0, 50) rtol = 1e-12
        # 適応ステップのソルバーでも短時間なら RK4 とほぼ一致
        @test forecast(m, x0, 50; alg=Tsit5(), abstol=1e-10, reltol=1e-10) ≈ forecast(m, x0, 50) rtol = 1e-6
        # 発散して積分が打ち切られた場合は NaN を返す
        @test all(isnan, forecast(m, [1e8, 1e8, 1e8], 100))
        Xd = trajectory(m, [1e8, 1e8, 1e8], 100)
        @test size(Xd) == (3, 101) && all(isnan, Xd[:, end])
        # 解析ヤコビアンと ForwardDiff の一致
        J_ad = DAMethods.ForwardDiff.jacobian(x -> Vector(tendency(x, (m.σ, m.ρ, m.β))), x0)
        @test Matrix(jacobian(m, x0)) ≈ J_ad
    end

    @testset "接線形・随伴・自動微分" begin
        rng = Xoshiro(42)
        for n in (1, 10, 50)
            # 手書き接線形 vs ForwardDiff（OrdinaryDiffEq を通した微分）
            M_tl = tl_matrix(m, x0, n)
            M_fd = autodiff_matrix(m, x0, n)
            @test M_tl ≈ M_fd rtol = 1e-10

            # 随伴テスト <M dx, λ> = <dx, Mᵀ λ>
            dx, λ = randn(rng, 3), randn(rng, 3)
            lhs = dot(tl_forecast(m, x0, dx, n), λ)
            rhs = dot(dx, adj_forecast(m, x0, λ, n))
            @test lhs ≈ rhs rtol = 1e-12
        end

        # 接線形の妥当性：非線形差分との比 → 1（摂動を小さくするほど）
        dx = randn(rng, 3)
        n = 20
        ratios = map((1e-2, 1e-4, 1e-6)) do α
            norm(forecast(m, x0 + α * dx, n) - forecast(m, x0, n)) / norm(tl_forecast(m, x0, α * dx, n))
        end
        @test abs(ratios[end] - 1) < 1e-5
        @test abs(ratios[end] - 1) < abs(ratios[1] - 1)
    end

    @testset "双子実験の枠組み" begin
        obs = LinearObs(3; idx=1:3, σo=1.0)
        exp = make_twin(m; nsteps=400, obs_interval=8, obs, rng=Xoshiro(0))
        @test size(exp.xt) == (3, 401)
        @test exp.obs_steps == collect(8:8:400)
        @test size(exp.yo) == (3, 50)
        # 観測誤差の標本標準偏差が σo に近い
        innov = exp.yo .- exp.xt[:, exp.obs_steps .+ 1]
        @test 0.7 < std(vec(innov)) < 1.3
        # 部分観測
        obs_x = LinearObs(3; idx=[1], σo=2.0)
        @test obs_dim(obs_x) == 1
        @test obs_x.R == fill(4.0, 1, 1)

        # FreeRun は軌道を返し、カオスのため誤差が増大する
        res = assimilate(FreeRun(), exp)
        @test size(res.xa) == size(exp.xt)
        r = rmse(res.xa, exp.xt)
        @test r[1] ≈ rmse(exp.xb0, exp.xt[:, 1])
        @test mean(r[end-50:end]) > r[1]
    end

    @testset "評価指標" begin
        @test rmse([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 0
        @test rmse([1.0, 1.0], [0.0, 0.0]) ≈ 1
        E = [1.0 3.0; 2.0 2.0; 0.0 0.0]
        @test ensemble_spread(E) ≈ sqrt(mean([2.0, 0.0, 0.0]))
    end
end
include("test_methods.jl")
include("test_models.jl")
include("test_forecast.jl")
include("test_extended.jl")
include("test_attractor.jl")
include("test_bands.jl")
include("test_atmosphere.jl")
