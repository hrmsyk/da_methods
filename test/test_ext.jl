# SciMLSensitivity 拡張のテスト（依存が重いので Pkg.test には含めず、CI の別ジョブで実行する）
#   julia -e 'using Pkg; Pkg.activate(temp=true); Pkg.develop(path="."); Pkg.add(["SciMLSensitivity", "Zygote"]); include("test/test_ext.jl")'
using DAMethods, SciMLSensitivity, Zygote
using LinearAlgebra, Random, Test

@testset "4D-Var 勾配（SciMLSensitivity + Zygote）" begin
    m = Lorenz63()
    obs = LinearObs(3; σo=sqrt(2.0))
    exp = make_twin(m; nsteps=400, obs_interval=8, obs, rng=Xoshiro(0))
    Bc = climatology_cov(m; nsamples=2000)
    win = Var4DWindow(m, obs, 32, [8, 16, 24, 32], exp.yo[:, 1:4], exp.xb0, inv(0.05Bc), inv(obs.R))
    x = exp.xb0 .+ 0.3
    # 連続随伴なので離散随伴（手書き）とは離散化誤差の分だけ異なる
    @test var4d_gradient(win, x, :zygote) ≈ var4d_gradient(win, x, :adjoint) rtol = 1e-4
    r_z = assimilate(FourDVar(0.05Bc; window=4, gradient=:zygote), exp)
    r_a = assimilate(FourDVar(0.05Bc; window=4, gradient=:adjoint), exp)
    @test mean_rmse(r_z, exp; skip=100) ≈ mean_rmse(r_a, exp; skip=100) rtol = 1e-3
end
