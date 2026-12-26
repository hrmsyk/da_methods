# SpeedyWeather.jl + Enzyme の 4D-Var のテスト
# 勾配計算のコンパイルに 10 分以上かかるので、CI では実行しない。手元で確かめるときは：
#   julia -e 'using Pkg; Pkg.activate(temp=true); Pkg.develop(path="."); Pkg.add(["SpeedyWeather", "Enzyme"]); include("test/test_speedy_var4d.jl")'
using DAMethods, SpeedyWeather, Enzyme, LinearAlgebra, Random, Statistics, Test

@testset "SpeedyWeather の 4D-Var" begin
    ext = Base.get_extension(DAMethods, :DAMethodsSpeedyEnzymeExt)
    run = SpeedyRun(NF=Float64)
    advance!(run, 24 * 20)
    bank = [save_state(advance!(run, 24)) for _ in 1:10]
    g = AtmosGrid(run)
    B = SpectralB(bank; scale=0.1)
    spectrum = run.sim.variables.prognostic.vorticity.spectrum
    @test B.l == collect(spectrum.l_indices)

    # 平方根行列とその随伴
    rng = Xoshiro(1)
    n = ext.control_dim(B)
    χ, d = 0.1 .* randn(rng, n), randn(rng, n)
    δ = ext.sqrtB(B, d)
    z = [randn(rng, ComplexF64, size(x)) for x in δ]
    @test sum(real(dot(a, b)) for (a, b) in zip(δ, z)) ≈ dot(d, ext.sqrtB_adjoint(B, z))

    load_state!(run, bank[10])
    exp = make_atmos_twin(run, StationObs(g; stations=thin_stations(g, 1500.0)); ncycles=2)
    xb = (; bank[8]..., time=bank[10].time)
    w = DAMethods.SpeedyWindow(run, exp.obs, exp.yo, xb, B)
    # 窓の中の積分は advance! と一致する
    _, hx = ext.integrate(w, ext.initial_coefs(w, zeros(n)); record=false)
    load_state!(run, xb)
    for c in 1:2
        advance!(run, 6)
        @test maximum(abs, (grid_state(run)[exp.obs.idx] .- hx[c]) ./ exp.obs.σo) < 0.05
    end
    # 勾配と中心差分。物理過程に条件分岐があるので、差分の刻みは小さくする
    J, G = ext.cost_gradient(w, χ)
    @test J ≈ ext.cost(w, χ)
    err = [abs((ext.cost(w, χ .+ ε .* d) - ext.cost(w, χ .- ε .* d)) / 2ε - dot(G, d)) / abs(dot(G, d)) for ε in (1e-6, 1e-7)]
    @test minimum(err) < 1e-3
    # 同化すると、窓の終わりの誤差が背景値からの予報より小さくなる
    r = assimilate(SpeedyFourDVar(B; window=2, maxiter=5), run, xb, exp)
    load_state!(run, xb); advance!(run, 12)
    @test area_rmse(g, r.xa[:, end], exp.xt[:, end], :u) < 0.8 * area_rmse(g, grid_state(run), exp.xt[:, end], :u)
end
