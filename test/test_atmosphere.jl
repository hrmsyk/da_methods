# 球面上の LETKF と大気モデルの同化サイクル（SpeedyWeather.jl は使わない）
using DAMethods, LinearAlgebra, Random, Statistics, Test

# 確認用の小さなモデル：平均へ緩和しながら東へ流れるだけのもの
mutable struct ToyAtmos
    grid::AtmosGrid
    x::Vector{Float64}
end
DAMethods.AtmosGrid(r::ToyAtmos) = r.grid
DAMethods.grid_state!(x, r::ToyAtmos) = (x .= r.x)
DAMethods.add_increment!(r::ToyAtmos, dx) = (r.x .+= dx; r)
DAMethods.advance!(r::ToyAtmos, hours) = (r.x .= circshift(reshape(r.x, 12, :), (1, 0))[:]; r)

@testset "球面上の LETKF" begin
    lons, lats = 0:30:330, -75:30:75
    g = AtmosGrid(repeat(collect(lons), length(lats)), repeat(collect(lats); inner=length(lons)), [0.2, 0.5, 0.9])
    nc = length(g.lon)
    nx = nc * 13
    @test DAMethods.state_dim(g) == nx
    @test vcat((collect(state_range(g, v)) for v in (:u, :v, :T, :q, :ps))...) == 1:nx
    @test state_range(g, :v, 2) == (nc * 4 + 1):(nc * 5)
    @test_throws ArgumentError state_range(g, :w)

    @test great_circle(0, 0, 180, 0) ≈ 6371π
    @test great_circle(10, 90, 200, 0) ≈ 6371π / 2
    @test great_circle(350, 0, 10, 0) ≈ great_circle(0, 0, 20, 0)

    st = thin_stations(g, 4000.0)
    @test all(great_circle(g.lon[i], g.lat[i], g.lon[j], g.lat[j]) >= 4000 for i in st for j in st if i != j)
    @test all(any(great_circle(g.lon[i], g.lat[i], g.lon[j], g.lat[j]) < 4000 for j in st) for i in 1:nc)

    rng = Xoshiro(3)
    E = randn(rng, nx, 8)
    obs = StationObs(g; stations=st, σ=(u=0.7, v=0.7, T=0.7, q=0.7, ps=0.7))
    @test DAMethods.obs_dim(obs) == length(st) * (3 * 3 + 2 + 1)
    y = observe(obs, randn(rng, nx), rng)

    # 局所化なしなら ETKF と一致
    Es = DAMethods.analysis!(copy(E), SphereLETKF(loc_h=Inf, loc_v=Inf, inflation=1.1), g, obs, y)
    ref = DAMethods.EnsembleState(copy(E))
    DAMethods.analysis!(ref, ETKF(m=8, inflation=1.1), LinearObs(nx; idx=obs.idx, σo=0.7), y, rng)
    @test Es ≈ ref.E
    # 半径が十分大きければ、局所化ありの計算も同じ値に近づく
    @test DAMethods.analysis!(copy(E), SphereLETKF(loc_h=1e8, loc_v=1e5, inflation=1.1), g, obs, y) ≈ ref.E rtol = 1e-4

    # 1 点だけの観測は、局所化半径の 2 倍より遠くに影響しない
    one = StationObs(g; stations=[30])
    Ea = DAMethods.analysis!(copy(E), SphereLETKF(loc_h=2500.0, loc_v=0.3), g, one, observe(one, zeros(nx), rng))
    far = [great_circle(g.lon[i], g.lat[i], g.lon[30], g.lat[30]) >= 5000 for i in 1:nc]
    for v in (:u, :v, :T, :q), k in 1:3
        r = state_range(g, v, k)
        @test Ea[r[far], :] ≈ E[r[far], :]
    end
    @test !(Ea[state_range(g, :u, 2)[30], :] ≈ E[state_range(g, :u, 2)[30], :])

    # RTPS：α = 1 なら解析後のスプレッドは予報時と同じ
    Er = DAMethods.analysis!(copy(E), SphereLETKF(loc_h=3000.0, rtps=1.0), g, obs, y)
    @test std(Er; dims=2) ≈ std(E; dims=2)

    # 同化サイクル
    truth = ToyAtmos(g, randn(rng, nx))
    exp = make_atmos_twin(truth, StationObs(g; stations=1:3:nc, σ=(u=0.3, v=0.3, T=0.3, q=0.3, ps=0.3)); ncycles=15, rng)
    x0 = [randn(rng, nx) for _ in 1:20]
    members() = [ToyAtmos(g, copy(x)) for x in x0]
    free = assimilate(nothing, members(), exp)
    da = assimilate(SphereLETKF(loc_h=2000.0, loc_v=0.4, inflation=1.02), members(), exp; save_mean=true)
    @test free.rmse_a == free.rmse_f
    @test free.rmse_a[:u][:, 1] == da.rmse_a[:u][:, 1]
    @test all(da.rmse_a[v][k, end] < 0.5 * free.rmse_a[v][k, end] for v in (:u, :v, :T) for k in 1:3)
    @test area_rmse(g, da.mean[:, end], exp.xt[:, end], :T, 2) ≈ da.rmse_a[:T][2, end] rtol = 1e-4
end
