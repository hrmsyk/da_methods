# SpeedyWeather.jl 拡張のテスト（SpeedyWeather.jl のインストールが必要）
using DAMethods, SpeedyWeather, Random, Statistics, Test

# T32 より粗い解像度では、この設定の積分は発散することがあるので、既定の解像度で確かめる
@testset "SpeedyWeather 拡張" begin
    run = SpeedyRun()
    advance!(run, 48)
    g = AtmosGrid(run)
    x = grid_state(run)
    nc = length(g.lon)
    vars = run.sim.variables.grid
    # モデル自身の格子点値と一致
    @test x[state_range(g, :u)] ≈ vec(vars.u.data[:, :, 2]) rtol = 1e-4
    @test x[state_range(g, :T)] ≈ vec(vars.temperature.data[:, :, 2]) rtol = 1e-5
    @test all(950 .< x[state_range(g, :ps)] .< 1050)

    # 状態の取り出しと再開：別に作ったモデルでも続きを再現する
    s = save_state(run)
    other = load_state!(SpeedyRun(), s)
    @test grid_state(other) == x
    advance!(run, 6); advance!(other, 6)
    a, b = grid_state(run), grid_state(other)
    for v in (:u, :v, :T, :q, :ps)
        @test area_rmse(g, a, b, v) < 1e-2 * area_rmse(g, a, x, v)
    end

    # 格子点での修正量を加えると、狙った状態になる
    load_state!(other, s)
    add_increment!(other, a .- x)
    c = grid_state(other)
    for v in (:u, :v, :T, :q, :ps)
        @test area_rmse(g, c, a, v) < 1e-2 * area_rmse(g, a, x, v)
    end

    # 短い同化実験：同化ありの誤差は同化なしより小さい
    bank = [save_state(advance!(run, 48)) for _ in 1:9]
    t0 = bank[9].time
    truth = load_state!(other, bank[9])
    members = [SpeedyRun() for _ in 1:8]
    reset!() = foreach((r, st) -> load_state!(r, (; st..., time=t0)), members, bank[1:8])
    exp = make_atmos_twin(truth, StationObs(g; stations=thin_stations(g, 1500.0)); ncycles=4)
    reset!(); free = assimilate(nothing, members, exp)
    reset!(); da = assimilate(SphereLETKF(loc_h=1500.0, inflation=1.05), members, exp)
    for v in (:u, :v, :T, :ps)
        @test mean(da.rmse_a[v][:, end]) < 0.8 * mean(free.rmse_a[v][:, end])
    end
end
