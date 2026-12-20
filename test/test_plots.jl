# Plots 拡張（作図関数）のテスト。CI では別ジョブで Plots を追加して実行する。
using DAMethods, Plots, Random, Test
ENV["GKSwstype"] = "100"   # 画面なしで描画

@testset "作図関数（Plots 拡張）" begin
    m = Lorenz63()
    exp = make_twin(m; nsteps=300, obs_interval=8, obs=LinearObs(3; idx=[1, 3], σo=1.0))
    res = compare(exp, [FreeRun(), ThreeDVar(0.05climatology_cov(m; nsamples=500)), ETKF(m=10, inflation=1.05)])
    dir = mktempdir()
    for (name, p) in ("ts" => plot_timeseries(exp, res; tspan=(0, 2)),
                      "err" => plot_error(exp, res; window=5, logscale=true),
                      "phase" => plot_phase(exp, res),
                      "sum" => plot_summary(exp, res; skip=100),
                      "dash" => plot_dashboard(exp, res; skip=100))
        @test p isa Plots.Plot
        f = joinpath(dir, name * ".png")
        savefig(p, f)
        @test filesize(f) > 1000
    end
    e96 = make_twin(Lorenz96(n=20); nsteps=100, obs_interval=1, obs=LinearObs(20; σo=1.0))
    r96 = assimilate(LETKF(m=10, inflation=1.05, loc_radius=3.0), e96)
    for kind in (:truth, :estimate, :error)
        @test plot_hovmoller(e96, r96; kind) isa Plots.Plot
    end
    @test_throws ArgumentError plot_hovmoller(e96, r96; kind=:foo)
    @test plot_dashboard(e96, [r96]) isa Plots.Plot
    @test method_color("ETKF") == method_color("ETKF")
    set_plot_language(:ja); @test plot_error(exp, res) isa Plots.Plot
    set_plot_language(:en)
    @test_throws ArgumentError set_plot_language(:fr)
end
