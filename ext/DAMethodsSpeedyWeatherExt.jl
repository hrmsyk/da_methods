# SpeedyWeather.jl との接続（`using DAMethods, SpeedyWeather` で読み込まれる）
module DAMethodsSpeedyWeatherExt

using DAMethods, SpeedyWeather
import DAMethods: SpeedyRun, AtmosGrid, save_state, load_state!, advance!, grid_state!, add_increment!
const SW = SpeedyWeather
const ST = SW.SpeedyTransforms

const PROGNOSTIC = (:vorticity, :divergence, :temperature, :humidity, :pressure)

function SpeedyRun(; truncation::Integer=32, nlayers::Integer=8, temperature_equator=302,
                   temperature_poles=253, NF::Type{<:AbstractFloat}=Float32)
    sg = SpectralGrid(; NF, truncation, nlayers)
    # 陸のない設定でも陸面の変数は参照されるので、値を持つ（重み 0 の）陸面を置く
    land = DryLandModel(sg; temperature=ConstantLandTemperature(sg; mask=false))
    surface_humidity_flux = SurfaceHumidityFlux(sg; land=PrescribedLandHumidityFlux())
    model = PrimitiveWetModel(sg;
        orography=NoOrography(sg), land_sea_mask=AquaPlanetMask(sg),
        ocean=AquaPlanet(sg; temperature_equator, temperature_poles), sea_ice=nothing,
        land, surface_humidity_flux, albedo=GlobalConstantAlbedo(sg),
        diagnostics=NamedTuple(), feedback=Feedback(verbose=false))
    return SpeedyRun(model)
end

function SpeedyRun(model::SW.PrimitiveWet)
    sim = initialize!(model)
    run = SpeedyRun{typeof(sim)}(sim)
    return load_state!(run, save_state(run; step=1))     # 初期値は 1 番目の時間準位だけに入っている
end

function AtmosGrid(run::SpeedyRun)
    geo = run.sim.model.geometry
    return AtmosGrid(Vector{Float64}(geo.londs), Vector{Float64}(geo.latds), Vector{Float64}(geo.σ_levels_full))
end

# 蛙跳び法は 2 つの時間準位を持つ。2 番目が現在、1 番目が 1 つ前
coefficients(run, name, step) =
    (d = getfield(run.sim.variables.prognostic, name).data; selectdim(d, ndims(d), step))

save_state(run::SpeedyRun; step=2) = (; time=run.sim.variables.prognostic.clock.time,
    coefs=map(k -> Array(coefficients(run, k, step)), PROGNOSTIC))

function load_state!(run::SpeedyRun, state)
    for (k, c) in zip(PROGNOSTIC, state.coefs), step in 1:2
        coefficients(run, k, step) .= c
    end
    clock = run.sim.variables.prognostic.clock
    clock.time = clock.start = clock.rotation_time = clock.orbit_time = state.time
    return run
end

function advance!(run::SpeedyRun, hours::Integer)
    # run! は 1 番目の時間準位から始めるので、現在の状態をそこへ移しておく
    foreach(k -> (coefficients(run, k, 1) .= coefficients(run, k, 2)), PROGNOSTIC)
    run!(run.sim, period=Hour(hours))
    run.sim.model.feedback.nans_detected && error("SpeedyWeather の積分が発散しました")
    return run
end

current(run, name) = get_step(getfield(run.sim.variables.prognostic, name), 2)

function grid_state!(x::AbstractVector, run::SpeedyRun)
    S = run.sim.model.spectral_transform
    vor, div = current(run, :vorticity), current(run, :divergence)
    U, V = zero(vor), zero(vor)
    ST.UV_from_vordiv!(U, V, vor, div, S; radius=run.sim.model.planet.radius)
    n = 0
    put!(field) = (d = field.data; x[(n + 1):(n + length(d))] .= vec(d); n += length(d))
    put!(ST.transform(U, S; unscale_coslat=true))
    put!(ST.transform(V, S; unscale_coslat=true))
    put!(ST.transform(current(run, :temperature), S))
    q = ST.transform(current(run, :humidity), S)
    q.data .= max.(q.data, 0)                                # 打ち切りで生じる負の比湿は、モデル内部と同じく 0 にする
    put!(q)
    put!(ST.transform(current(run, :pressure), S))
    ps = view(x, (n - length(run.sim.model.geometry.latds) + 1):n)
    ps .= exp.(ps) ./ 100                                    # ln(Pa) → hPa
    return x
end

function add_increment!(run::SpeedyRun, dx::AbstractVector)
    model = run.sim.model
    S, geo, sg = model.spectral_transform, model.geometry, model.spectral_grid
    nc, nl, NF = length(geo.latds), sg.nlayers, sg.NF
    ps = exp.(ST.transform(current(run, :pressure), S).data) ./ 100
    field(i) = (f = zeros(NF, sg.grid, nl); f.data .= reshape(view(dx, ((i - 1) * nc * nl + 1):(i * nc * nl)), nc, nl); f)
    SW.set_vordiv!(current(run, :vorticity), current(run, :divergence), field(1), field(2), geo, S; add=true)
    current(run, :temperature) .+= ST.transform(field(3), S)
    current(run, :humidity) .+= ST.transform(field(4), S)
    dlnps = zeros(NF, sg.grid)
    dlnps.data .= log1p.(view(dx, (4nc * nl + 1):(4nc * nl + nc)) ./ ps)
    current(run, :pressure) .+= ST.transform(dlnps, S)
    return run
end

end
