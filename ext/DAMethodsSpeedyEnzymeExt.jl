# SpeedyWeather.jl を Enzyme で微分する 4D-Var（`using DAMethods, SpeedyWeather, Enzyme` で読み込まれる）
#
# 1 ステップの逆モード微分は最初の呼び出し時のコンパイルに 10 分以上かかるが、2 回目からは順計算の 15 倍ほどで済む。
module DAMethodsSpeedyEnzymeExt

using DAMethods, SpeedyWeather, Enzyme, LinearAlgebra, Statistics
import DAMethods: SpeedyFourDVar, SpectralB, SpeedyWindow, SpeedyRun, AtmosTwin, StationObs,
                  cost_gradient, save_state, load_state!, advance!, grid_state, state_range
const SW = SpeedyWeather
const Optim = DAMethods.Optim
using DAMethods.Optim.LineSearches: BackTracking

const PROGNOSTIC = (:vorticity, :divergence, :temperature, :humidity, :pressure)
const GRID = (:u, :v, :temperature, :humidity)          # AtmosGrid の u, v, T, q の順

level(a, step) = selectdim(a, ndims(a), step)
coefs(v, k, step) = level(getfield(v.prognostic, k).data, step)
gridvals(v, k) = level(getfield(v.grid, k).data, 2)

# ---- モデルの 1 ステップと、その逆モード微分 ----

model_step!(new, old, model) = (copy!(new, old); SW.time_step!(new, model.time_stepping, model); nothing)
# 積分の始まり：スペクトル係数から格子点値を作る（2 つの時間準位に同じ値を入れる）
start_step!(new, old, model) = (copy!(new, old); SW.transform!(new, model; initialize=true); nothing)

"""`f!(new, old, model)` の逆モード微分。`dnew` を渡すと `old` についての勾配を返す。"""
function pullback(f!::F, dnew, old, model) where {F}
    dold = Enzyme.make_zero(old)
    Enzyme.autodiff(set_runtime_activity(Reverse), f!, Const,
                    Duplicated(deepcopy(old), dnew), Duplicated(deepcopy(old), dold), Const(model))
    return dold
end

# ---- 背景誤差共分散 ----

function SpectralB(states::AbstractVector; scale::Real=1.0)
    n, nl = size(states[1].coefs[1])
    # 三角切断の係数は東西波数 m ごとに l = m, m+1, … の順に並ぶ
    lmax = round(Int, (sqrt(8n + 1) - 1) / 2)
    if lmax * (lmax + 1) ÷ 2 == n              # 正方の三角行列
        l = [l for m in 1:lmax for l in m:lmax]
        m0 = [m == 1 for m in 1:lmax for l in m:lmax]
    else                                       # 1 行多い三角行列（SpeedyWeather の既定）
        mmax = findfirst(M -> M * (M + 3) ÷ 2 == n, 1:n)
        l = [l for m in 1:mmax for l in m:(mmax + 1)]
        m0 = [m == 1 for m in 1:mmax for l in m:(mmax + 1)]
    end
    L = map(1:length(states[1].coefs)) do k
        X = [ComplexF64.(reshape(s.coefs[k], n, :)) for s in states]
        Xm = mean(X)
        map(1:maximum(l)) do ll
            i = findall(==(ll), l)
            C = sum(real.((x[i, :] .- Xm[i, :])' * (x[i, :] .- Xm[i, :])) for x in X) ./ ((length(X) - 1) * length(i))
            e = eigen(Symmetric(C))
            Matrix(e.vectors * Diagonal(sqrt.(scale .* max.(e.values, 0))) * e.vectors')
        end
    end
    return SpectralB(L, l, m0)
end

nlev(B, k) = size(B.L[k][1], 1)
control_dim(B::SpectralB) = 2length(B.l) * sum(k -> nlev(B, k), eachindex(B.L))

"""χ → B^{1/2} χ（変数ごとの複素係数の行列）。東西波数 0 の虚部は使わない。"""
function sqrtB(B::SpectralB, χ)
    n, o = length(B.l), 0
    return map(eachindex(B.L)) do k
        nl = nlev(B, k)
        a = reshape(view(χ, (o + 1):(o + n * nl)), n, nl); o += n * nl
        b = reshape(view(χ, (o + 1):(o + n * nl)), n, nl); o += n * nl
        c = [B.m0[i] ? complex(a[i, j]) : complex(a[i, j], b[i, j]) / sqrt(2) for i in 1:n, j in 1:nl]
        out = similar(c)
        for i in 1:n
            out[i, :] = B.L[k][B.l[i]] * c[i, :]
        end
        out
    end
end

"""`sqrtB` の随伴。`g` の実部・虚部は、係数の実部・虚部についての勾配。"""
function sqrtB_adjoint(B::SpectralB, g)
    n = length(B.l)
    out = Float64[]
    for k in eachindex(B.L)
        nl = nlev(B, k)
        c = similar(g[k])
        for i in 1:n
            c[i, :] = B.L[k][B.l[i]]' * g[k][i, :]
        end
        append!(out, [real(c[i, j]) * (B.m0[i] ? 1 : 1 / sqrt(2)) for j in 1:nl for i in 1:n])
        append!(out, [B.m0[i] ? 0.0 : imag(c[i, j]) / sqrt(2) for j in 1:nl for i in 1:n])
    end
    return out
end

# ---- 1 つの窓 ----

struct Window{R, V, O, Y, X, TB}
    run::R
    vars0::V            # 時刻 0・放射の設定など、窓の初めの全変数（係数は上書きして使う）
    obs::O
    yo::Y
    xb::X
    B::TB
    nsteps::Int
    nc::Int
    radius::Float64
end

function SpeedyWindow(run::SpeedyRun, obs::StationObs, yo::AbstractMatrix, xb, B::SpectralB; interval::Integer=6)
    load_state!(run, xb)
    SW.initialize!(run.sim; period=Hour(interval))
    v = run.sim.variables
    w = Window(run, deepcopy(v), obs, yo, xb, B, v.prognostic.clock.n_steps, length(run.sim.model.geometry.latds),
               Float64(run.sim.model.planet.radius))
    SW.finalize!(run.sim)
    return w
end

initial_coefs(w::Window, χ) = map(+, w.xb.coefs, sqrtB(w.B, χ))
# モデル内部では渦度と発散に地球の半径を掛けた値を使う
rscale(w, k) = k <= 2 ? w.radius : 1.0

"""観測に相当する量（`StationObs` の並び）。"""
function observed(w::Window, v)
    nl = nlev(w.B, 1)
    x = vcat((vec(gridvals(v, k)) for k in GRID)..., exp.(vec(gridvals(v, :pressure))) ./ 100)
    return x[w.obs.idx]
end

"""`observed` の随伴：観測ごとの勾配 `r` を、格子点値についての勾配として `dv` に加える。"""
function observed_adjoint!(dv, w::Window, v, r)
    nl, nc = nlev(w.B, 1), w.nc
    for (j, i) in enumerate(w.obs.idx)
        k, p = divrem(i - 1, nc * nl)
        if k < 4
            gridvals(dv, GRID[k + 1])[p % nc + 1, p ÷ nc + 1] += r[j]
        else
            gridvals(dv, :pressure)[p + 1] += r[j] * exp(gridvals(v, :pressure)[p + 1]) / 100
        end
    end
    return dv
end

"""窓の初めの係数から積分し、途中の全変数を記録する。`advance!` と同じく、観測のたびに積分を始め直す。"""
function integrate(w::Window, x0; record=true)
    model = w.run.sim.model
    v = deepcopy(w.vars0)
    for (k, name) in enumerate(PROGNOSTIC), s in 1:2
        coefs(v, name, s) .= rscale(w, k) .* x0[k]
    end
    traj, hx = Any[], Any[]
    for c in axes(w.yo, 2)
        clock = v.prognostic.clock
        clock.step_counter = clock.time_step_counter = 0
        foreach(name -> (coefs(v, name, 1) .= coefs(v, name, 2)), PROGNOSTIC)
        record && push!(traj, deepcopy(v))
        SW.transform!(v, model; initialize=true)
        for _ in 1:w.nsteps
            record && push!(traj, deepcopy(v))
            SW.time_step!(v, model.time_stepping, model)
            SW.time_step!(clock, model.time_stepping)
        end
        push!(hx, observed(w, v))
        record && push!(traj, deepcopy(v))
    end
    return traj, hx
end

function cost(w::Window, χ)
    _, hx = integrate(w, initial_coefs(w, χ); record=false)
    return dot(χ, χ) / 2 + sum(sum(abs2, (hx[c] .- w.yo[:, c]) ./ w.obs.σo) / 2 for c in eachindex(hx))
end

function cost_gradient(w::Window, χ)
    model = w.run.sim.model
    traj, hx = integrate(w, initial_coefs(w, χ))
    J = dot(χ, χ) / 2
    λ = Enzyme.make_zero(w.vars0)
    n = length(traj)
    for c in reverse(eachindex(hx))
        d = (hx[c] .- w.yo[:, c]) ./ w.obs.σo
        J += dot(d, d) / 2
        observed_adjoint!(λ, w, traj[n], d ./ w.obs.σo); n -= 1
        for _ in 1:w.nsteps
            λ = pullback(model_step!, λ, traj[n], model); n -= 1
        end
        λ = pullback(start_step!, λ, traj[n], model); n -= 1
        for name in PROGNOSTIC           # 「1 番目 ← 2 番目」の写しの随伴
            coefs(λ, name, 2) .+= coefs(λ, name, 1)
            coefs(λ, name, 1) .= 0
        end
        # 積分の始まりで格子点値は作り直されるので、前の区間へ伝わるのは係数の勾配だけ
        μ = Enzyme.make_zero(w.vars0)
        foreach(name -> (coefs(μ, name, 2) .= coefs(λ, name, 2)), PROGNOSTIC)
        λ = μ
    end
    g = [rscale(w, k) .* Array(coefs(λ, name, 2)) for (k, name) in enumerate(PROGNOSTIC)]
    return J, χ .+ sqrtB_adjoint(w.B, [reshape(x, size(x, 1), :) for x in g])
end

# ---- 同化サイクル ----

"""
    assimilate(method::SpeedyFourDVar, run, xb, exp::AtmosTwin)

`run`（`SpeedyRun(NF=Float64)`）と最初の背景値 `xb`（`save_state` の形式）で 4D-Var のサイクルを回す。
窓は重ならない。窓の終わりの予報値が次の窓の背景値になる。

返り値の `xa` は同化時刻ごとの推定値で、窓の中の観測をすべて使っている（LETKF の解析値より後の観測も使う）。
窓の終わりの時刻（`ends`）の値は、その時刻までの観測だけを使う LETKF と同じ条件で比べられる。
"""
function DAMethods.assimilate(method::SpeedyFourDVar, run::SpeedyRun, xb, exp::AtmosTwin; verbose=false)
    nt = size(exp.yo, 2)
    xa = zeros(Float32, size(exp.xt, 1), nt + 1)
    load_state!(run, xb)
    xa[:, 1] = grid_state(run)
    history, ends = Vector{Float64}[], Int[]
    elapsed = @elapsed for t0 in 0:method.window:(nt - 1)
        cols = (t0 + 1):min(t0 + method.window, nt)
        xb = (; xb.time, coefs=map(c -> ComplexF64.(c), xb.coefs))
        w = SpeedyWindow(run, exp.obs, exp.yo[:, cols], xb, method.B; exp.interval)
        res = Optim.optimize(χ -> cost(w, χ), (G, χ) -> (G .= cost_gradient(w, χ)[2]), zeros(control_dim(method.B)),
                             Optim.LBFGS(; linesearch=BackTracking()),
                             Optim.Options(iterations=method.maxiter, store_trace=true, f_reltol=1e-4))
        push!(history, Optim.f_trace(res))
        load_state!(run, (; xb.time, coefs=initial_coefs(w, Optim.minimizer(res))))
        t0 == 0 && (xa[:, 1] = grid_state(run))
        for c in cols
            advance!(run, exp.interval)
            xa[:, c + 1] = grid_state(run)
        end
        push!(ends, last(cols) + 1)
        xb = save_state(run)
        verbose && (@info "4D-Var" 窓 = length(ends) J = round.(history[end]; digits=0); flush(stderr))
    end
    return (; xa, ends, cost=history, elapsed)
end

end
