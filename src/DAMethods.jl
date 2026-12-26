"""
    DAMethods

Lorenz-63 / Lorenz-96 モデルを対象に、各種データ同化手法（3D-Var, 4D-Var, EKF, EnKF, 粒子フィルタと、IEnKF, EnKF-N, ハイブリッド EnVar, 局所粒子フィルタ, 解き直しを加えた LETKF, EnKS, IEnKS, EAKF, RHF, 弱拘束 4D-Var, 4DEnVar、リザバーコンピューティング）を
実装・比較するためのパッケージ。
"""
module DAMethods

using LinearAlgebra
using Random
using Statistics
using StaticArrays
using ForwardDiff
import Optim
using NearestNeighbors: KDTree, knn
using SpecialFunctions: erfc, erfcinv
import OrdinaryDiffEqLowOrderRK
using OrdinaryDiffEqLowOrderRK: ODEProblem, solve, RK4
using OrdinaryDiffEqTsit5: Tsit5

include("models/common.jl")
include("models/lorenz63.jl")
include("models/lorenz96.jl")
include("models/lorenz96_2scale.jl")
include("models/tangent.jl")
include("twin.jl")
include("metrics.jl")
include("methods/common.jl")
include("methods/var3d.jl")
include("methods/var4d.jl")
include("methods/ekf.jl")
include("methods/enkf.jl")
include("methods/pf.jl")
include("methods/ienkf.jl")
include("methods/enkfn.jl")
include("methods/hybrid.jl")
include("methods/lpf.jl")
include("methods/smoother.jl")
include("methods/letkf_resolve.jl")
include("methods/serial.jl")
include("methods/wvar4d.jl")
include("methods/envar4d.jl")
include("methods/reservoir.jl")
include("forecast/common.jl")
include("forecast/regression.jl")
include("forecast/reservoir.jl")
include("forecast/neural.jl")
include("forecast/da.jl")
include("forecast/noisy.jl")
include("forecast/bands.jl")
include("attractor/lyapunov.jl")
include("attractor/aus.jl")
include("attractor/projection.jl")
include("attractor/autoencoder.jl")
include("atmosphere/sphere_letkf.jl")
include("atmosphere/speedy.jl")
include("atmosphere/speedy_var4d.jl")
include("viz.jl")

# モデル
export AbstractModel, Lorenz63, Lorenz96, Lorenz96TwoScale, l96_tendency, l96_2scale_tendency, slow_vars, project_state, var_names, model_name, model_params, spinup_state
export state_dim, tendency, jacobian, forecast, trajectory, step_rk4, RK4, Tsit5
# 接線形・随伴・自動微分
export tl_step, adj_step, tl_forecast, adj_forecast, tl_matrix, autodiff_matrix
# 双子実験
export AbstractObs, LinearObs, NonlinearObs, observe, obs_dim, obs_jacobian, TwinExperiment, make_twin
export DAMethod, DAResult, FreeRun, assimilate
# 評価
export rmse, mean_rmse, ensemble_spread
# 同化手法
export climatology_cov, ThreeDVar, FourDVar, EKF, EnKF_PO, ETKF, LETKF, ParticleFilter
export IEnKF, EnKF_N, HybridEnVar, LocalParticleFilter
export ResolveLETKF, EnKS, IEnKS, EAKF, RHF, WeakFourDVar, FourDEnVar
export ReservoirObserver, TrainedReservoir, train_reservoir, conditional_lyapunov
# データから学習する予測手法
export ForecastMethod, Forecaster, train_forecaster, forecast_skill, ForecasterETKF
export AR, VAR, NVAR, Analog, ESN, MLP, LSTM, RandomFeatures
export train_forecaster_iterative, train_forecaster_rafda, smooth_observations
export BandSplit, train_band_forecaster, train_lowpass_forecaster, split_bands, split_bands_full, window_fft_weights, delay_weights
# アトラクタの制約を使う手法
export lyapunov_spectrum, kaplan_yorke_dimension, EKF_AUS
export AttractorLibrary, project, attractor_distance, ProjectedDA, ProjectedForecaster
export Autoencoder, TrainedAutoencoder, train_autoencoder, encode, decode, reconstruct, LatentETKF
# 球面上の大気モデル（SpeedyRun は `using SpeedyWeather` で有効になる）
export AtmosGrid, SphereLETKF, StationObs, thin_stations, great_circle, state_range, area_rmse, area_spread
export SpeedyRun, AtmosTwin, make_atmos_twin, advance!, grid_state, grid_state!, add_increment!, save_state, load_state!
export SpeedyFourDVar, SpectralB
# 比較・可視化（作図関数は `using Plots` で有効になる）
export compare, summary_table, observed_vars, obs_times, model_times
export plot_timeseries, plot_error, plot_phase, plot_hovmoller, plot_summary, plot_dashboard, method_color, set_plot_language
export var4d_cost, var4d_gradient, Var4DWindow, gaspari_cohn

end
