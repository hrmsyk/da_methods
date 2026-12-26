# SpeedyWeather.jl の自動微分（Enzyme）を使う 4D-Var
#
# 勾配の計算は拡張 ext/DAMethodsSpeedyEnzymeExt.jl にあり、`using SpeedyWeather, Enzyme` で有効になる。

"""
    SpeedyFourDVar(B; window=4, maxiter=15)

SpeedyWeather.jl のための強拘束 4D-Var。`window` は同化窓の長さ（観測間隔の何倍か）。
制御変数は窓の初めのスペクトル係数で、背景誤差共分散の平方根 `B`（[`SpectralB`](@ref)）で
前処理した空間（x₀ = x_b + B^{1/2} χ）で L-BFGS を最大 `maxiter` 回繰り返す。
勾配は、モデルの 1 ステップを Enzyme の逆モードで微分し、窓の終わりから順につないで求める。
"""
struct SpeedyFourDVar{TB}
    B::TB
    window::Int
    maxiter::Int
end
SpeedyFourDVar(B; window::Integer=4, maxiter::Integer=15) = SpeedyFourDVar(B, Int(window), Int(maxiter))

"""
    SpectralB(states; scale=1.0)

`save_state` で取り出した状態の標本 `states` から作る静的な背景誤差共分散（の平方根）。

水平方向は一様・等方を仮定し、全波数ごと・変数ごとに鉛直方向の共分散行列を持つ。
変数どうしの相関（地衡風平衡など）は考えない。`scale` は気候学的な共分散に掛ける係数 α。
"""
struct SpectralB
    L::Vector{Vector{Matrix{Float64}}}     # L[変数][全波数]：鉛直の平方根行列
    l::Vector{Int}                         # 係数ごとの全波数（1 から）
    m0::Vector{Bool}                       # 東西波数 0 の係数か（虚部は常に 0）
end

"""
    SpeedyWindow(run, obs, yo, xb, B; interval=6)

4D-Var の 1 つの窓。`xb` は窓の初めの背景値（`save_state` の形式）、`yo` の各列は `interval` 時間ごとの観測。
"""
function SpeedyWindow end
"""コスト関数の値と勾配（制御変数 χ について）。"""
function cost_gradient end
