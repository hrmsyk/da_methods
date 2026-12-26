# 9. 低周波と高周波に分けて学習する

観測の時系列を、ゆっくり変わる成分（低周波）と細かい変動（高周波）に分けてから学習すると、予測はよくなるでしょうか。
この章では、[6 章](06_data_driven.md)の RC と LSTM を使って、3 通りの分け方を試します。

## 9.1 予測に使える分け方

時系列 $\mathbf{x}(t)$ をフーリエ変換し、周期が $P$（`cutoff`）ステップ以上の成分だけを残したものを低周波 $\mathbf{x}_L(t)$、残りを高周波 $\mathbf{x}_H(t) = \mathbf{x}(t) - \mathbf{x}_L(t)$ とします。

ここで注意が要ります。全期間を一度に変換すると、$\mathbf{x}_L(t)$ の値は $t$ より後の値にも依存します。これを予測の入力に使うと、未来の情報が混ざり、精度が見かけ上よくなります。
[Jiang et al. (2024)](https://arxiv.org/abs/2405.06986) は、分解を使う予測の研究でこの問題を調べ、混入をなくすと改善の多くが消えることを報告しています。

そこで予測には、直近 $W$ 個の値だけから計算する分け方を使います。

$$
\mathbf{x}_L(t) = \sum_{i=0}^{W-1} w_i\,\mathbf{x}(t-i),\qquad \sum_i w_i = 1
$$

重み $w_i$ は、直近 $W$ 個を時間方向に折り返して長さ $2W$ の周期列にし、周期 $P$ 以上の成分だけを残したときの、最後の時刻の値として決まります。

$$
w_i = \frac{1}{W}\left[1 + 2\sum_{k=1}^{\lfloor 2W/P\rfloor}\cos\left(\frac{\pi k(W-\frac{1}{2})}{W}\right)\cos\left(\frac{\pi k(W-i-\frac{1}{2})}{W}\right)\right]
$$

折り返すのは、窓の両端の値の食い違いが偽の振動を生むのを防ぐためです。過去の値しか使えないので、低周波と高周波の分離は、全期間を使う場合より甘くなります。

コードとの対応：`window_fft_weights`、`split_bands`（過去だけを使う）、`split_bands_full`（全期間を使う）（[src/forecast/bands.jl](../src/forecast/bands.jl)）。

## 9.2 3 通りの学習のしかた

**両帯域をまとめて入力する**（`BandSplit`）：低周波と高周波をそれぞれ標準化して並べ、1 つの予測モデルに入力します。予測するのは元の変数の変化量です。

$$
\mathbf{x}(t+\Delta t) = \mathbf{x}(t) + \mathbf{g}\left(\frac{\mathbf{x}_L(t)}{\sigma_L},\ \frac{\mathbf{x}_H(t)}{\sigma_H},\ \mathbf{s}(t)\right)
$$

$\mathbf{s}$ は RC や LSTM の記憶です。振幅の小さい高周波も、低周波と同じ大きさで入力されます。予測中は、予測値を過去の値に加えて順次分け直します。

$\mathbf{x}_L$ と $\mathbf{x}_H$ は過去の値の線形結合なので、新しい情報が増えるわけではありません。改善があっても、周波数で分けた効果なのか、過去の値を直接入力した効果なのかは区別できません。
そこで対照として、$\mathbf{x}_L(t)$ を $d$ ステップ前の値 $\mathbf{x}(t-d)$ に置き換えたもの（`delay_weights`）も比べます。入力の数は同じです。

**帯域ごとに予測して足す**（`train_band_forecaster`）：低周波だけから低周波を、高周波だけから高周波を予測し、最後に足します。
カオス系では、非線形な項を通して帯域どうしが影響し合います。この方法はその影響を無視することになります。

**高周波を捨てる**（`train_lowpass_forecaster`）：観測のノイズはすべての周波数に広がり、信号は低周波に集まっているなら、高周波を捨てるとノイズが減ります。学習データはすべて過去のものなので全期間を一度に変換し、予測のときは、予測を始める時刻までの履歴だけを変換します。
ただし、窓の端の値は、窓の中ほどより推定誤差が大きくなります。

コードとの対応：[src/forecast/bands.jl](../src/forecast/bands.jl)。

```julia
w = window_fft_weights(40, 20)                                    # 直近 40 個、周期 20 ステップで分ける
f = train_forecaster(BandSplit(ESN(); weights=w), X, dt; stencil=2)
g = train_band_forecaster(ESN(), X, dt; weights=w, stencil=2)
h = train_lowpass_forecaster(LSTM(noise=0.1), Y, dt; cutoff=10, stencil=2)
forecast(f, X[:, end-199:end], 100)                               # 100 ステップ先まで予測
```

