# 解説ドキュメント

このパッケージで実装しているモデルと同化手法の、元になる数式と参考文献をまとめた解説です。
各章の最後に、数式とそれを実装した関数の対応を載せています。
同じ内容は Google Colaboratory のノートブック（[notebooks/](../notebooks/)）にも、各手法の説明として書き入れてあります。

| 章 | 内容 | 対応するノートブック |
|---|---|---|
| [1. モデル・時間積分・双子実験](01_models.md) | Lorenz-63、Lorenz-96、2 スケール Lorenz-96、RK4、接線形・随伴モデル、双子実験、RMSE とスプレッド、気候学的な $\mathbf{B}$ | 00_quickstart |
| [2. 変分法](02_variational.md) | ベイズの定理とコスト関数、3D-Var、強拘束 4D-Var、随伴法による勾配、自動微分、多峰性 | 01_variational |
| [3. カルマンフィルタ系](03_kalman.md) | カルマンフィルタ、EKF、インフレーション、EnKF-PO、ETKF、LETKF と Gaspari–Cohn 関数 | 02_kalman_filters |
| [4. 粒子フィルタ](04_particle_filter.md) | 逐次ベイズ推定、SIR、有効粒子数、系統リサンプリング、ジッター、次元の呪い | 03_particle_filter |
| [5. 新しい手法](05_new_methods.md) | IEnKF（反復型 EnKF）、EnKF-N（有限サイズ EnKF）、ハイブリッド EnVar、局所粒子フィルタ | 02_kalman_filters（IEnKF・EnKF-N・ハイブリッド EnVar）、03_particle_filter（局所粒子フィルタ） |
| [6. データから学習する手法](06_data_driven.md) | 時系列解析（AR・VAR・アナログ法・NVAR）、リザバーコンピューティング、機械学習（MLP・LSTM）による予測と、データ同化への組み込み | 04_reservoir_computing、05_time_series、06_machine_learning |
| [7. 条件を外した手法](07_extended_methods.md) | スムーザー（EnKS・IEnKS）、非線形な観測と RHF、弱拘束 4D-Var、4DEnVar、ノイズのある観測からの学習、物理モデルとのハイブリッド予測 | 01_variational（弱拘束 4D-Var・4DEnVar）、02_kalman_filters（スムーザー・RHF）、04_reservoir_computing（ノイズ・ハイブリッド） |
| [8. アトラクタの制約を使う手法](08_attractor.md) | リヤプノフ指数とアトラクタの次元、不安定部分空間での同化（AUS）、アトラクタへの射影、オートエンコーダ | 07_attractor |
| [9. 低周波と高周波に分けて学習する](09_frequency_bands.md) | 予測に使える分け方、両帯域の入力・帯域ごとの予測・高周波の除去の比較、未来の情報の混入 | 04_reservoir_computing |
| [10. 大気モデルでの同化](10_speedyweather.md) | 全球大気モデル SpeedyWeather.jl での双子実験、球面上の LETKF、自動微分（Enzyme）による勾配と 4D-Var | 08_speedyweather |
| [参考文献](references.md) | 全章の文献一覧（DOI つき） | 全ノートブック（全手法の比較は 09_comparison） |

数式は GitHub の Markdown 数式表示（`$…$`、`$$…$$`）で書いています。
