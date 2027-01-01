# 卒論の実験結果

卒論「SDC：エラートラッキングによる Split computing のパケットロス耐性の向上」に載せた数値と図表の元データです。

| ファイル | 内容 |
|---|---|
| [packet_loss_ucf101_thesis/per_setting.md](packet_loss_ucf101_thesis/per_setting.md) | **条件ごとの詳しい結果**。全ての損失条件・方式の BD-agreement と BD-rate の表 |
| `packet_loss_ucf101_thesis/results.csv` | メイン実験の全結果。1 行 = モデル・分割点 × 方式 × 量子化ビット幅 × 損失条件 |
| `packet_loss_ucf101_thesis/gop_curve.csv.gz` | GoP 内の位置ごとの一致率（gzip で圧縮） |
| `packet_loss_ucf101_thesis/figures/bd_vs_D+DZ.csv` | 条件ごとの BD-rate / BD-agreement（D+DZ を基準。丸める前の値） |
| `packet_loss_ucf101_pstep_all/results.csv` | P フレームの量子化幅の決め方の比較（ロスなし） |
| `packet_loss_ucf101_pstep_all/figures/bd_vs_D+DZ.csv` | 上の比較の条件ごとの BD 値 |

CSV の列の意味は [docs/usage.md](../docs/usage.md)、実験の設定は [docs/experiments.md](../docs/experiments.md) を見てください。

- メイン実験の設定は `configs/packet_loss_ucf101_thesis.yaml`、量子化幅の比較の設定は `configs/packet_loss_ucf101_pstep_all.yaml` です。
- `D+Sym`（差分符号化 + 対称量子化）は `results.csv` に入っていますが、卒論では扱っていません。
- 量子化幅の比較では、`D+DZ` が Shiba et al. の元の設定、`D+DZ+QI` が卒論の D+DZ（量子化幅を I フレームにそろえた設定）です。
  メイン実験の `D+DZ` は後者にあたります。

## 図表を作り直す

```bash
pip install -e ".[analysis]"
python scripts/thesis_figures.py results/packet_loss_ucf101_thesis -o figures_thesis
```

卒論の評価の章の図（PDF）と表（LaTeX）、`per_setting.md` が `figures_thesis/` にできます。

## 用いた動画

UCF-101 の 30 本の動画と開始フレームです。各動画の開始フレーム（0 から数える）から連続する 30 フレームを使います。
Shiba et al. の論文には記されていないため、著者に確かめたものです。コードでは `src/splitcomp/data/ucf101.py` の `PAPER_CLIPS` にあります。

| # | 動画 | 開始フレーム |
|---:|---|---:|
| 1 | `v_Shotput_g12_c06` | 26 |
| 2 | `v_BlowingCandles_g08_c03` | 28 |
| 3 | `v_BabyCrawling_g02_c02` | 57 |
| 4 | `v_TennisSwing_g20_c04` | 71 |
| 5 | `v_Haircut_g15_c02` | 0 |
| 6 | `v_FloorGymnastics_g21_c02` | 20 |
| 7 | `v_Drumming_g24_c01` | 216 |
| 8 | `v_BoxingPunchingBag_g20_c01` | 87 |
| 9 | `v_TennisSwing_g08_c02` | 71 |
| 10 | `v_BlowDryHair_g05_c03` | 39 |
| 11 | `v_SoccerJuggling_g15_c03` | 220 |
| 12 | `v_TennisSwing_g18_c02` | 97 |
| 13 | `v_PlayingViolin_g20_c01` | 86 |
| 14 | `v_Biking_g10_c03` | 26 |
| 15 | `v_Rafting_g18_c04` | 11 |
| 16 | `v_Lunges_g15_c02` | 48 |
| 17 | `v_BabyCrawling_g23_c01` | 12 |
| 18 | `v_BabyCrawling_g17_c03` | 45 |
| 19 | `v_Billiards_g05_c03` | 352 |
| 20 | `v_Drumming_g12_c05` | 135 |
| 21 | `v_FieldHockeyPenalty_g06_c01` | 5 |
| 22 | `v_PlayingFlute_g17_c06` | 117 |
| 23 | `v_RopeClimbing_g04_c02` | 31 |
| 24 | `v_BabyCrawling_g07_c02` | 48 |
| 25 | `v_PommelHorse_g19_c01` | 40 |
| 26 | `v_CuttingInKitchen_g02_c03` | 70 |
| 27 | `v_Swing_g16_c04` | 37 |
| 28 | `v_SkateBoarding_g22_c05` | 92 |
| 29 | `v_SumoWrestling_g19_c01` | 24 |
| 30 | `v_PlayingViolin_g18_c02` | 17 |
