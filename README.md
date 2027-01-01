# splitcomp — Split Computing 汎用実験基盤

任意の PyTorch モデルを**任意の層で分割**し、端末（head）とサーバ（tail）に分けて推論する
Split Computing の研究用基盤です。中間特徴の**圧縮**、**通信の模擬／実通信**、
**遅延・データ量・精度の計測**、**学習型ボトルネックの蒸留学習**までを共通の仕組みで扱えます。

```
┌──────────── 端末（エッジ）側 ────────────┐               ┌──────────── サーバ側 ────────────┐
 入力 ─▶ head ─▶ [Encoder] ─▶ 圧縮(量子化+zlib) ─▶ 通信 ─▶ 伸長 ─▶ [Decoder] ─▶ tail ─▶ 出力
         head_ms   (任意)       encode_ms      uplink_ms  decode_ms   (任意)      tail_ms
```

## できること

| 機能 | 内容 |
|---|---|
| 任意の分割点 | `torch.fx` でモデルをグラフ化し、どの層でも分割可能。ResNet の skip connection のように複数のテンソルをまたぐ位置でも正しく分割される |
| 特徴の圧縮 | float32/16/bf16、1〜16 bit 一様量子化（チャネル単位も可）、zlib / lz4。組み合わせ自由・独自方式も追加可能 |
| 通信 | 帯域・RTT から計算するシミュレーション と、TCP による実ネットワーク通信の両方 |
| 計測 | head / encode / 通信 / decode / tail の各時間、送信データ量、圧縮率、精度（top-k）、元モデルとの一致度 |
| 動画・パケットロス | 動画の中間特徴の時系列符号化（FD / DPCM、dead-zone 量子化）を、パケットロス下で評価（卒論のメイン実験は `configs/packet_loss_ucf101_thesis.yaml`: ロス率 0/1/5/10% の Bernoulli と、平均バースト長を 2〜4 で振った単純 Gilbert モデル（`gilbert`）。フレーム単位のロスも使える）（`scripts/packet_loss_sweep.py`）。UCF-101 は使う動画だけを自動でダウンロードする。モデルごとに分けて実行し、結果をまとめることもできる。途中で止まっても `--resume` で続きから再開できる。ロスの伝搬を系列に閉じる多系列 DPCM（D+DZ+S2 / S5）、クラウドが壊れたフレームの番号だけを返して端末が壊れていないフレームを参照する D+DZ+RPS / D+DZ+RPS3（動画符号化の参照フレーム選択 RPS を応用）、落ちたパケットの報告から端末がクラウドの状態を再現し、その状態との差分を送る提案手法 SDC（Synchronized Delta Coding。SDC / SDC3。エラートラッキング型）、パリティパケットを付けて受信側でロスを復元する FEC（D+DZ+FEC10 / FEC25, Reed-Solomon 相当）も比較できる。比較手法として、GoP 短縮（D+DZ+G10 / G5）・落ちたパケットの再送 ARQ（D+DZ+ARQ1 / ARQ）・中間特徴を H.264 で送る方式（H264。PyAV 同梱の libx264）もある。再学習なしでロスを補う、モデル共通のロス補修 net（D+DZ+R, `scripts/train_restorer.py`）も方式に足せる。パケットは常にパケットごとの適応算術符号でエントロピー符号化して送る。P フレームの量子化幅は既定で I フレームと同じに固定する（`p_step: intra`。論文の設定（式 (9)）にするなら `p_step: adaptive`） |
| 論文の再現検証 | Shiba et al. (IEEE Access 2026) の表・図（Table 3, 5–13, Fig. 4–11）を同じ条件で計算し、論文の値と並べて一致・不一致を判定する報告書と図を作る（`scripts/verify_shiba.py`） |
| 学習 | 分割点にエンコーダ / デコーダ（ボトルネック）を挿入し、元モデルからの知識蒸留で学習 |
| タスク非依存 | 分類以外のモデルでも動作（出力が dict のリストでも可）。指標は関数を渡して追加できる |

## 卒論の実験結果

卒論に載せた数値の元データ、条件ごとの詳しい結果、用いた動画の一覧は [results/](results/README.md) にあります。

## インストール

```bash
cd split-computing-experiment
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"        # lz4 と pytest も入る。timm を使う場合は ".[dev,timm]"
pytest                         # 動作確認（1 分以内に終わる）
```

## 5 分クイックスタート

```bash
# 1) 分割点の一覧を見る（どこで切ると送信データが小さいか、計算時間はどうか）
python scripts/list_splits.py model.name=resnet18 model.trace_depth=1

# 2) 分割点 × 圧縮方式 × 通信路 を総当たりでシミュレーション評価
python scripts/sweep.py --config configs/sweep_resnet50.yaml data.num_samples=8

# 3) ボトルネックを学習し、そのチェックポイントで再評価
python scripts/train_bottleneck.py --config configs/train_bottleneck.yaml
python scripts/sweep.py --config configs/sweep_resnet50.yaml model.name=resnet18 \
    bottleneck_ckpt=runs/<学習の出力ディレクトリ>/bottleneck.pt

# 4) 実ネットワークで分割推論（別々のターミナル / 別々のマシンで）
python scripts/serve.py  --config configs/network.yaml host=0.0.0.0
python scripts/client.py --config configs/network.yaml host=<サーバのIP>
```

結果は `runs/<実験名>_<日時>/` に `results.csv`（1 行 = 1 条件）として保存されます。

Python から直接使う最小例は [`examples/quickstart.py`](examples/quickstart.py) を見てください。

## ドキュメント

| ファイル | 内容 |
|---|---|
| [docs/usage.md](docs/usage.md) | 各スクリプトの使い方、設定ファイルの書き方、出力 CSV の各列の意味 |
| [docs/architecture.md](docs/architecture.md) | 全体の構成と処理の流れ、各モジュール・クラスの役割 |
| [docs/extending.md](docs/extending.md) | 独自モデル・データセット・圧縮方式・評価指標・損失の追加方法 |
| [docs/experiments.md](docs/experiments.md) | 典型的な実験の進め方と結果の見方（レシピ 6: Shiba et al. の再現検証） |
| [docs/rdc.md](docs/rdc.md) | D+DZ+RPS（差分符号化 + dead-zone 量子化 + 動画符号化の RPS: Reference Picture Selection を応用した、NACK による参照フレーム選択）の詳しい解説（卒論では比較手法。提案手法 SDC は docs/experiments.md の SDC の節） |
| [docs/entropy_coding.md](docs/entropy_coding.md) | パケットロス実験のエントロピー符号化（パケットごとの 0 次適応算術符号化）の仕組みと圧縮効率の解説 |

## ディレクトリ構成

```
configs/            設定ファイルの例（各項目に日本語コメントあり）
docs/               ドキュメント
examples/           Python API の使用例
scripts/            実験用スクリプト（list_splits / sweep / train_bottleneck / serve / client / packet_loss_sweep / train_restorer / merge_results / packet_loss_plot / verify_shiba）
  slurm/              研究室の Slurm クラスタ用（packet_loss.sbatch: パケットロス実験の配列ジョブ（結果を 1 フォルダにまとめ、packet_loss_merge.sbatch で自動で集計・作図）/ verify_shiba.sbatch: 再現検証の配列ジョブ / prefetch.py: 事前ダウンロード）
src/splitcomp/      ライブラリ本体
  split/              モデル分割（Splitter）と分割推論（SplitPipeline）
  compression/        圧縮方式（Codec）と学習型ボトルネック
  transport/          通信シミュレーションと TCP サーバ / クライアント
  profiling/          時間計測
  metrics/            評価指標と結果の保存
  training/           ボトルネックの蒸留学習
  temporal/           動画の時系列符号化（DPCM / dead-zone）、パケットロスのモデル、ロス補修 net、論文の数値（paper_values.py）
  models/, data/      モデル・データセットの登録と構築
  config.py           設定項目の定義（全項目の説明あり）
tests/              テスト
results/            卒論の実験結果（条件ごとの表、元データの CSV、動画の一覧）
runs/               実験結果の出力先（git 管理外）
papers/             参考論文の置き場（git 管理外）
```

## ライセンス

[MIT License](LICENSE)
