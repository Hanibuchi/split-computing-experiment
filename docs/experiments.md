# 実験レシピ

典型的な実験の進め方と、結果の見方をまとめます。
どの実験も、まず `data.name=random` と小さい `num_samples` で動作確認してから本番データで実行するのがおすすめです。

---

## レシピ 1: 分割点 × 帯域のトレードオフを測る

**問い**: どこで分割すると、エンドツーエンド遅延が最小になるか？ それは帯域によってどう変わるか？

1. 分割点の候補を確認する

   ```bash
   python scripts/list_splits.py model.name=resnet50 model.trace_depth=1 devices.head=cpu
   ```

   - `KB_fp32` が小さく、`head_ms` が大きすぎない点が候補になります。
   - 一般に、浅い層は特徴が大きく（入力より大きいことも多い）、深い層ほど小さくなります。

2. 候補の分割点・複数の帯域で評価する（`configs/sweep_resnet50.yaml` を編集）

   ```yaml
   split_points: [input, layer1, layer2, layer3, layer4, output]
   codecs:
     - {tensor: raw, dtype: float32}
   channels:
     - {name: 1Mbps,   bandwidth_mbps: 1,   rtt_ms: 50}
     - {name: 10Mbps,  bandwidth_mbps: 10,  rtt_ms: 30}
     - {name: 100Mbps, bandwidth_mbps: 100, rtt_ms: 10}
   ```

3. 結果を見る

   ```python
   import pandas as pd
   df = pd.read_csv("runs/sweep_resnet50_xxxx/results.csv")
   print(df.pivot_table(index="split_point", columns="channel", values="total_ms"))
   ```

**見どころ**: 帯域が狭いと「全て端末で処理（output）」や深い分割点が有利になり、
帯域が広いと「全てサーバで処理（input）」が有利になる、という切り替わりが見えるはずです。
`head_ms` を現実的にするため、端末を模擬する側は `devices.head: cpu` にしてください。

---

## レシピ 2: 量子化ビット数と精度の関係を調べる

**問い**: 何ビットまで落としても精度が保たれるか？

```yaml
model: {name: resnet50, pretrained: true, trace_depth: 1}
data:
  name: imagefolder
  root: /path/to/imagenet
  split: val
  num_samples: 5000
  batch_size: 50          # 精度評価が目的なので大きくてよい
split_points: [layer2, layer3]
codecs:
  - {tensor: raw, dtype: float32}
  - {tensor: quant, bits: 8,  compress: [zlib]}
  - {tensor: quant, bits: 6,  compress: [zlib]}
  - {tensor: quant, bits: 4,  compress: [zlib]}
  - {tensor: quant, bits: 4,  per_channel: true, compress: [zlib]}
  - {tensor: quant, bits: 2,  per_channel: true, compress: [zlib]}
channels:
  - {name: 10Mbps, bandwidth_mbps: 10, rtt_ms: 30}
```

**見る列**: `top1`（精度）、`out_agree`（元モデルとの一致率）、`payload_bytes`、`compression_ratio`。
横軸 `payload_bytes`、縦軸 `top1` でプロットすると、レート-精度曲線になります。

```python
import matplotlib.pyplot as plt
for sp, g in df.groupby("split_point"):
    plt.plot(g.payload_bytes / 1024, g.top1, "o-", label=sp)
plt.xscale("log"); plt.xlabel("送信データ量 [KB/バッチ]"); plt.ylabel("top-1"); plt.legend()
```

> `batch_size` を変えると `payload_bytes` や時間は「バッチあたり」の値になります。
> サンプルあたりにするには `batch_size` で割ってください。

---

## レシピ 3: 学習型ボトルネック → 評価

**問い**: 学習したボトルネックで、量子化だけの場合よりどれだけデータ量を減らせるか？

1. 学習（ImageNet の学習済み ResNet-50 を教師にする例）

   ```bash
   python scripts/train_bottleneck.py --config configs/train_bottleneck.yaml \
       model.name=resnet50 model.pretrained=true split_point=layer2 \
       bottleneck.channels=16 bottleneck.downsample=2 \
       data.name=imagefolder data.root=/path/to/imagenet data.num_samples=null \
       val_data.name=imagefolder val_data.root=/path/to/imagenet val_data.num_samples=5000 \
       distill=kl task_loss=cross_entropy task_weight=0.5 epochs=10 max_steps=null
   ```

   - `distill=feature` は速くタスク非依存。分類なら `kl` の方が最終精度は高くなりやすいです。
   - 精度が足りなければ `freeze_tail=false` で tail も微調整してみてください。

2. ボトルネック付きで、量子化と組み合わせて評価

   ```bash
   python scripts/sweep.py --config configs/sweep_resnet50.yaml \
       bottleneck_ckpt=runs/bottleneck_xxxx/bottleneck.pt \
       data.name=imagefolder data.root=/path/to/imagenet data.num_samples=5000 data.batch_size=50
   ```

3. 同じ分割点の「ボトルネックなし」の結果（レシピ 2）と、`payload_bytes` と `top1` を比較します。

> 学習時には量子化を行っていないため、強い量子化（2〜4 bit）と組み合わせると精度が落ちることがあります。
> 量子化を考慮した学習（ノイズ注入や Straight-Through Estimator）を入れたい場合は
> `BottleneckTrainer._forward` の `z` に処理を加えてください。

---

## レシピ 4: 実機・実ネットワークで測る

1. サーバ機と端末（Raspberry Pi、Jetson、ノート PC など）の両方にこのリポジトリをインストール
2. 同じ設定ファイル（`configs/network.yaml`）を両方に置く（`bottleneck_ckpt` を使う場合はそのファイルも）
3. サーバで `python scripts/serve.py --config configs/network.yaml host=0.0.0.0`
4. 端末で `python scripts/client.py --config configs/network.yaml host=<サーバIP> --no-reference`
5. 分割点や圧縮方式を変えて繰り返す（サーバも同じ設定で再起動が必要）

シミュレーション結果（`sweep.py`）と実測（`client.py`）の `comm_ms` / `total_ms` を比べると、
シミュレーションの通信モデルの妥当性を確認できます。

---

## レシピ 5: 動画の時系列符号化（Delta coding）をパケットロス下で評価する

Shiba et al., "Delta Coding With Dead-Zone Quantization for Bandwidth-Efficient Split Computing on
Video Streams"（IEEE Access 2026）の方式を、パケットロスのある通信路で評価します。
同論文では、パケットロスは今後の課題とされています（§VII-E-5）。

### 卒論のメイン実験（`configs/packet_loss_ucf101_thesis.yaml`）

卒論で扱う方式と条件は、この設定に入れたものだけです。ここに無い方式は卒論では触れません。
下の `configs/packet_loss_ucf101.yaml`（これまでのメイン実験）を base にして、schemes と losses だけを置き換えています。
12 条件・ビット数 2/4/6/8・GoP 30・クリップ 30 本・シード 3 つ・損失の条件などは同じです。

- **方式（11）**:
  - 論文の F+Sym / D+Sym / D+DZ（D+DZ が BD 値の基準）
  - 提案手法の SDC（エラートラッキング型。[下の SDC の節](#sdcsynchronized-delta-coding-ロス報告でクラウドの状態に合わせる差分符号化)）と、
    ロス報告が 3 フレーム後に届く SDC3（フィードバック遅延の影響を見る）
  - 比較手法の D+DZ+RPS（参照フレーム選択（RPS）型）と、NACK が 3 フレーム後に届く D+DZ+RPS3。
    フィードバックを使う 2 つの定番の考え方（RPS 型とエラートラッキング型）を比べるために残す
  - FEC（D+DZ+FEC10 / FEC25）
  - GoP 短縮（D+DZ+G10 / G5）

  D+DZ+RPS / D+DZ+RPS3 の NACK を返す条件は `nack` の既定値（`frame`、しきい値 5%）です。NACK ポリシーの比較で最も良かった
  F5 で、そのフレームで欠けた要素が 5% を超えたら NACK します。どの設定でも D+DZ+RPS はこの条件です。
- **入れない方式**:
  - ARQ: 再送を待てるなら TCP で送ればよく、遅延を扱わないこの実験では比較として不適切
  - H264: 画像用の符号化器を中間特徴に流用したもので、有力な比較相手ではない。点がビット数でなく QP なのでビット数ごとの表・図（一致率の表・agreement_vs_loss など）に並ばず、スライス単位で落ちるので shuffle も効かない
  - 多系列（+S2 / +S5）
  - +QA
  - NACK ポリシーの各方式
- **損失（13）**: ロスなしに加え、Bernoulli と単純 Gilbert モデルを p = 0.01 / 0.05 / 0.1 で並べます。
  単純 Gilbert モデルは平均バースト長 L = 2 / 3 / 4 パケットの 3 通りです。
  - 単純 Gilbert モデル（`name: gilbert`）: Good / Bad の 2 状態のマルコフ連鎖で、Good では落ちず、Bad では必ず落ちます。
    パラメータは平均ロス率 p と平均バースト長 L の 2 つです（各状態の中でも確率的に落ちる 4 パラメータの Gilbert-Elliott モデルの特別な場合）。
  - L を 1 つの値に決める根拠に頼らないよう、L を振って結論が L によらないかを見ます（感度分析）。
- **実行時間**: 時間のほとんどはフィードバックを使う SDC・D+DZ+RPS が占めます。損失条件ごとに符号化し直し、ほかの方式は 1 回の符号化で済むためです。
  SDC・SDC3・D+DZ+RPS・D+DZ+RPS3 の 4 方式 × 4 ビット数 × 12 条件 = 192 で、これまでのメイン実験（D+DZ+RPS・D+DZ+RPS3（当時は any）だけの 96）の 2 倍以上です。
  SDC は一度ロスの報告を受けるとクリップの終わりまでフィードバックなしの符号化を使い回せず、報告のたびにクラウドの復号を再現するので、1 本あたりは D+DZ+RPS より重くなりえます。
- **結果の見方**: `packet_loss_plot.py` は、Gilbert を L ごとに別の系列として扱います。
  - 表: `summary.md` の BD の表と一致率の表は L ごとに分かれます。
  - 一致率の図: `agreement_vs_loss_gilbert_L4.png` のように L ごとに 1 枚です。
  - バースト長の比較: L が 2 つ以上ある結果では、次の 2 つも出ます。
    - `figures/burst_length.png`: 横軸 = バースト長（左端は Bernoulli）、行 = BD-rate / BD-agreement の条件平均、列 = 損失率
    - `summary.md` の「バースト長ごとの BD-rate / BD-agreement」の表

```bash
CONFIG=configs/packet_loss_ucf101_thesis.yaml sbatch --array=0-11 scripts/slurm/packet_loss.sbatch
```

### これまでのメイン実験の設定方針（`configs/packet_loss_ucf101.yaml`）

- **論文と同じにする項目**: モデルと分割点（Table 3 の 12 条件: EfficientNetV2-S の S3/S4/S6、ResNet-50 の L1/L2/L3、VGG16 の 9/16/23、MobileNetV2 の S4/S14/S17。
  Fig.5 の代表 4 条件 S4/L2/16/S14 を含む。形状が Table 3 と一致することは確認済み）、
  UCF-101 の 30 本（著者提供のクリップと開始フレーム）、30 フレーム（30fps）、GoP 30、ビット数 2/4/6/8（Table 8）、
  θ = 0、範囲 R = P99、方式 F+Sym / D+Sym / D+DZ
- **自分で決めた項目**: パケットロスのモデルと率（論文はパケットロスを扱っていない）。
  - メイン: **Bernoulli**（各パケットが独立に確率 p で落ちる。理論的に扱いやすいのでこちらを主に見る）
  - サブ: **単純 Gilbert モデル**（`gilbert`。平均バースト長 L = 2 / 3 / 4 パケットのバーストロス）
  - ロス率はどちらも p = 0.01, 0.05, 0.1（と基準の p = 0）。フレーム単位のロス（`frame`）は実装はあるが、メイン実験では使わない
  - NACK ポリシーの比較などの小さな実験（`packet_loss_ucf101_nack*.yaml` / `_sdc.yaml` / `_quick.yaml`）は、計算時間を抑えるため条件を絞っている
- **扱わない項目**: 帯域・遅延・deadline。パケットロス実験の結果（一致率・送信量）はこれらに依存しないので、設定にも出てこない。
  D+DZ+RPS の NACK の遅れもフレーム数 `feedback_delay: d` だけで表す
- 独自の方式として、多系列 DPCM（D+DZ+S2 / S5）、D+DZ+RPS / D+DZ+RPS3（動画符号化の RPS: Reference Picture Selection を応用）、SDC（Synchronized Delta Coding。SDC / SDC3。卒論の提案手法）、FEC（D+DZ+FEC10 / FEC25）を比べる。
  SDC・D+DZ+RPS の比較手法として、よく知られたロス対策の GoP 短縮（D+DZ+G10 / G5）・ARQ（D+DZ+ARQ1 / ARQ。送信量で比べる）・
  H.264 で中間特徴を送る方式（H264）も比べる（下の「フィードバック方式の比較手法」を参照）
  ロス補修 net（D+DZ+R）はメイン実験には入れていない（試すときは方式に足す。下の「ロス補修 net」を参照）
- P フレームの量子化幅は既定の `p_step: intra`（I フレームの q に固定）。論文（式 (9)、Table 8）は P フレームごとに q を
  決め直す設定（adaptive）で、しかも対称量子化なので、ロスなしの一致率は Table 8 と完全には一致しない
  （Table 8 の FD に当たるのが F+Sym、DPCM に当たるのが D+Sym）

1. `pip install -e ".[video]"` で PyAV を入れる。UCF-101 は手で用意しなくてよい。初回実行時に、使う 30 本だけ
   （約 15MB）が HuggingFace の ZIP ミラーから `./data/UCF-101/<クラス名>/` に自動でダウンロードされる
   （7GB 全体は落とさない）
2. 動作確認:
   `python scripts/packet_loss_sweep.py --config configs/packet_loss_ucf101.yaml data.kwargs.num_clips=2 'seeds=[0]'`
3. 新手法を試す段階（お試し）: `python scripts/packet_loss_sweep.py --config configs/packet_loss_ucf101_quick.yaml`
   - 本番の設定を `base:` で読み、モデルを resnet50 / vgg16 の 2 つ、損失を単純 Gilbert モデル（と基準の no_loss）だけに減らしたもの。
     方式・ビット数・クリップ数・シードは本番と同じ（方式を足すときは本番の設定に書けば、お試し側にも反映される）
   - 損失・シードの組は 37 → 16 通り。結果は `runs/packet_loss_ucf101_quick_<日時>/` に出るので本番と混ざらない
   - `--scheme D+DZ --scheme D+DZ+RPS` のように方式も絞れる（`--target` と同じく複数回指定できる。本番の設定にも使える）
4. 本番: `python scripts/packet_loss_sweep.py --config configs/packet_loss_ucf101.yaml`
   （時間がかかるので、ssh で動かすなら tmux の中で。Slurm クラスタでは下の「Slurm クラスタで動かす」を参照）

実行時間について:
- 端末側の符号化（I/P の判定・差分の計算・量子化・エントロピー・パケット分割）は損失条件によらないので、
  クリップごとに (方式, ビット数) ごとに 1 回だけ行い、全ての損失条件・シード（既定の設定で 37 通り）で使い回す。
  以前は損失条件ごとに符号化し直していた。結果は以前の版と完全に一致する（`tests/test_temporal.py` で確認している）。
  ResNet50/layer2 相当の特徴で、CPU 側の処理が約 10 倍速くなる
- 符号化・復号は CPU で行い、GPU は tail だけに使う
- tail が CPU のとき（`devices.tail=cpu`、または GPU が無くて `auto` が cpu になったとき）は、1 クリップの (方式, ビット数) 1 組を
  1 タスクとしてワーカープロセスで並列に処理する。ワーカー数は `--workers N` で決める（既定: ジョブに割り当てられたコア数）。
  各ワーカーは torch を 1 スレッドで動かし、符号化 → 全損失条件の復号 → tail（全損失条件をまとめて 1 回のバッチ）までを行う。
  パケット分割（`entropy_layout`）は 1 パケットずつの Python ループで、スレッドを増やしても速くならないので、プロセスで並列にする。
  集計値への足し込みはメインプロセスがクリップの順に行うので、集計・保存・`--resume` は 1 プロセスのときと同じで、
  同じスレッド数なら結果も一致する（`OMP_NUM_THREADS=1` の 1 プロセス実行とビット単位で一致することを確認している。
  スレッド数が違うと、tail や特徴 MSE の計算が浮動小数点の最後の桁でずれることはある）。
  - メモリはワーカー 1 つあたり、(損失条件の数 × 30 フレーム) 分の特徴と tail の中間の値ぶん要る（resnet50/layer2 で約 1GB）。
    足りなければ `--workers` を減らす
  - tail が cuda / mps のとき、および `--workers 1` のときは、ワーカーを使わず 1 プロセスで順に処理する
  - 使ったワーカー数は起動時に表示され、`meta.json` の `workers` に残る
- D+DZ+RPS で NACK を受けた後のフレームのパケット分割は、量子化インデックスが同じなら損失条件の間で使い回す
- torch の CPU スレッド数は、ジョブに割り当てられたコア数（`os.sched_getaffinity`）を超えないように自動で調整する
  （torch の既定はマシン全体のコア数なので、割り当てが一部だけだとスレッドが多すぎて遅くなる）。
  使ったスレッド数は起動時に表示され、`meta.json` の `cpu_threads` に残る。手動で決めたいときは `OMP_NUM_THREADS=8 python ...`
- GPU が 2 枚あるなら、モデルを分けて 2 プロセスを並列に動かせる（あとで `merge_results.py` でまとめる）。
  速い GPU に重いモデル（vgg16, resnet50）を割り当てる。CPU コアは 2 プロセスで分け合うことになる:

  ```bash
  # モデル名で指定すると、そのモデルの分割点 3 つ全てになる
  python scripts/packet_loss_sweep.py --config configs/packet_loss_ucf101.yaml --target resnet50 --target vgg16 devices.head=cuda:0 devices.tail=cuda:0
  python scripts/packet_loss_sweep.py --config configs/packet_loss_ucf101.yaml --target efficientnet_v2_s --target mobilenet_v2 devices.head=cuda:1 devices.tail=cuda:1
  ```

  どちらが `cuda:0` かは `nvidia-smi` で確認する（`CUDA_DEVICE_ORDER=PCI_BUS_ID` を付けると `nvidia-smi` と同じ番号になる）

時間制限のある計算機（時間を指定して借りる JupyterLab など）では、モデルごと（そのモデルの分割点 3 つ）に別々に実行して、あとでまとめる:

```bash
python scripts/packet_loss_sweep.py --config configs/packet_loss_ucf101.yaml --list-targets   # 番号と名前を確認
python scripts/packet_loss_sweep.py --config configs/packet_loss_ucf101.yaml --target efficientnet_v2_s
python scripts/packet_loss_sweep.py --config configs/packet_loss_ucf101.yaml --target resnet50
python scripts/packet_loss_sweep.py --config configs/packet_loss_ucf101.yaml --target vgg16
python scripts/packet_loss_sweep.py --config configs/packet_loss_ucf101.yaml --target mobilenet_v2
python scripts/merge_results.py runs/packet_loss_ucf101_*_2026* -o runs/packet_loss_ucf101_merged
```

- `--target` にはモデル名・`モデル名/分割点`・番号のどれでも指定できる。モデル名はそのモデルの分割点全て（3 つ）に当たる。複数回付けると、その分だけまとめて実行する
- 結果は `runs/packet_loss_ucf101_<モデル名>_<日時>/` に出る
- `merge_results.py` は、各フォルダの `results` / `gop_curve` を 1 つにまとめる。同じモデルの結果が複数あるときは、新しい実行のほうを使う
- `*.jsonl` はモデル 1 つ分が終わるたびに追記される。途中で止まった実行（CSV が無いもの）でも、終わったモデルの分はまとめられる

途中で止まった（セッションが切れた）実行は、同じフォルダの続きから再開できる:

```bash
python scripts/packet_loss_sweep.py --resume runs/packet_loss_ucf101_resnet50_20261013-120000
```

- 実行中のモデルの途中経過は、クリップ 1 本ごとに `checkpoint.pkl` に保存される（モデルが終わると消える）。
  再開すると、終わったモデルは飛ばし、実行中だったモデルは続きのクリップから計算する。失うのは止まったときに処理中だった 1 本分だけ
- 設定は実行フォルダの `config.yaml` から読むので `--config` / `--target` は要らない（付けても無視される）。
  条件が変わると前回分と混ざるので、上書きできるのは `devices.*` だけ（例: 別マシンで再開するときの `devices.head=cuda`）
- クリップごとの乱数は固定なので、再開しても中断なしで実行したのと同じ結果になる
- 開始時に再開用のコマンドが表示される。何度止まっても同じコマンドで続けられる
- この機能を入れる前の版で作った実行フォルダ（`checkpoint.pkl` なし）も `--resume` できる。終わったモデルは飛ばし、途中だったモデルは最初からやり直す
- 再開したフォルダも、そのまま `merge_results.py` に渡せる

### 研究室の Slurm クラスタで動かす

`scripts/slurm/packet_loss.sbatch` を使うと、配列ジョブで 12 条件（モデルと分割点の組）を別々のジョブとして並列に実行できる（配列 0-11）。
結果は全ての配列のジョブで 1 つのフォルダ `runs/<設定ファイル名>_<配列ジョブ ID>/` に入り、全部終わると自動でまとめと作図まで行う（下の 5）。
GPU パーティション（`-p GPU`）・12 コア・時間制限 2 日（GPU パーティションの上限）で投げる。方式は、python で直接実行するときと同じく設定の `schemes` が全て実行される。絞るときは `SCHEMES="F+Sym D+DZ"` のように名前を並べる（`--scheme` に当たる）。
以下はすべてログインノード上で、リポジトリのトップで行う（ホームは計算ノードと共有されているので、
ログインノードで作った venv・動画・結果がそのままジョブから見える）。

仮想環境は `python3 -m venv` ではなく `scripts/slurm/setup_env.sh`（uv）で作る。ノードごとに OS が違い、`/usr/bin/python3` の
バージョンも違う（ログインノード harp は 3.10、計算ノード glockenspiel は 3.12 など）。システムの python で作った venv は
そのバージョン用にパッケージが入るので、別のバージョンのノードでは `No module named 'torch'` で止まる。
uv は python 自体をホーム（`~/.local/share/uv/python/`、全ノードで共有）に入れるので、どのノードでも同じ python で動く。
ジョブの開始時に、仮想環境の python のバージョンが合わないときや torch が無いときは、原因を表示して止まる（`scripts/slurm/activate_venv.sh`）。

1. 準備（最初の 1 回だけ）:

   ```bash
   bash scripts/slurm/setup_env.sh    # uv で python 3.12 と .venv を作り、パッケージを入れる
   source .venv/bin/activate
   python scripts/slurm/prefetch.py   # 動画 30 本と 4 モデルの学習済み重みを先にダウンロード（ジョブ同士の競合を防ぐ）
   mkdir -p runs/slurm                # ジョブのログの出力先（Slurm は作ってくれない）
   ```

2. 動作確認（target 4 番 = resnet50/layer2 を、クリップ 2 本・シード 1 個で）:

   ```bash
   EXTRA="data.kwargs.num_clips=2 seeds=[0]" sbatch --array=4 scripts/slurm/packet_loss.sbatch
   squeue -u $USER                          # ST が R なら実行中、PD なら待ち
   cat runs/slurm/packet_loss_*_4.out       # 使ったノード・GPU・結果の表
   ```

   `.out` の最初のほうに `CPU スレッド数: 12` と `デバイス: head=cuda, tail=cuda` のように出る。
   スレッド数が 1 なら `-c` が効いていない。
   GRES が未設定なので、GPU は同じノードの他のジョブと共有になることがある（`nvidia-smi` の出力で使用状況が分かる）

3. 本番（12 条件を並列に）:

   ```bash
   sbatch scripts/slurm/packet_loss.sbatch
   tail -f runs/slurm/packet_loss_<ジョブID>_*.err   # 進捗バー
   ```

   結果は `runs/packet_loss_ucf101_<ジョブID>/<モデル名>_<分割点>/`（例 `resnet50_layer2/`）に入る（設定ファイルが
   `configs/packet_loss_ucf101_qfixed.yaml` なら `runs/packet_loss_ucf101_qfixed_<ジョブID>/`）。条件ごとに別のフォルダに書くので、
   ジョブ同士で書き込みがぶつからない。以前の版で作ったモデル名だけのフォルダ（`<モデル名>/`）も、同じ条件ならそのまま再開できる

   ノードの GPU が PyTorch から使えないときは、**CPU では走らせず、そのノードを外して同じジョブを自動で投げ直す**
   （`scripts/slurm/activate_venv.sh`）。CPU だと何倍も遅く、2 日の制限に収まらないことがあるため
   （run 16450 の vgg16 は GPU の使えない xylophone1 に当たって CPU で走り、終わらなかった）。
   例えば NVIDIA ドライバの更新後にノードを再起動していない場合は、`nvidia-smi` が `Driver/library version mismatch` になってこうなる
   （管理者に再起動を頼む）。`.err` に次のように出て、元のジョブはエラーで終わる:

   ```
   エラー: xylophone1 では PyTorch から GPU が使えません（上の nvidia-smi の出力を確認）。
     このノードを外して投げ直します（残り 2 回）: sbatch --parsable --exclude=xylophone1 --export=ALL --array=7 -p GPU scripts/slurm/packet_loss.sbatch
     投げ直したジョブ: 12399（外したノード: xylophone1）
   ```

   - 投げ直したジョブは、同じ番号・同じ設定（`CONFIG` / `SCHEMES` / `EXTRA`）・同じフォルダ（`OUT`）で動く。環境変数は全て引き継ぐ
   - 外したノードは `EXCLUDE_NODES` に溜まっていくので、GPU の使えないノードが複数あっても、同じノードには二度当たらない
   - 投げ直しは 3 回まで（`RESUBMIT_LEFT`、既定 3）。使い切ると、`--exclude` を付けて手で投げ直す方法を表示して止まる
   - 引き継ぐのは番号・パーティション・外したノード・環境変数だけ。sbatch のコマンドラインで付けたオプション（`-c` `-t` `-w` など）は
     引き継がず、ジョブスクリプトの `#SBATCH` の既定値に戻る
   - 投げ直したジョブも、GPU の確認が通ったら、元の配列ジョブと自分が終わってから動くまとめ用のジョブを投げる（下の 5）。
     まとめ用のジョブどうしは `flock` で 1 つずつ順に動き、何度やっても同じ結果になるので、
     元の配列ジョブのまとめが先に動いて一部だけになっても、最後のまとめで全条件がそろう
   - CPU で続けてよいときは `ALLOW_CPU=1`（tail も CPU になり、`-c` のコア数（12）のワーカープロセスで並列に処理する）
   - 最初から外しておきたいノードがあれば `--exclude` を付けて投げる。各ノードで GPU が使えるかは `srun` で確かめられる:

   ```bash
   srun -p GPU -w <ノード名> nvidia-smi                         # GPU の一覧が出れば使える
   sbatch --exclude=<ノード名> scripts/slurm/packet_loss.sbatch   # 複数外すときは --exclude=<ノード名1>,<ノード名2>
   ALLOW_CPU=1 sbatch scripts/slurm/packet_loss.sbatch           # GPU が使えないノードでも CPU で続ける
   ```

4. 2 日の制限で切れた（`.err` に `DUE TO TIME LIMIT`）り、ノードの不調で失敗したりしたら、同じフォルダを `OUT=` で指定して、同じ番号で投げ直す:

   ```bash
   OUT=runs/packet_loss_ucf101_12345 sbatch --array=7 scripts/slurm/packet_loss.sbatch
   ```

   その条件のフォルダが既にあれば続きから再開する（設定はそのフォルダの config.yaml を使い、`CONFIG` / `SCHEMES` / `EXTRA` の key=value は無視する）。
   まだ無ければ最初から計算する。投げ直した分が終わると、まとめも自動でやり直す。
   番号は今の設定の番号（`--list-targets`）。以前の 4 条件の設定で作ったフォルダ（例 run 16450）を 12 条件の設定で再開するときは、
   番号が変わっている（resnet50/layer2 は以前 1、今は 4）ので注意する。違う番号を付けると、別の条件のフォルダが新しくできる
   以前の形式（`runs/<実験名>_<モデル名>_<日時>/`）の実行フォルダは、これまでどおり `RESUME=<実行フォルダ>` で再開する

5. まとめと作図は自動で行う。配列の中で番号が一番小さいジョブが、配列のジョブが全て終わってから動くジョブ
   （`scripts/slurm/packet_loss_merge.sbatch`, `--dependency=afterany`）を投げ、次を作る:

   ```
   runs/packet_loss_ucf101_<ジョブID>/
   ├── efficientnet_v2_s_features_3/ … mobilenet_v2_features_17/   条件ごとの実行フォルダ（12 個。--resume もこのまま使える）
   ├── results.csv, gop_curve.csv（と .jsonl）                       全条件分をまとめたもの
   ├── sources.txt                                                  各条件をどのフォルダから取ったか
   └── figures/                                                     packet_loss_plot.py の図と summary.md（条件は論文の略称 Eff-S4, RN-L2 などで表し、論文の順に並べる）
   ```

   - 失敗・時間切れの条件があっても、終わった分だけでまとめる
   - 自動でまとめたくないときは `NO_MERGE=1`。計算ノードから sbatch を投げられない場合は、`.out` に警告が出るので手動でまとめる。
     手動でまとめるときは（ログインノードで実行してよい）:

     ```bash
     python scripts/merge_results.py --group runs/packet_loss_ucf101_<ジョブID>
     python scripts/packet_loss_plot.py runs/packet_loss_ucf101_<ジョブID>
     ```

   - 別々に投げた実行フォルダをまとめるときは、これまでどおり `python scripts/merge_results.py <フォルダ...> -o <出力先>`

- 設定ファイルは `CONFIG=configs/packet_loss_ucf101_quick.yaml` で変えられる（quick は target が 2 つなので `--array=0-1`）
- 設定ファイルの target の数が 12 でないときは、`--array` をその数に合わせる（qfixed は 4 つなので `--array=0-3`）
- 実行されるコマンドは `DRY_RUN=1 SLURM_ARRAY_TASK_ID=4 bash scripts/slurm/packet_loss.sbatch` で確認できる
- 他の環境変数（`EXTRA` / `SCHEMES` / `OUT` / `NO_MERGE` / `VENV` / `ALLOW_CPU`）はスクリプトの先頭のコメントを参照
  （`EXCLUDE_NODES` / `RESUBMIT_LEFT` は `scripts/slurm/activate_venv.sh` の先頭）

使う動画（`selection: paper`、`src/splitcomp/data/ucf101.py` の `PAPER_CLIPS`）:
- 論文の著者から提供された 30 本（動画名・開始フレーム・総フレーム数の参考値）。論文の実験と同じ入力になる
  - 各動画の**開始フレーム（0 始まり）から連続 30 フレーム**を使う（間引きなし・リサンプリングなし。25fps と 29.97fps が混在）
  - 前処理: RGB → 縦横比を無視して 224×224 にバイリニア補間（アンチエイリアスなし。`cv2.resize` の INTER_LINEAR 相当）
    → 255 で割る → ImageNet の平均・標準偏差で正規化
  - 読み込み時に総フレーム数を著者の参考値（OpenCV で読んだ値）と照合し、違えば警告を出す
    （デコーダの違いでフレームの対応がずれている可能性があるため。PyAV では 30 本とも一致する）
  - 15fps（`frame_step: 2`）では開始フレームから 60 フレーム必要で、5 本（Shotput_g12_c06, BabyCrawling_g02_c02,
    TennisSwing_g18_c02, Lunges_g15_c02, CuttingInKitchen_g02_c03）は末尾を超えるので除外し、25 本で計算する
  - デコード結果のキャッシュ（`data/UCF-101/.cache/`）は名前に開始フレームと前処理を含む。以前の版のキャッシュ
    （`*_T30_s1_224_u8.pt` の形）はもう使わないので、消してよい
- `selection: random` にすると、`seed` で選んだ別のクリップの組で頑健性を確かめられる

モデル:
- GoP（`gop` フレーム）の先頭が I フレーム（特徴を対称量子化）、残りが P フレーム
- P フレームで送るもの: FD は特徴そのもの、DwD は真の差分、DPCM は予測残差
- 量子化インデックスは、全ての方式で常にパケットごとに独立した適応算術符号でエントロピー符号化し、
  MTU に収まるだけ詰める（`splitcomp.temporal.packet.entropy_layout`。学習用の `train_restorer.py` も同じ）
  - 各パケットの先頭で頻度表を初期化する（全 2^b 記号のカウントを 1 から始める Laplace 推定）ので、
    付加情報なしでパケット単体で復号でき、ロスしたパケットの要素だけが欠ける。
    パケットをまたいで符号化すると 1 パケットのロスでフレーム全体が壊れるので、そうはしない
  - 実際のビット列は作らず、符号長を閉じた式で正確に計算して詰める。
    ヘッダは 21 バイト（フレーム番号・種類・連番・パケット数・オフセット・q・要素数）、符号の終端として 2 バイトを足す
  - パケット数はフレームの中身で変わる（dead-zone 量子化の P フレームなどは少なくなる）。そのため、同じパケット損失率でも
    フレーム内で欠ける要素の割合やロスの分布が方式ごとに違う
  - 以前の版（b ビット固定長で詰めていた）の結果とは、`packets_per_frame` / `bytes_per_frame` とロスのパターンが違うので、
    ロスありの一致率は直接比べられない（ロスなしの一致率は同じ）
- 損失モデル（`losses`）: `bernoulli` / `gilbert`（単純 Gilbert モデル。`burst_len`）/ `frame`（メイン実験は `bernoulli` と `gilbert` だけ）
  - `gilbert` は以前 `gilbert_elliott` という名前でした（中身は同じ）。以前の名前も設定で使え、古い結果は `packet_loss_plot.py` が `gilbert` として読みます。
    ただし Bad では必ず落ちる 2 状態なので、各状態の中でも確率で落ちる本来の Gilbert-Elliott モデルではありません
- パケットへの詰め方（`shuffle`。既定 `true`）: Itahara et al. (GLOBECOM 2021) にならい、要素の順番をランダムに並べ替えてから
  パケットに詰める。1 パケットのロスで欠ける要素が全てのチャネル・位置に散らばり、パケットロスが要素ごとの欠損に近づく
  （`false` だと 1 パケット ≒ 数チャネル分の連続した領域なので、ロスでそのチャネルがまるごと欠ける）。
  論文の「欠けた要素を 0 にして 1/(1−p) 倍」は tail を dropout 付きで再学習するのが前提なので、ここではしない（補い方は下の `concealment`）。
  H264 はスライス単位で落とすので、`shuffle` は効かない。以前の版（並べ替えなし）の結果とは、ロスありの一致率と送信量が少し違う
- 届かなかった要素は `concealment` で補う。`hold` は直前の値（P フレームでは差分 0 と同じ）、`zero` は 0
- 端末はロスを知らない。そのため DPCM では、ロスによる端末とクラウドの状態のずれが次の I フレームまで残る

出力:
- `results.csv`: 条件（モデル × 方式 × ビット数（H264 は QP）× 損失）ごとに、`agreement`（量子化・ロスなしの元モデルとの
  top-1 一致率）、`agreement_ci95`、`agreement_drop`（同じ方式のロスなしとの差）、`feature_mse`、
  `loss_rate`（実際のパケット損失率）、`packets_per_frame`、`bytes_per_frame`、`entropy_bpe`、`coding`
  - `bytes_per_frame` は、パケットごとに適応算術符号で符号化したときに実際に送るバイト数（ヘッダ込み）。
    `coding` は符号化の種類（今は常に `adaptive_ac`。`packet_loss_plot.py` が古い固定長の結果と見分けるのに使う）
  - `entropy_bpe` はフレーム全体の 0 次エントロピー [bit/要素] で、理想的なエントロピー符号化の参考値。
    パケットごとに符号化すると、ヘッダ・終端・パケットごとの頻度表の学習の分だけ `entropy_bpe × 要素数 / 8` より大きくなる
- `gop_curve.csv`: GoP 内の位置ごとの `agreement` / `feature_mse`。ロスの伝搬が見える

図と要約表は `packet_loss_plot.py` で作れる（`pip install -e ".[analysis]"` が必要）。上の 2 つから、
損失率ごとの一致率・DPCM と FD の差・GoP 内の伝搬などの PNG と `summary.md` を `<実行フォルダ>/figures/` に書き出す:

```bash
python scripts/packet_loss_plot.py runs/packet_loss_ucf101_merged
```

#### BD-rate / BD-agreement（D+DZ を基準にした rate–agreement の比較）

`packet_loss_plot.py` は、方式ごとの rate–agreement 曲線（横軸 = 送信量 `rate_kb_per_frame`、縦軸 = 一致率。
点 = ビット数、H264 は QP）の差を、Bjøntegaard Delta で 1 つの数値にまとめる。基準（anchor）は **D+DZ**
（`packet_loss_plot.py` の `ANCHOR`）で、条件（モデルと分割点）× 損失条件ごとに、同じ損失条件の D+DZ と比べる。

- **BD-rate [%]**: 同じ一致率を得るのに要る送信量の平均の増減。負なら D+DZ より少ない送信量で済む。
  一致率を横軸、log(送信量) を縦軸に補間して、両曲線の一致率が重なる区間で平均差 Δ を取り、`(exp(Δ) − 1) × 100`
- **BD-agreement [pt]**: 同じ送信量での一致率の平均の差（パーセントポイント）。正なら D+DZ より良い。
  log(送信量) を横軸に補間して、送信量が重なる区間で平均する
  一致率（`agreement`）は量子化・ロスなしの元モデルとの top-1 一致率で、正解ラベルに対する精度（accuracy）ではないので、BD-accuracy ではなく BD-agreement と呼ぶ。
- 補間は PCHIP（区分 3 次エルミート補間。JVET CTC の新しい BD 計算と同じ考え方）。元の Bjøntegaard の 3 次多項式と違い、
  点が 2〜3 個でも使え、点の間で波打たない。scipy に依存しないよう numpy で実装している
- BD-rate では、送信量が少ない点より一致率が上がらない点（ビット数を上げても頭打ちの点）を除いてから補間する
  （一致率を横軸にするには、一致率が送信量に対して増える必要があるため）
- 計算できない組は空欄（CSV では NaN）: 点が 2 個未満（ビット数が 1 つだけの実験や、BD-rate で頭打ちの点を除いた後）、
  BD-agreement で同じ送信量の点がある、または 2 曲線の範囲が重ならない
  （例: VGG-16 のロスなしでは F+Sym の一致率の最高値が D+DZ の最低値より低いので、BD-rate は出ず BD-agreement だけ出る）
- D+DZ+RPS・ARQ はロスなしでは D+DZ と同じ送信になるので、ロスなしの行は 0 になる

結果は `figures/summary.md` の「D+DZ を基準にした BD-rate / BD-agreement」の節（損失の系列ごとの表。Gilbert はバースト長ごと。末尾に、計算できた条件だけの単純平均の行と、その件数「計算できた数/条件数」の行）と、
`figures/bd_vs_D+DZ.csv`（列: `model, loss, loss_model, loss_p, burst_len, loss_family, scheme, num_points, bd_rate, bd_agreement, side`）に出る。
`side` は、BD-rate の補間に使う点で一致率の範囲が D+DZ と重ならないときの向き（`above` = その方式の最低の一致率が D+DZ の最高以上、`below` = その逆、重なれば空）。
`loss_family` は損失の系列（`bernoulli` / `gilbert(L=4)` のように Gilbert はバースト長ごと / `frame`）で、表と図はこの系列ごとに分ける。
`num_points` は比べた方式の点の数（BD-rate で頭打ちの点を除く前）。ロスなしの行の `loss_model` は設定どおり（通常 `bernoulli`）。
損失率の高いところでは平均に使えた条件が少ないことがあるので、「件数」の行も合わせて見ること。

##### 条件を平均したまとめ（卒論の本文用）: `bd_summary.png` / `bd_summary.md` / `rate_vs_agreement_mean.png`

12 条件 × 損失条件 × 方式の図を全部並べると多すぎるので、条件について平均したまとめも出す。
損失ありの主な指標は **BD-agreement**、BD-rate はロスなし（圧縮効率）だけに使う。

- 損失ありの BD-rate は、D+DZ がロスの伝搬で一致率が頭打ちになり、ほかの方式の一致率の範囲と重ならない組が多い
  （例: Gilbert p=0.1 で D+DZ+RPS+ANY の 2 bit の一致率が D+DZ の 8 bit より高い）。計算できた条件だけで平均すると、
  大きく勝った条件を捨てた偏った値になる。BD-agreement は送信量の範囲が重なればよいので、ほぼ全ての組で計算できる
- BD-agreement の注意: 送信量（対数）が D+DZ と重なる区間だけで平均するので、比べる区間は方式によって違う
  （F+Sym は送信量が多く、D+DZ の範囲の高い側だけで比べる）
- `bd_summary.png`: 横軸 = 損失率（等間隔に置く）、縦軸 = D+DZ 基準の BD-agreement の条件平均、帯 = 条件間の 95% 信頼区間（t 分布）、
  列 = 損失の系列（Bernoulli / Gilbert のバースト長ごと）
- `bd_summary.md`: BD-agreement の平均 ± 標準偏差（損失あり）、ロスなしの BD-rate、参考として損失ありの BD-rate
  （「平均（計算できた数/条件数）」に、D+DZ を一致率の全域で上回った条件数 ↑k・下回った条件数 ↓k を付ける）。
  各行で最も良い平均を太字にする（全条件で計算できた方式だけ）
- `rate_vs_agreement_mean.png`: 送信量を 1 要素あたりのビット数（送信量 × 8 / 特徴の要素数）にそろえ、(方式, ビット数) ごとに
  条件について平均した rate–agreement 曲線。パネルはロスなし・Bernoulli p=0.05・Gilbert p=0.05（L=3 があれば L=3）。
  その損失条件で全ての条件がそろっている点だけを使う

```python
import pandas as pd
df = pd.read_csv("runs/<実行ディレクトリ>/results.csv")
# 損失モデル（Gilbert はバースト長も）ごとに分ける（混ぜると、同じ loss_p の Bernoulli と Gilbert、L の違う Gilbert の行が平均されてしまう）。
# loss_p = 0 の行は基準として入れる
df["family"] = df.loss_model + df.burst_len.map(lambda b: "" if pd.isna(b) else f"(L={b:g})")
for m in sorted(df.loc[df.loss_p > 0, "family"].unique()):
    sub = df[(df.family == m) | (df.loss_p == 0)]
    print(f"\n== {m}")
    print(sub.pivot_table(index=["model", "bits", "loss_p"], columns="scheme", values="agreement").round(3))
```

確認ポイント:
- `loss_p = 0` の行は、論文 Table 8 の FD / DPCM の値とおおむね一致するはず（クリップの選び方の違いで多少ずれる）
- D+DZ（DPCM）が F+Sym（FD）を下回り始める損失率
- `gop_curve.csv` で、ロス後に誤差が GoP の終わりまで残るか
- `gop` を短くしたとき（`gop=10` など）の、ロス耐性と送信量のトレードオフ

### ロス補修 net（D+DZ+R）

Itahara et al. (2021) は、パケットロスを模擬しながら DNN を再学習してロスへの耐性を得ています。
D+DZ+R は再学習をしない代わりに、**クラウド側で復号のあと・tail の前**に小さな CNN（`splitcomp.temporal.restore.LossRestorer`）を挟みます。

- P フレームでロスが起きたときだけ動く。入力は「前フレームの復元特徴 f̂_{t−1}」「今のフレームの復元特徴（欠けた要素は hold で埋めたもの）」「届いたマスク」
- 全てのチャネルで同じ重みを使う（1 チャネル = 1 サンプル）。そのため 1 つのモデルで学習した net を、
  チャネル数・空間サイズの違う他のモデル・分割点にもそのまま使える。チャネル間の情報は、届いた要素の差分を
  チャネル方向に平均した「どこが動いたか」のマップ（チャネル数によらない）として渡す
- head / tail は固定のまま。学習の目的は特徴の MSE（「ロスがなかったときの復元特徴」との差）だけで、tail もラベルも使わない（タスク非依存）
- 補った値は復号器の状態（次のフレームの基準）にもなるので、DPCM のずれの伝搬も減る
- 最後の層は 0 で初期化するので、学習前は D+DZ と全く同じ結果になる。ロスがない条件でも D+DZ と同じ結果になる

手順:

1. 学習する（既定は resnet50/layer2 の特徴で学習。動画は公式 split 1 の train 側 g08–g25 から（評価用の 30 本 `PAPER_CLIPS` は除いて）
   101 クラス × 2 本を自動でダウンロードする。約 100MB）

   ```bash
   # 動作確認（クリップ 4 本・1 エポック）
   python scripts/train_restorer.py --config configs/train_restorer_ucf101.yaml data.kwargs.num_clips=4 data.kwargs.clips_per_class=1 val_clips=1 epochs=1 save_to=null
   # 本番。重みは runs/train_restorer_ucf101_<日時>/restorer.pt と checkpoints/restorer_resnet50_layer2.pt に保存される
   python scripts/train_restorer.py --config configs/train_restorer_ucf101.yaml
   ```

   エポックごとに `results.csv` に `train_loss` と、検証クリップでの復号誤差（ロスなしの復元特徴に対する相対誤差）
   `val_rel_err`、hold だけの場合の `val_rel_err_hold`、その比 `val_ratio`（1 未満なら hold より良い）が出る。
   検証の誤差が最も小さかったエポックの重みが残る

2. 評価する。メイン実験の設定には D+DZ+R が入っていないので、`configs/packet_loss_ucf101.yaml` の `schemes` に
   `- {name: D+DZ+R, scheme: dpcm, p_quant: dz, restorer: checkpoints/restorer_resnet50_layer2.pt}` を足す
   （`restorer:` に重みのパス。設定ファイルのコメントにも同じ行がある）

   ```bash
   python scripts/packet_loss_sweep.py --config configs/packet_loss_ucf101.yaml
   ```

   D+DZ と D+DZ+R は符号化が同じなので、符号化は 1 回だけ行って使い回す

確認ポイント:
- 学習に使ったモデル（resnet50）と、使っていないモデル（efficientnet_v2_s / vgg16 / mobilenet_v2）での、D+DZ からの改善の差（汎用性）
- 改善が大きいのはどの損失モデルか（既定の `shuffle: true` では欠けた要素が散らばるので、同じチャネルの周りの要素から推定しやすい。
  `shuffle: false` では 1 パケットのロスで数チャネル分がまるごと欠けるので、他のチャネルの動きからどれだけ推定できるかが効く。
  学習と評価で `shuffle` を合わせること）
- 学習時の損失（`losses`）に入れていない損失率・バースト長への汎化
- 複数のモデルで学習した net（`targets` に複数書く）との比較

### 多系列 DPCM（D+DZ+S2 / D+DZ+S5）

D+DZ は P フレームが直前のフレーム f̂_{t−1} を参照するので、端末がロスを知らない条件では 1 回のロスが
次の I フレームまで GoP 内の全フレームに伝搬します。多系列 DPCM では、P フレームの参照先を **n フレーム前** f̂_{t−n} にします。
フレームは GoP 内の位置 t mod n で n 本の独立な系列に分かれ、ロスはそのフレームが属する系列（GoP の 1/n）にしか伝搬しません。

参照の構造（n = 2, GoP = 6 の例。矢印は「参照される ← 参照する」）:

```
0(I) ← 1
0(I) ← 2 ← 4        系列 0（偶数フレーム）
   1 ← 3 ← 5        系列 1（奇数フレーム）
```

- I フレームは GoP 先頭の 1 枚だけ。GoP 内の位置 1..n−1 は I フレームを参照する（参照フレーム = max(t − n, GoP 先頭)）。
  I フレームを失うと、今まで通り GoP 全体に影響する
- P フレームでロスした要素の hold は参照フレームの f̂_{t−n} で埋める（差分 0 とみなす）。I フレームのロスは直前の f̂_{t−1} で埋める
- 代わりに参照が時間的に遠くなるので差分が大きくなる。量子化の範囲 R はフレームごとに差分から決めるので、
  同じビット数ではステップ q が広がって量子化誤差が増える（dead-zone で 0 になる要素も減るので、エントロピー・送信量も変わりうる）。
  n = 1 が通常の D+DZ（結果も完全に一致する）
- 設定は方式の `streams: n`（`configs/packet_loss_ucf101.yaml` に D+DZ+S2 / D+DZ+S5 がある）。
  `TemporalEncoder(..., streams=n)` を直接使ってもよい（復号器は各フレームの `ref` を見るので n を知らなくてよい）
- 結果の `streams` 列に系列数が入る。restorer（D+DZ+R）と組み合わせると prev に f̂_{t−n} が渡るが、
  学習は n = 1 で行っているので既定では組み合わせていない

```bash
python scripts/packet_loss_sweep.py --config configs/packet_loss_ucf101_quick.yaml --scheme D+DZ --scheme D+DZ+S2 --scheme D+DZ+S5
```

確認ポイント:
- ロスなしでの代償: `no_loss` の `agreement` / `feature_mse`（量子化誤差の増加）と `entropy_bpe` / `bytes_per_frame` を D+DZ と比べる
- ロス耐性: `agreement_drop` が D+DZ よりどれだけ小さいか。F+Sym（ロスが伝搬しない）にどこまで近づくか
- `gop_curve.csv` で GoP 内の位置ごとの劣化の様子（D+DZ のような後半ほどの悪化が緩やかになるか）
- バースト（Gilbert）では連続するフレームが別の系列に入るので、1 系列あたりのロスが分散される効果がどれだけあるか

### D+DZ+RPS / D+DZ+RPS3（RPS: Reference Picture Selection）: 壊れたフレームの番号だけを返す参照フレーム選択

仕組みの詳しい解説（具体例・実測例・前提）は [rdc.md](rdc.md) を参照。

D+DZ+RPS は動画符号化の RPS（Reference Picture Selection, NACK モード）を応用したもの。D+DZ は端末がロスを知らないので、ロスが次の I フレームまで伝搬します。
D+DZ+RPS では、クラウドが **壊れたフレームの番号だけ** を NACK として端末に返します（届いたフレームには何も返さない）。
どのフレームを壊れたとみなすかは NACK ポリシー `nack` で決まります。D+DZ+RPS は既定の F5 で、**そのフレームで欠けた要素が 5% を超えたら** NACK します。
1 パケットでも落ちたら NACK する元の形は D+DZ+RPS+ANY（`nack: any`）です（下の「NACK を返す条件」を参照）。以下の説明と例は、分かりやすさのため D+DZ+RPS+ANY で書いています。
端末は NACK を受け取ったら、それ以降のフレームを **クラウド側で壊れていないフレーム** を参照して符号化するので、
伝搬は NACK が届くまでの数フレームで止まります。返すのは壊れたフレームの番号（数バイト）だけなので、端末→クラウドの送信量は増えません。

例（d = 2, フレーム 3 が壊れた場合。矢印は「参照される ← 参照する」）:

```
0(I) ← 1 ← 2 ← 3(ロス) ← 4          3 の NACK は 5 を符号化する前に届く（3, 4 はずれたまま）
               2 ← 5 ← 6 ← ...      5 は壊れていない最新の 2 を参照する → 5 以降は元に戻る
```

- フィードバック遅延 `feedback_delay: d` [フレーム]: フレーム t の NACK はフレーム t + d を符号化する前に端末に届く
  （遅れはフレーム数だけで表し、帯域・遅延は扱わない）。フィードバック路ではロスは起きないとする（NACK は小さいので冗長に送れる前提）
- 端末は「NACK されたフレーム、または参照先が壊れたフレーム」を壊れたとみなす（参照関係は端末が知っているので伝搬も端末で計算できる）。
  NACK がまだ来ていないフレームは無事とみなす（ACK を返さないので楽観的）
- 参照の選び方: 通常の参照（max(t − n, GoP 先頭)）以前で無事な最新のフレーム → 無ければ t より前で無事な最新のフレーム →
  それも無ければ（GoP 先頭の I フレームが壊れたとき）そのフレームを I フレームにする（送信量は実際の I フレーム分で数える）
- 参照先 t − ref はパケットヘッダの「種類」u8 の残り 7 ビットに入れる想定なので、ヘッダは増えない
- ロスがなければ D+DZ と全く同じ符号化・結果になる。多系列（`streams`）や restorer（`restorer`）とも組み合わせられる
- 設定は方式の `rdc: true` と `feedback_delay: d`（`configs/packet_loss_ucf101.yaml` に D+DZ+RPS（d=1）/ D+DZ+RPS3（d=3）がある）。
  Python からは `TemporalEncoder(..., rdc=True)` を作り、NACK を `enc.nack(t)` で渡す（復号器は各フレームの `ref` を見るので変更不要）
- 端末の符号化がロスに依存するので、D+DZ+RPS だけは損失条件ごとに符号化と復号を交互に行う（`rdc_clip`）。
  今の GoP で NACK を受ける前のフレームはフィードバックなしと同じ符号化なので、そのパケット分割を使い回す（結果は完全に一致する）。
  それでもロスの多い条件では D+DZ より時間がかかる
- 結果の列: `rdc`, `feedback_delay`, `nacks_per_frame`（1 フレームあたりの NACK 数 = フィードバックの量。1 つ = フレーム番号 u32）,
  `forced_intra_per_frame`（参照できる無事なフレームが無く I フレームにした回数）

```bash
python scripts/packet_loss_sweep.py --config configs/packet_loss_ucf101_quick.yaml --scheme D+DZ --scheme D+DZ+RPS --scheme D+DZ+RPS3
```

確認ポイント:
- `no_loss` で D+DZ と `agreement` / `bytes_per_frame` が一致すること（ロスがなければ代償なし）
- ロス耐性: `agreement_drop` が D+DZ よりどれだけ小さいか、d = 1 と d = 3 の差（フィードバックが遅いほど伝搬が長い）
- 送信量: 参照が古くなると差分が大きくなるので、ロスありでは `bytes_per_frame` が D+DZ より少し増えうる。強制 I フレームの分も含まれる
- `gop_curve.csv` で、ロス後の劣化が d フレームで回復しているか

#### NACK を返す条件（NACK ポリシー。D+DZ+RPS+KI / D+DZ+RPS+C5 など）

D+DZ+RPS+ANY は「パケットが 1 つでも落ちたフレーム」を NACK します。1 フレームのパケット数が多い分割点では、これが裏目に出ます。
たとえば RN-L1 は P フレームで約 60、I フレームで約 160 パケットあり、p=0.05 ではほぼ全フレームが NACK されます。
GoP 先頭の I フレームまで壊れて参照できるフレームが無くなり、97% のフレームを I フレームで送り直していました（送信量 2.8 倍）。
そこで、少しのロスは許容する（NACK しない）条件を方式の `nack` で選べるようにしています（`src/splitcomp/temporal/nack.py`）。
NACK しなかったロスは concealment（hold）で補ったまま、端末からは無事なフレームとして参照され続けます（小さなずれを許容する）。

| 名前 | 設定 | NACK する条件 |
|---|---|---|
| D+DZ+RPS | 既定（`nack: frame`、しきい値 0.05） | そのフレームで落ちた要素の割合が 5% を超えたら（以前の D+DZ+RPS+F5。NACK ポリシーの比較で最良）。どの設定でも D+DZ+RPS はこれ |
| D+DZ+RPS+ANY | `nack: any` | 1 パケットでも落ちたら（元の D+DZ+RPS。2026-12-19 までの既定） |
| D+DZ+RPS+KI | `nack: keep_i` | I フレームは必ず許容し、P フレームは 1 パケットでも落ちたら。I フレームが常に参照先に残る |
| D+DZ+RPS+ANY+NI | `nack: any`, `rdc_fallback: ref` | any に、参照できる無事なフレームが無いとき、I フレームにせず通常の参照先（直前）を参照する（端末側の別解） |
| D+DZ+RPS+N1 / N3 | `nack: count`, `nack_threshold: 1 / 3` | 落ちたパケット数がしきい値を超えたら |
| D+DZ+RPS+F2 / F10 / F20 | `nack: frame`, `nack_threshold: 0.02 / 0.1 / 0.2` | そのフレームで落ちた要素の割合がしきい値を超えたら（許容するパケット数がパケット数に比例する）。5% は D+DZ+RPS |
| D+DZ+RPS+NI / F10+NI | `rdc_fallback: ref`（F10+NI は `nack: frame`, `nack_threshold: 0.1` も） | D+DZ+RPS（F5）/ F10 に、参照できる無事なフレームが無いとき I フレームにしない NI を組み合わせる |
| D+DZ+RPS+C5 / C10 | `nack: chain`, `nack_threshold: 0.05 / 0.1` | 参照の連鎖に沿って足した欠損率 D(t) = D(参照先) + 欠損率(t) がしきい値を超えたら。許容したずれの積み重なりを抑える |
| D+DZ+RPS+E | `nack: estimate`, `nack_threshold: 0.5`, `nack_window: 3` | 最初の 3 フレームでパケット損失率 p̂ を推定（その間は keep_i と同じ）。以降は、無傷で届く確率 (1 − p̂)^k が 0.5 未満なら許容（NACK しても無傷のフレームはほとんど得られない）、0.5 以上なら 1 パケットでも落ちたら |
| D+DZ+RPS+EB | `nack: excess`, `nack_threshold: 2`, `nack_window: 3` | 同じく p̂ を推定し、落ちたパケット数が k·p̂ + 2·√(k·p̂(1 − p̂)) を超えたら（バーストなど想定より多いロスだけ） |
| D+DZ+RPS+M1 | `nack: damage`, `nack_threshold: 0.01` | 届いた値から推定した特徴の相対誤差を参照の連鎖に沿って足し、1% を超えたら（欠けた量ではなく影響で判断） |
| D+DZ+RPS+Q30 / Q50 / Q70 | `nack: quantile`, `nack_threshold: 0.3 / 0.5 / 0.7` | それまでの全パケットから損失率 p̂ を推定し続け、落ちたパケット数が二項分布 Bin(k, p̂) の q 分位点を超えたら（しきい値がロス率に追従する） |
| D+DZ+RPS+RDO（RDO50 / RDO200） | `nack: rdo`, `nack_calibration: runs/nack_calibration`（`nack_threshold: 0.5 / 2`） | NACK したときの精度の得が送信量の損を上回ったら。両者を BD-rate の交換レート μ で比べる（RD 最適化。下の「D+DZ+RPS+RDO」） |
| D+DZ+RPS+RDO-D | `nack: rdo_d` | D+DZ+RPS+RDO の校正なし版。得を特徴の誤差で測り、交換レートもその場で求める（下の「D+DZ+RPS+RDO-D」） |

- k はそのフレームのデータパケット数です。クラウドはシーケンス番号から、落ちたパケットの数と割合を知っている前提です。
- `nack_window` は p̂ を推定するフレーム数です。省くとポリシーの既定になります（estimate / excess は 3、quantile は `null`）。
  `null` にすると、最初のフレーム以降の全フレームで p̂ を推定し続けます。
- D+DZ+RPS+Q（quantile）は、frame の固定しきい値（5% など）の弱点を補うための方式です。固定しきい値は、最適な値がロス率に依存します。
  ロス率がとても低いと 5% を超えるフレームが無く D+DZ と同じに、とても高いとほぼ全フレームが超えて D+DZ+RPS+ANY と同じになります。
  quantile は次のように動きます。
  - ロス率が低い（k·p̂ ≪ 1）と、分位点が 0 になり、1 パケットでも落ちたら NACK します（D+DZ+RPS+ANY。参照し直す無事なフレームが十分ある）。
  - ロス率が高いと、そのロス率で普通に起きる程度のロスは許容し、普通より多く落ちたフレームだけを NACK します。
  - q は「どこまでを普通とみなすか」の割合で、ロス率によりません。落ちた数が本当に二項分布に従うなら、
    NACK されるフレームは高々 1 − q の割合です（離散分布なので、ロス率が低いとずっと少なくなります）。
  - 最初のフレームだけは I フレームを許容します。
    p̂ = 0 の間は分位点 0 のまま使います（keep_i には戻しません）。
  - 結果を読むときの注意: p̂ はクリップ（30 フレーム）ごとに推定し直します。低ロスでパケット数の少ない条件では
    p̂ = 0 の時間が長く、D+DZ+RPS+ANY とほぼ同じになります。バーストロス（Gilbert）では二項分布の仮定が崩れるので、分位点が低めに出て
    NACK が多くなりやすくなります。
- **どの設定でも `D+DZ+RPS` / `D+DZ+RPS3` は既定の F5**（`nack` を書かない）です。1 パケットでも落ちたら NACK する元の形は
  `D+DZ+RPS+ANY`（`nack: any` を明示）と呼びます。ほかのポリシーの名前（+KI / +F10 / +NI など）も、既定の F5 からの違いを表します。
  これは tests/test_config.py の `test_rps_is_f5_in_every_config` で確かめています。
- 2026-12-19 より前の結果（方式名 RDC / RDC+F5 など、さらに古い D+DZ+PRS など）は、当時の既定が any だったので、読み込むときに
  `RDC` → `D+DZ+RPS+ANY`、`RDC+F5` → `D+DZ+RPS`、`RDC+NI` → `D+DZ+RPS+ANY+NI`、`RDC+F5+NI` → `D+DZ+RPS+NI` のように読み替えます。
  `nack` の無い古い実行フォルダを `--resume` すると、当時の動作どおり `any` として読みます。
- D+DZ+RPS+E / EB は、推定した p̂ が 0（推定に使ったパケットが 1 つも落ちていない）の間は D+DZ+RPS+KI と同じに動きます。
  また、許容すると決めたフレームはどれだけ欠けていても許容するので、許容したずれの累積に上限がありません（chain / damage との違い）。
- D+DZ+RPS+M1 の誤差の推定は、欠けた要素を参照先・直前の f̂ で補う `concealment: hold` が前提です。hold 以外や restorer とは組み合わせられません。
- any 以外のポリシーは、参照先をたどると NACK 済みのフレームがあるフレームには NACK を送りません。端末が自分で壊れたと推論できるので、重複を省きます。
  any は元の形（D+DZ+RPS+ANY）と結果を一致させるため、落ちたフレームすべてに NACK を送ります。
- D+DZ+RPS+RDO は校正値が要ります。先に `scripts/nack_calibrate.py` を実行してください（下の「D+DZ+RPS+RDO」）。
- 結果の列: `nack`, `nack_threshold`（実際に使ったしきい値。設定で省いたときはポリシーの既定値）, `nack_window`, `rdc_fallback`。
  効果は `forced_intra_per_frame`（I フレームで送り直した割合）と `bytes_per_frame` で見ます。

比較用の設定は `configs/packet_loss_ucf101_nack.yaml` です。条件は、パケット数の違う RN-L1 / RN-L2 / VGG-16 / Eff-S4 の 4 つです。
方式は D+DZ・D+DZ+RPS と上の全手法、ビット数は 2〜8、損失は Bernoulli と Gilbert（L = 4）の 0.01 / 0.05 / 0.1 です（メイン実験の損失条件の部分集合）。

設定ファイルの決まり:
- `packet_loss_ucf101_nack.yaml` には NACK ポリシーの**全方式**を登録します。新しい方式を作ったら、まずここに足します。
- 方式や条件を絞った小さな実験は `packet_loss_ucf101_nack_<目的>.yaml` として作り、`base: packet_loss_ucf101_nack.yaml` で
  schemes などだけを置き換えます。方式の名前と設定は nack と同じにします（`tests/test_nack.py` で確かめています）。
- `packet_loss_ucf101_nack_tune.yaml`: frame のしきい値（F5 / F10 / F20）と NI との組み合わせ（F5+NI / F10+NI）を、
  D+DZ+RPS+ANY・D+DZ と比べる絞り込みです（F5 は今の D+DZ+RPS、F5+NI は今の D+DZ+RPS+NI）。実行時間を抑えるため、ビット数は 2 / 4 / 8、損失は 5 条件にしています。
  `runs/packet_loss_ucf101_nack_20898` の結果で F5（今の D+DZ+RPS）が最良で、RN-L1・p=0.1 では F5 でも 82% のフレームを
  I フレームで送っていたことから作りました。
- `packet_loss_ucf101_nack_adaptive.yaml`: ロス率に追従する D+DZ+RPS+Q30 / Q50 / Q70 を、固定しきい値の D+DZ+RPS（F5）・D+DZ+RPS+ANY・D+DZ と
  比べます。最適な q がロス率によらず 1 つに決まるかを確かめるのが目的です。固定しきい値が効かなくなる低ロス
  （Bernoulli 0.002 / 0.01）も入れています。ビット数は 2 / 4 / 8 です。
- `packet_loss_ucf101_nack_rdo.yaml`: D+DZ+RPS+RDO（倍率 0.5 / 1 / 2）を、固定しきい値の D+DZ+RPS（F5）/ D+DZ+RPS+F10・D+DZ+RPS+ANY・D+DZ と比べます。
  D+DZ+RPS+RDO が、どのロス率・モデルでもその条件で一番良い F に近いかと、倍率 1 が最良か（倍率もロス率に依存しないか）を確かめます。
  先に校正が要ります（下の「D+DZ+RPS+RDO」）。

```bash
python scripts/packet_loss_sweep.py --config configs/packet_loss_ucf101_nack.yaml
# Slurm（target が 4 つ）。図と表は、全条件が終わるとまとめ用のジョブが自動で作る
CONFIG=configs/packet_loss_ucf101_nack.yaml sbatch --array=0-3 scripts/slurm/packet_loss.sbatch
CONFIG=configs/packet_loss_ucf101_nack_tune.yaml sbatch --array=0-3 scripts/slurm/packet_loss.sbatch   # 絞り込み
CONFIG=configs/packet_loss_ucf101_nack_adaptive.yaml sbatch --array=0-3 scripts/slurm/packet_loss.sbatch   # D+DZ+RPS+Q
# D+DZ+RPS+RDO: 校正（target ごと）が全て終わってから評価を投げる
CONFIG=configs/packet_loss_ucf101_nack_rdo.yaml sbatch --array=0-3 scripts/slurm/nack_calibrate.sbatch
CONFIG=configs/packet_loss_ucf101_nack_rdo.yaml sbatch --array=0-3 scripts/slurm/packet_loss.sbatch
```

##### D+DZ+RPS+RDO: 精度の得と送信量の損を BD-rate の交換レートで比べる

固定しきい値（F5 など）も分位点（Q50 など）も、最適な値はロス率やモデルで変わります（nack_tune では RN-L1・p=0.1 で F10 が最良、
F5 は +84%。D+DZ+RPS+Q は RN-L1 では良いが Eff-S4 で負ける）。そこで D+DZ+RPS+RDO では、NACK するかを「その NACK で BD-rate が良くなるか」で直接決めます。

- **評価関数からの導き方**: BD-rate は同じ一致率を得るのに要る ln R の差です。そこで、各ビット数の点で J = ln R − μ·A を小さくします。
  μ = d ln R / dA は、ロスなしの R–A 曲線のそのビット数での傾きです（ビット数を上げて一致率を「買う」ときの値段）。
  NACK で J が下がるなら NACK します（動画符号化の RDO で λ を QP から決めるのと同じ考え方）。
- **精度の得**: NACK が届く t + d から GoP の終わりまでの H フレームが、壊れていない参照に切り替わる分です。
  欠けたずれを相対誤差 e = ‖f̂ᶜ − f̂ᴱ‖² / ‖f̂ᴱ‖² で表します（e ≈ c·ℓ。ℓ は欠けた要素の割合で、c は I / P フレームごとの係数）。
  hold では e が参照の連鎖に沿って足されていくので、一致率の低下 δ(e) を校正しておき、許容したときと NACK したときの δ の差を足します。
  これから届くフレームの欠けの見込み c_P·p̂ も毎フレーム足します（p̂ はそのクリップで推定し続けるパケット損失率）。
- **送信量の損**（I フレームの送信量を 1 とした単位）: 参照し直す先が残っていれば、参照の距離が延びた分 ρ(g) − ρ(1) です。
  残っていなければ（I フレームにする）(1 − ρ(1)) / (1 − π_I) です。
  π_I は送り直した I フレームもまた欠けて NACK される確率で、p̂ の二項分布から求めます（π_I は損に依存するので、π_I = f(π_I) を二分法で解きます）。ロス率が高いほど損が膨らむので、
  I フレームを送り直し続ける失敗（RN-L1・p=0.1 で F5 でも 82% が I フレーム）を自然に避けます。
- **ロス率ごとに調整する変数はありません**。`nack_threshold` は μ に掛ける倍率（既定 1）で、1 からずらすのは感度の確認用です。
- **前提**: `concealment: hold`・`shuffle: true`・restorer なし・`streams: 1`・`rdc_fallback: intra`・方式ごとの `gop` なし（`validate_schemes` が確かめます）。
  将来の NACK は π_I でしか見ない一手先の判断で、BD-rate（曲線全体の指標）を点ごとの J で近似しています。
  バーストロス（Gilbert）では二項分布の π_I が外れます。また、p̂ はクリップ（30 フレーム）ごとに推定し直します。

校正値（モデル × ビット数ごと）は `scripts/nack_calibrate.py` で測ります。評価用の 30 本とは重ならない別のクリップ
（`selection: random`）を使います。

| 校正値 | 測り方 |
|---|---|
| δ(e)、c_I / c_P | GoP 先頭の I フレームと等間隔の P フレーム 5 枚に、要素をランダムに割合 ℓ（0.5%〜40%）だけ落として hold で復号する。そのフレームから GoP の終わりまでの一致率の低下を測り、e ごとに平均して単調にする。c_I はクリップ先頭の I フレーム（欠けは 0 で埋まる）の係数 |
| c_I(hold) | 同じ P フレームの位置を I フレームで送り直し、同じ欠け方で欠けた要素を直前の f̂ で補ったときの係数。強制 I フレームと 2 つ目以降の GoP の先頭に使う（c_I より桁で小さい） |
| ρ(g) | P フレーム t が t − g のロスなしの復元値を参照したときの送信量 / I フレームの送信量（g = 1〜29）。標本のばらつきで逆転しないよう、g について単調にする |
| μ | ロスなしの送信量と一致率の、隣のビット数との差分 d ln R / dA（一致率が頭打ちで差が 0.001 未満なら 0.001 とみなす） |

出力は `runs/nack_calibration/<モデル名>_<分割点>.json` です。方式の `nack_calibration` にこのフォルダを指定すると、
中の JSON をすべて読みます。JSON の `loss_curve` には、1 フレームで欠けた割合 ℓ → 一致率 a_b(ℓ) の表も入っています（確認用）。
μ はビット数の隣の点との差分なので、評価の `bits` を変えたら校正し直してください。校正値には測ったときの bits と GoP 長が入っていて、
評価の設定と違えば `packet_loss_sweep.py` が開始前に止まります（例: bits 2 / 4 / 6 / 8 の `packet_loss_ucf101_nack.yaml` で D+DZ+RPS+RDO を
走らせるなら、その設定で校正し直す）。同じ target の JSON がフォルダに 2 つあっても止まります。

```bash
python scripts/nack_calibrate.py --config configs/packet_loss_ucf101_nack_rdo.yaml                      # 全 target
python scripts/nack_calibrate.py --config configs/packet_loss_ucf101_nack_rdo.yaml --target 1 --clips 2  # 動作確認
```

##### D+DZ+RPS+RDO-D: 校正なし版（特徴の誤差で比べる）

D+DZ+RPS+RDO は、モデルごとに校正値（μ と δ(e)）を事前に測ります。重みは変えず推論するだけですが、モデルを替えるたびにデータを
用意して測る手間がかかり、「再学習が要らず、どのモデルにもすぐ使える」という利点が弱まります。D+DZ+RPS+RDO-D はこの事前の測定をなくします。

- **考え方**: 一致率が、誤差の出どころ（量子化か、欠けか）によらず、特徴の相対誤差の合計 D = D_q + e だけで決まる（A = g(D)）と仮定します。
  すると D+DZ+RPS+RDO の得 μ·ΔA = (d ln R / dA)·g′(D)·ΔD の g′ が、μ = (d ln R / dD) / g′ と打ち消し合い、モデルの性質 g が消えます。

  NACK ⇔ λ · Σ_s [e_s^許容 − e_s^NACK] > ΔR / R̄、λ = −d ln R / dD（量子化器の R–D 曲線の傾き）

  「欠けによる誤差を NACK で消すのに払う送信量」と「同じ量の誤差をビット数を上げて消すのに要る送信量」を比べる、ということです。
- **値はすべて、クラウドが受け取ったフレームからその場で求めます**（`scripts/packet_loss_sweep.py` の `_online_stats`）。

| 値 | 求め方 |
|---|---|
| λ | 受け取った値を 1 bit 粗く（ステップ幅 2q で）量子化し直したときの、送信量（エントロピー）の減り方 ln(R(q)/R(2q)) と、量子化誤差の増え方の比。I フレームと P フレームの構成比で決まる量なので、直近の I フレームと P フレームの平均から GoP 1 個分（I 1 枚 + P K−1 枚）の構成で求める（クリップの累積だと、判断の基準が GoP の中の位置で変わる）。量子化済みの値をそのまま粗くすると誤差を約 2 倍に見積もるので、インデックスのビンの中で一様なゆらぎ（sym は ±q/2、dz は 0 以外のビンで再構成値から [−0.25q, 0.75q)・0 のビンで ±0.75q）を足してから量子化し直す |
| e | 届いた値から推定した相対誤差（damage ポリシーと同じ `estimate_damage`）を参照の連鎖に沿って足す |
| 誤差の見込み | これから届く P フレーム 1 枚の分は、それまでの P フレームの e の平均。送り直した I フレームの分は ℓ × 直前のフレームとの差のエネルギー比 |
| 送信量 | I フレーム（直近）・距離 1 の P フレーム（平均）は、そのクリップで受け取った実際のバイト数。1 フレームの平均は GoP 1 個分 (R_I + (K−1)·R_P)/K。距離 g の P フレームは、クラウドが自分の f̂ の差（前の GoP の f̂ も使う）を量子化して見積もった、距離 1 との比を掛ける |

- **前提**: `concealment: hold`・`shuffle: true`（届いた要素が欠けた要素の代表になる）・restorer なし・`streams: 1`・`rdc_fallback: intra`。
  `nack_threshold` は λ に掛ける倍率（既定 1）です。
- **弱いところ**: 量子化誤差は全要素に小さく広がり、欠けの誤差は一部の要素に大きく集中するので、tail が同じように反応するとは限りません。
  また、g を直線とみなせるのは誤差が小さい範囲で、大きく欠けて一致率が頭打ちになる領域では外れます。
  クリップの最初のフレーム（まだ P フレームを受けていない）は、P フレームの送信量を 0 とみなし、λ は I フレームだけから求めます。
  bits = 2 では、1 bit 粗い量子化器（インデックス [−1, 0]）が正の値を 0 に潰すので、λ が小さく（NACK しにくく）出ます。
- D+DZ+RPS+RDO と同じ実験（`packet_loss_ucf101_nack_rdo.yaml`）に並べ、両者の差で仮定が成り立つかを確かめます。

Slurm を使わずに直接実行したときだけ、`python scripts/packet_loss_plot.py runs/<実行フォルダ>` を手で実行します。
`packet_loss_plot.py` は、D+DZ+RPS の方式が 2 つ以上ある結果では次の 2 つも書き出します。

- `figures/rdc_policies.md`: 次の 3 種類の表
  1. 損失条件 × 方式の総合表。D+DZ を基準にした BD-rate / BD-agreement の条件平均で、件数付き。各行の最良を太字にし、
     最後の行は「ロスあり全体」の平均です
  2. D+DZ+RPS（既定の F5）を基準にした同じ表。どのポリシーが既定より良いかが分かります
  3. `--bits` のビット数での詳細。条件 × 損失条件ごとの一致率・送信量・I フレームにした割合・NACK 数
- `figures/rdc_policies.png`: D+DZ・D+DZ+RPS・各ポリシーだけの rate–agreement 図

### SDC（Synchronized Delta Coding）: ロス報告でクラウドの状態に合わせる差分符号化

D+DZ+RPS は「NACK する／しない」の二択です。そのため、どこまでのロスを許容するかのしきい値（F5 / F10 / Q など）が要り、
最適な値はロス率と 1 フレームのパケット数で変わります（`runs/packet_loss_ucf101_nack_tune_20944`・
`runs/packet_loss_ucf101_nack_adaptive_21332`）。また、1 フレームが 100 パケット以上あると I フレームはほぼ必ずどこか欠けるので、
「I フレームは許容」も「I フレームは必ず NACK」もうまくいきません。

SDC は、動画符号化のエラートラッキング（エンコーダがデコーダの誤りを追跡する手法）の考え方を中間特徴の DPCM に使います。

1. クラウドは、パケットが落ちたフレームについて「どのパケットが落ちたか」（パケット数ビットのビット列）を端末に返します。
2. 端末は、自分のパケット分割（要素の並べ替えの順も）とクラウドの concealment（hold / zero）を知っているので、
   クラウドの復号を自分で再現できます。こうして、クラウドが実際に持っている f̂ を知ります。
3. 次の P フレームは、端末自身の f̂ ではなく「クラウドが実際に持つ参照先の f̂」との差分で送ります。

その結果、ロスによるずれは、報告が届いた後の P フレームから直り始めます。低ビットでは差分が量子化の範囲を超えて数フレームかかることがあり、
修正を運ぶ P フレーム自体が落ちれば、それもまた報告して直します。

- D+DZ+RPS との違い:
  - NACK するかどうかの判断（しきい値）がありません。
  - 参照できるフレームが無いときに I フレームへ逃げることもありません（`forced_intra_per_frame` は常に 0）。
  - I フレームの欠けも、その後の P フレームで埋まります。
- 費用は、落ちた要素の分だけ次の差分が大きくなることです。差分が量子化の範囲を超えた分（飽和）は、次のフレーム以降で埋まっていきます。
- ARQ との違い: 落ちたパケットを再送して待つのではなく、修正を次のフレームの差分に混ぜて送ります。そのため遅延が増えません。
- フィードバックの量: 報告 1 つは、ヘッダ 6 バイト（フレーム番号 u32 + パケット数 u16）とパケット数ビットです。
  結果の `feedback_bytes_per_frame` に出ます。報告の数は `nacks_per_frame` に入ります。
- 報告がまだ届いていないフレームは、全て届いたとみなします。フィードバック路でのロスは扱いません（D+DZ+RPS と同じ）。
  パケットが全て落ちたフレームも、クラウドはフレーム番号の欠けで気づいて報告できる前提です。
- 端末がクラウドの状態を再現する範囲は前の GoP の先頭以降なので、`feedback_delay` は GoP + 1 以下にします（検証で確かめます）。
- D+DZ+RPS の NACK も、比べられるよう 1 つ 4 バイト（フレーム番号）として `feedback_bytes_per_frame` に数えます。
- ロスが無ければ、フィードバックなしの D+DZ と全く同じ符号化になります。

| 名前 | 設定 |
|---|---|
| SDC | `scheme: dpcm, p_quant: dz, sync: true, feedback_delay: 1`（報告が次のフレームまでに届く） |
| SDC3 | 同じく `feedback_delay: 3`（3 フレーム後に届く） |

`sync` は `scheme: dpcm` だけで使え、`rdc` / `restorer` / `arq` / `codec` とは組み合わせられません。

SDC / SDC3 は、卒論のメイン実験（`configs/packet_loss_ucf101_thesis.yaml`）に提案手法として入っています。

小実験の設定は `configs/packet_loss_ucf101_sdc.yaml` です。
- 方式は D+DZ・D+DZ+RPS+ANY（元の D+DZ+RPS）・D+DZ+RPS（既定の F5。NACK ポリシーの最良）・SDC・SDC3 です。D+DZ+RPS 系の定義は nack の設定と同じです。
- 条件・ビット数（2 / 4 / 8）・損失は nack_adaptive と同じにしてあります。
- 同じ実行の中に D+DZ+RPS があるので、`rdc_policies.md` には D+DZ を基準にした表と、D+DZ+RPS を基準にした表の両方が出ます。
- `packet_loss_plot.py` の `rdc_policies.md` / `rdc_policies.png` は、D+DZ+RPS 系と SDC（rdc か sync が真の方式）をまとめて比べます。

```bash
CONFIG=configs/packet_loss_ucf101_sdc.yaml sbatch --array=0-3 scripts/slurm/packet_loss.sbatch
```

### FEC: パケット単位の消失訂正（D+DZ+FEC10 / D+DZ+FEC25）

フィードバックを使わない古典的なロス対策です。端末は各フレームのデータ k パケットの後に、パリティ m = ceil(r·k) パケットを続けて送ります。
符号は Reed-Solomon 相当の MDS 消失訂正符号を想定しています。UDP ではビット誤りのあるパケットはチェックサムで捨てられ、
どのパケットが落ちたかは連番で分かるので、ここでのロスは「消失」として扱えます。

- クラウドは、k+m 個のうち **落ちた数が m 以下ならフレーム全体を完全に復元** します（どのパケットが落ちても同じ）
- m を超えたら復元できず、届いたデータパケットだけを使います（systematic 符号なので、データパケットはそのまま読める）。
  欠けた要素は FEC なしと同じく concealment（と restorer）で補います
- 実際の RS 符号化はせず、復元できるかどうかと送信量だけを正確に計算します
- パリティパケットの長さは、そのフレームで一番長いデータパケット（`PacketLayout.max_bytes`）と同じとします。
  ヘッダの要素数 u32 を k, m の u16×2 に置き換えるので、ヘッダの長さも変わりません
- 符号はフレーム内で閉じているので、遅延は増えません。そのかわり次の弱点があります
  - **frame**（フレーム単位の全損失）: パリティも一緒に消えるので、まったく効きません
  - **単純 Gilbert**（バースト）: 1 フレームの中で連続して落ちると、パリティが足りなくなりやすいです
  - パケット数が少ないフレーム（疎な P フレームや 2 ビット）では m が 1 になり、比率 r より冗長になります（切り上げのため）
- 設定は方式の `fec: r`（`configs/packet_loss_ucf101.yaml` に D+DZ+FEC10（r=0.1）/ D+DZ+FEC25（r=0.25）がある）。
  符号化は D+DZ と同じなので、パケット分割は D+DZ のものを使い回します。D+DZ+RPS（`rdc: true`）や restorer とも組み合わせられます。
  D+DZ+RPS と組み合わせると、FEC で復元できなかったフレームだけ NACK を返します
- Python からは `fec_parity(k, r)` でパリティ数、`fec_recover(lost, k)` で復元後のデータパケットのロスを求めます（`splitcomp.temporal`）
- 結果の列:
  - `fec_rate`: パリティの比率 r（0 = FEC なし）
  - `parity_packets_per_frame`: 1 フレームあたりのパリティのパケット数（`packets_per_frame` と `bytes_per_frame` はパリティを含む）
  - `loss_rate`: パリティを含む、通信路での損失率
  - `residual_loss_rate`: FEC で復元した後の、データパケットの損失率（FEC なしでは `loss_rate` と一致する）

```bash
python scripts/packet_loss_sweep.py --config configs/packet_loss_ucf101_quick.yaml --scheme D+DZ --scheme D+DZ+FEC10 --scheme D+DZ+FEC25
```

FEC の検証用に `configs/packet_loss_ucf101_fec.yaml` もあります。efficientnet_v2_s / features_4 と vgg16 / features_16 の 2 モデル、
F+Sym / D+DZ / D+DZ+FEC10 / D+DZ+FEC25 の 4 方式、ロスは本番と同じ（bernoulli と gilbert のロス率 0〜0.1、gilbert の平均バースト長 L = 2 / 3 / 4）を回します
（モデルと方式以外の項目は本番の設定と同じ）。
1 フレームのパケット数が少ないモデル（efficientnet_v2_s）と多いモデル（vgg16）で、FEC の効き方を比べられます。
Slurm クラスタでは target が 2 つなので `--array=0-1` を付けて投げます:

```bash
CONFIG=configs/packet_loss_ucf101_fec.yaml sbatch --array=0-1 scripts/slurm/packet_loss.sbatch
# 結果: runs/packet_loss_ucf101_fec_<ジョブID>/
```

実測例（ResNet50 / layer2, 4 ビット, Gilbert L=4, 2 クリップ・シード 1 つの動作確認なので値は粗い）:

| 方式 | 送信量 [B/フレーム] | p=0.05: residual_loss_rate | p=0.05: agreement_drop | p=0.1: residual_loss_rate | p=0.1: agreement_drop |
|---|---|---|---|---|---|
| D+DZ | 87,743 | 0.048 | 0.30 | 0.094 | 0.58 |
| D+DZ+FEC10 | 97,193（+10.8%） | 0.030 | 0.00 | 0.072 | 0.48 |
| D+DZ+FEC25 | 110,400（+25.8%） | 0.000 | 0.00 | 0.029 | 0.32 |

確認ポイント:
- `no_loss` で D+DZ と `agreement` / `feature_mse` が一致し、`bytes_per_frame` だけが約 r 以上増えること（ロスがなくても常にかかる代償）
- `residual_loss_rate` が `loss_rate` よりどれだけ小さいか。損失率がパリティの比率を超えると急に効かなくなる（崖のような振る舞い）
- 同じ送信量の増え方で、D+DZ+RPS（ロスなしでは増えないが、ロス率が高いと古い参照・強制 I フレームで増える）や多系列 DPCM と比べてどうか（`rate_vs_agreement.png`）
- frame 損失では D+DZ と同じ agreement になる（効かない）こと

### フィードバック方式の比較手法: GoP 短縮・ARQ・H.264（D+DZ+G10 / G5、D+DZ+ARQ1 / ARQ、H264）

フィードバックを使う方式（卒論の提案手法 SDC と、比較手法の D+DZ+RPS）と比べるための、よく知られたロス対策です。どれも `configs/packet_loss_ucf101.yaml` の `schemes` に入っています。
関連研究のうち SI-NR（tail の再学習が前提）と ETR（遅延のモデルが前提）は比較に入れていません。理由は [rdc.md の「比較に入れていない手法」](rdc.md#比較に入れていない手法) を参照。

| 方式 | 何をするか | 設定 | ロスなしの代償 |
|---|---|---|---|
| D+DZ+G10 / G5 | GoP を 10 / 5 フレームに短くする（動画で定番）。ロスの伝搬が次の I フレームまでで止まる | `gop: 10` / `gop: 5` | あり（I フレームが増えて送信量が増える） |
| D+DZ+ARQ1 / ARQ | 落ちたパケットを再送する。ARQ1 は 1 回まで、ARQ は全て届くまで | `arq: 1` / `arq: -1` | なし |
| H264 | 中間特徴をタイル状に並べた画像を H.264 で送る（分割推論で中間特徴を圧縮する定番のやり方） | `codec: h264`, `qp: [...]` | –（圧縮方式そのものが違う） |

**GoP 短縮**
- 方式の `gop` は全体の `gop`（30）より優先されます。GoP 内の位置ごとの集計（`gop_curve.csv`）は全体の gop（30 フレーム）で数えるので、
  G10 の曲線は 10 フレームごとにのこぎり状になります
- results.csv の `gop` 列には方式の GoP 長が入ります

**ARQ**
- 1 回の再送ごとに、まだ落ちているデータパケットを全て送り直します。再送も同じ損失モデルで落ちます
  （損失モデルの状態は送った順に進むので、Gilbert モデルでは再送もバーストに巻き込まれることがあります）
- 再送したパケットの長さを `bytes_per_frame` に足します（パケットごとの長さは `PacketLayout.packet_bytes`）
- **遅延は扱いません**（このパケットロス実験の方針）。そのため ARQ（全て届くまで）の一致率はロスなしと同じになり、
  比べるのは送信量の増え方です。送信量の増加は期待値で約 1/(1−p) 倍です
- 結果の列: `arq`（再送の最大回数。0 = なし、-1 = 無制限）、`retx_per_frame`（1 フレームあたりの再送したパケット数）。
  再送の要求は 1 回ごとに NACK 1 つとして `nacks_per_frame` に数えます。`residual_loss_rate` は再送した後のデータパケットの損失率
- `packets_per_frame` と `loss_rate` は再送分も含みます（`loss_rate` は再送も含めた、通信路での損失率）
- 符号化は D+DZ と同じなので、D+DZ の符号化を使い回します。`fec` や `rdc` との併用はできません
  （D+DZ+RPS と併用すると `nacks_per_frame` に再送の要求と D+DZ+RPS の NACK が混ざるため）。`arq: -1` は損失率 1 の条件とは使えません（再送が終わらない）

**H264**（`src/splitcomp/temporal/videocodec.py`。仕組みは [rdc.md の 9 章](rdc.md#h264-中間特徴を-h264-で送る) にも図で説明しています）
- PyAV（`pip install -e ".[video]"`）に同梱の libx264 で符号化し、ffmpeg の h264 復号器で復号します。コーデックは自分では実装していません
- 自分で書いているのは次の部分だけです
  1. **タイル化**: 特徴 [C, H, W] のチャネルを ceil(√C) 列のタイルに並べて 1 枚のグレー画像（8 bit）にする。
     値は GoP 先頭のフレームの 0.5〜99.5 パーセンタイル [lo, hi] を 0〜255 に写す（GoP 内は同じ範囲。lo / hi の 8 バイトを送信量に足す）
  2. **パケットロス**: B フレームなし・GoP 長は全体の `gop`（方式に `gop` があればそれ）・QP 固定・`slice-max-size`（MTU − RTP ヘッダ 12 バイト）で符号化し、
     スライスの NAL ユニット 1 つを 1 パケットとして既存の損失モデルで落とす（送信量は開始コードを除いた NAL + RTP ヘッダ）。
     SPS / PPS は落ちない前提で送信量にだけ足す
  3. **復号**: 届いたスライスだけを復号器に渡す。欠けた部分は ffmpeg の error concealment が補う。
     スライスが全て落ちたなどで復号器が何も出さなかったフレームは、直前のフレームで補う
- `bits` の代わりに方式の `qp` の一覧（既定 22 / 27 / 32 / 37 / 42）でループします。results.csv では `qp` 列に QP が入り、`bits` 列は空欄です。
  `rate_vs_agreement.png` では QP ごとの点を送信量の順に結んだ曲線になります
- `entropy_bpe` 列には、スライスのペイロードの 1 要素あたりのビット数が入ります。`clip` / `p_step` / `streams` / `clamp_rate` / `p_bytes_per_frame` は空欄です
- **グラフで H264 が出るのは `rate_vs_agreement.png` だけです**。損失率ごとの図・ヒートマップ・`summary.md` の表はビット数で分けるので、
  H264（ビット数が無い）は入りません。QP ごとの値は results.csv の `qp` 列で見てください
- FEC・ARQ は H264 とも組み合わせられます（`codec: h264` に `fec` / `arq` を足す）。rdc / restorer / streams は使えません

```bash
python scripts/packet_loss_sweep.py --config configs/packet_loss_ucf101_quick.yaml --scheme D+DZ --scheme D+DZ+RPS \
    --scheme D+DZ+G10 --scheme D+DZ+ARQ1 --scheme D+DZ+ARQ --scheme H264
```

動作確認の例（ResNet50 / layer2, Gilbert L=4, 2 クリップ・シード 1 つなので値は粗い。D+DZ 系は 4 ビット）:

| 方式 | 送信量 [KB/フレーム] p=0 → 0.05 → 0.2 | 一致率 p=0 / 0.05 / 0.2 |
|---|---|---|
| D+DZ | 31.1 → 31.1 → 31.1 | 0.917 / 0.867 / 0.433 |
| D+DZ+RPS+ANY（当時の D+DZ+RPS） | 31.1 → 40.6 → 90.1 | 0.917 / 0.917 / 0.883 |
| D+DZ+G10 | 36.2 → 36.2 → 36.2 | 0.933 / 0.900 / 0.750 |
| D+DZ+ARQ1 | 31.1 → 32.3 → 35.2 | 0.917 / 0.900 / 0.833 |
| D+DZ+ARQ | 31.1 → 32.4 → 36.3 | 0.917 / 0.917 / 0.917 |
| H264（QP 32） | 29.9 → 29.9 → 29.9 | 0.883 / 0.900 / 0.750 |

確認ポイント:
- `no_loss` で ARQ / D+DZ+RPS の送信量が D+DZ と同じ、G10 / G5 は多いこと
- ARQ（全て届くまで）の `residual_loss_rate` が 0 で、送信量の増加がおよそ 1/(1−p) 倍であること
- H264 はロスなしでも QP によって一致率が変わる。同じ送信量の D+DZ と比べるには `rate_vs_agreement.png` を見る

### P フレームのステップ幅 q（既定は q 固定 = `p_step: intra`）

P フレームの q の決め方は 2 通りあり、**既定は `intra`**（q 固定）です。

| `p_step` | P フレームの q | 論文との関係 |
|---|---|---|
| `intra`（既定） | 直近の I フレームの q × `p_step_scale` に固定 | 本基盤の既定（論文の設定ではない） |
| `adaptive` | P フレームごとに差分 δ の範囲 R = P99(\|δ\|) から q = 2R/2^b を決め直す | 論文の設定（式 (9)）。Table 8（精度）にも Table 9（エントロピー）にもこちらがよく合う |

論文（Shiba et al.）の設定は `adaptive` です。著者からは「圧縮率は q を I フレームに固定して評価した」と聞きましたが、
論文本文にその記述は無く、再現結果とも合いません。
Table 9（8-bit・P フレームのエントロピー）を 12 条件で計算し直すと（2026-11-25）、論文との平均絶対誤差は
adaptive で 0.23（Sym）/ 0.29（DZ）bpe、intra で 1.18 bpe でした（intra は 12 条件すべてで論文より 0.4〜2.2 bpe 低い）。
`intra` を既定にしているのは、論文の再現ではなく、送信量が減り、送信量をそろえて比べると一致率も同等以上になるためです。
`runs/packet_loss_ucf101_qfixed_15302` では、送信量をそろえて比べると `intra` は 4 モデルすべてで `adaptive` と同等以上の一致率でした
（同じビット数どうしだと 2 bit では一致率が下がるが、送信量は約 1/3）。パケットロスへの強さはほぼ同じです。
論文の数字（精度・エントロピー）と比べるときは、方式に `p_step: adaptive` を明示してください（`configs/packet_loss_ucf101_qfixed.yaml` の D+DZ、`scripts/verify_shiba.py`）。

`adaptive` では、差分が小さければ q も同じ割合で小さくなるので、インデックスの分布の形はあまり変わらず、**エントロピー符号化後の送信量は F+Sym とほぼ同じ**になります。
差分にした効果は、送信量の削減ではなく、量子化誤差が小さくなる（一致率が上がる）形で表れます。

`intra` では、差分が小さいほどインデックスが 0 付近に集まり、送信量が減ります。差分が ±2^(b−1)·q を超えた要素は飽和（クリップ）します。

- q は毎フレームのパケットヘッダで送っているので、復号器は変わりません
- D+DZ+RPS で P フレームの代わりに I フレームにしたときは、そのフレームの q に切り替えます
- `clip: max` は範囲 R を max|x| にします（クリップしない）。q 固定の効果が「P99 クリップをやめたこと」から来ていないかを確かめる比較用です
- Python からは `TemporalEncoder(..., p_step="intra", p_step_scale=1.0)`（指定しなければこれ。決め直すなら `p_step="adaptive"`）、量子化だけなら `quantize(x, bits, mode, step=q)`
- 結果の列（全ての方式で出る）:
  - `clip` / `p_step` / `p_step_scale`: 方式の設定
  - `clamp_rate`: P フレームのインデックスのうち、範囲の端 ±2^(b−1) に張り付いた（飽和した）要素の割合
  - `p_bytes_per_frame`: P フレーム 1 枚あたりの送信量（パリティ込み）
  - `max_frame_bytes`: 1 フレームの送信量の最大値（I フレームとのばらつき・ピークを見る用）
- 図: `clamp_rate.png`（ビット数 → 飽和率）。送信量と一致率の関係は `rate_vs_agreement.png`

```bash
# 4 モデル（efficientnet_v2_s / resnet50 / vgg16 / mobilenet_v2）× 3 ビット数（2/4/8）× 4 方式（F+Sym / D+DZ / D+DZ+QI / D+DZ+QI0.5）。ロスあり
python scripts/packet_loss_sweep.py --config configs/packet_loss_ucf101_qfixed.yaml
python scripts/packet_loss_plot.py runs/packet_loss_ucf101_qfixed_<日時>
```

**q の決め方の効果をロスなしで手早く確かめる**（小規模）: `configs/packet_loss_ucf101_pstep.yaml` は、上の qfixed の縮小版で、
efficientnet_v2_s / features_4（活性化関数が ReLU でない SiLU のモデル）の 1 条件・8 bit・ロスなしで、D+DZ（`adaptive`）と D+DZ+QI（`intra`）を比べます。
方式名は論文に合わせ、D+DZ（P フレームごとに q を決め直す）をベース、D+DZ+QI（q を直近の I フレームに合わせる）を提案側としています。
本番の設定（既定が `intra`）とは名前の対応が逆で、本番の D+DZ = ここの D+DZ+QI、本番の D+DZ+QA = ここの D+DZ です。
同じビット数では D+DZ+QI の方が送信量が小さいので、一致率と送信量（results.csv の `agreement` / `bytes_per_frame`）を合わせて見てください。
ロスなしの結果だけのときは、`packet_loss_plot.py` は損失率に対する図（agreement_vs_loss / drop_heatmap / dpcm_vs_fd / loss_rate_check）と summary.md の損失率の節を出しません。

```bash
python scripts/packet_loss_sweep.py --config configs/packet_loss_ucf101_pstep.yaml
python scripts/packet_loss_plot.py runs/packet_loss_ucf101_pstep_<日時> --bits 8   # GoP 曲線は既定で 4 bit を描くので 8 を指定
```

卒論 3.6 節の表（12 条件の平均）には、同じ 2 方式を 12 条件 × 2/4/6/8 bit（ロスなし）に広げた `configs/packet_loss_ucf101_pstep_all.yaml` を使います。

```bash
python scripts/packet_loss_sweep.py --config configs/packet_loss_ucf101_pstep_all.yaml
CONFIG=configs/packet_loss_ucf101_pstep_all.yaml sbatch --array=0-11 scripts/slurm/packet_loss.sbatch   # Slurm クラスタ（target が 12 個）
```

**量子化範囲を図で確かめる**（解説資料用）: `scripts/qi_histogram.py` は、1 クリップの I フレームの特徴と、次の P フレームで送る差分 δ' の
ヒストグラムに、D+DZ（R_P = P99(|δ'|)）と QI（q = q_I、範囲は I と同じ ±R_I）の量子化範囲・段の境界・dead zone を重ねて描きます。
3 枚とも同じ大きさで、P フレームの図の横軸は I フレームの図とそろえてあります。

```bash
python scripts/qi_histogram.py                                   # efficientnet_v2_s / features_4, 4 bit, クリップ 0 → docs/images/qi_*.png
python scripts/qi_histogram.py --target resnet50 --bits 2 --clip 3 --out figs --log   # 別のモデル・縦軸を対数に
```

- 緑の帯 = 量子化範囲（そのまま段に割り当てられる）、橙 = 範囲外（端の段に飽和。帯の中にその割合を書く）、赤 = dead zone（0 になる）、細線 = 段の境界
- 縦軸は線形（範囲外が 1% ほどしかないことが見た目でわかる）。裾の分布を見たいときは `--log` で対数にする
- 既定のモデルは efficientnet_v2_s（SiLU。負の値も出るので I フレームの分布がほぼ左右対称になる）。resnet50 / vgg16 は ReLU の後なので 0 以上に偏る
- 統計（q・0 になった割合・エントロピー・範囲外の割合）の表を標準出力と `qi_summary_table.png` に出す
  （efficientnet_v2_s / features_4, 4 bit, クリップ 0 の例: エントロピーは D+DZ 3.04 → QI 1.19 bit/要素、0 の割合は 31% → 77%）

Slurm クラスタでは、モデルごとに配列ジョブで動かします（target は 4 つなので `--array=0-3` を付ける。sbatch の既定は本番の 12 条件に合わせた 0-11）。
以前の設定（7 方式 × 6 ビット数 = 42 組）は手元の Mac（8 コア）で resnet50 の 1 クリップに約 5 分かかったため、
今は 4 方式 × 3 ビット数 = 12 組に絞っています。D+DZ+Cmax / D+DZ+QI2 などは設定ファイルに例があり、方式を足せば比べられます。

```bash
mkdir -p runs/slurm
CONFIG=configs/packet_loss_ucf101_qfixed.yaml sbatch --array=0-3 scripts/slurm/packet_loss.sbatch
# 全て終わると、runs/packet_loss_ucf101_qfixed_<ジョブID>/ に全モデル分の results.csv と figures/ が自動でできる
```

---

## レシピ 6: Shiba et al. の結果を再現できるか確かめる

**問い**: この基盤の時系列符号化（`splitcomp.temporal`）で、論文の表・図と同じ結果になるか？
（レシピ 5 のパケットロス実験の前提が正しいかの確認）

1. 動作確認（2 条件 × 2 クリップ、数分）:

   ```bash
   python scripts/verify_shiba.py --target RN-L2 --target Eff-S3 --num-clips 2 --quick
   ```

2. 本番（論文と同じ 12 条件 × 30 クリップ × 1,920 通り）:

   ```bash
   python scripts/verify_shiba.py
   ```

   - 時間の大半は tail の計算。M 系の Mac（MPS）で 8 時間ほど、CUDA の GPU ならずっと速い。
     target が終わるたびに `raw/` に保存するので、止まっても `--out <実行フォルダ>` で続きから計算できる
   - モデルごとに別のマシンで計算して、`raw/*.json` を 1 つのフォルダに集め、`--report-only` でまとめてもよい
   - `--quick`（θ = 0 だけ）にすると約 1/4 の時間になる。Table 8・9 と図はほぼ全て作れるが、480 条件の数え上げは「—」になる

   研究室の Slurm クラスタでは、`scripts/slurm/verify_shiba.sbatch` で 12 条件を別々のジョブとして並列に計算できる
   （準備はレシピ 5 の「研究室の Slurm クラスタで動かす」の 1 と同じ。`prefetch.py` で動画 30 本と 4 モデルの重みがそろう）:

   ```bash
   mkdir -p runs/slurm
   EXTRA="--num-clips 2 --quick" sbatch --array=4 scripts/slurm/verify_shiba.sbatch   # 動作確認（RN-L2 だけ）
   sbatch scripts/slurm/verify_shiba.sbatch                                         # 本番（配列 0-11）
   squeue -u $USER
   python scripts/verify_shiba.py --report-only runs/verify_shiba_<配列ジョブ ID>     # 全て終わったら報告書
   ```

   - 全てのジョブが同じ `runs/verify_shiba_<配列ジョブ ID>/raw/` に書く。報告書は最後に 1 回だけ作る（ジョブは `--no-report`）
   - 失敗した条件だけ投げ直すときは、同じフォルダを `OUT=` で指定する:
     `OUT=runs/verify_shiba_<配列ジョブ ID> sbatch --array=3,7 scripts/slurm/verify_shiba.sbatch`
   - 配列の番号: 0-2 EfficientNetV2-S、3-5 ResNet-50、6-8 VGG-16、9-11 MobileNetV2（それぞれ浅い順）

3. `report/report.md` を見る。

   - 「判定のまとめ」: 表・図ごとの ✓（許容幅以内）/ △（2 倍以内）/ ✗ の数。許容幅は `verify_shiba.py` の `TOL`
   - 「本文の主張の検証」: 「472/480 条件で DPCM ≥ FD」「D+DZ が 31/36 で有利」「α < 2%」などが本実装でも成り立つか
   - 各表: 論文 / 本実装 / 差 / 判定。`table_scatter.png` で全体の傾向が分かる

判定の読み方:

- クリップは著者から提供された論文と同じ 30 本・開始フレーム（`PAPER_CLIPS`）を使う。それでもデコーダやモデルの実装の細部の
  違いは残るので、**個々の数値の一致とともに、大小関係と傾向（本文の主張）が再現できているか**も見る
- 15fps（Fig. 4）は開始フレームから 60 フレーム取れない 5 本を除いた 25 本で計算する（レポートの先頭にクリップ数を出す）
- Fig. 4（15fps）と Fig. 8 の論文の値は図からの目での読み取りなので、許容幅を広くしている
- 論文の書き写し（`paper_values.py`）は `tests/test_paper_values.py` で論文内の整合性を確かめている（Δ 列が差になっているか、Table 5/6 が Table 7 から計算できるか など）

既知の差: 「診断」の節を見る。論文の記述どおり I フレームも P フレームも P99 でクリップすると、
ReLU のモデルでは max|f| が P99 の 10 倍以上あり、I フレームで切られた大きな値の誤差が DPCM では少しずつしか戻らず、
DwD では GoP の終わりまで残る。そのため DPCM / DwD の一致率が論文より低く出ることがある（DnD・FD には効かない）。
`clip="max"` にすると DPCM は DnD とほぼ同じになる（`diag_mse_vs_gop.png` と Table 11）

---

## 再現性のためのチェックリスト

- [ ] 実行ディレクトリの `config.yaml` と `meta.json` を論文の実験記録と紐づけたか
- [ ] `seed` を固定したか（`num_workers > 0` の場合はデータの読み込み順に注意）
- [ ] 時間計測で `warmup` を十分取ったか（特に GPU / MPS）
- [ ] 時間は「バッチあたり」であることを考慮したか（`batch_size`）
- [ ] 計測中に他の重い処理を動かしていないか
- [ ] git でコードをコミットしてから実験したか（`meta.json` に commit が記録される）
