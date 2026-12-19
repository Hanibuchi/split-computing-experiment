"""動画の時系列符号化（FD / DwD / DPCM、dead-zone 量子化）をパケットロス下で評価するシミュレーション実験。

参考: H. Shiba et al., "Delta Coding With Dead-Zone Quantization for Bandwidth-Efficient
Split Computing on Video Streams," IEEE Access, 2026（パケットロスは同論文 §VII-E-5 で今後の課題とされている）。

各 (モデル, 分割点) × 方式 × ビット数 × 損失モデル × シードについて、クリップごとに
    head → 時系列符号化（端末）→ パケット分割 → ロス → 復号・concealment（クラウド）→ tail
を行い、量子化もロスもない元モデルの出力との top-1 一致率（agreement）などを集計する。
端末はロスを知らない（フィードバックなし）ので、DPCM のロスは次の I フレームまで伝搬する。
方式に restorer（scripts/train_restorer.py で学習したロス補修 net）を指定すると、クラウド側で欠けた要素を補ってから
tail に渡す（例: D+DZ+R）。方式に streams: n を指定すると、P フレームが n フレーム前を参照する多系列 DPCM になり、
ロスの伝搬が n 本の系列のうち 1 本に閉じる（例: D+DZ+S2 / D+DZ+S5）。
方式に rdc: true を指定すると D+DZ+RPS（動画符号化の RPS: Reference Picture Selection を応用）になる: クラウドはパケットが落ちたフレームの番号だけを
NACK として返し（feedback_delay フレーム後に端末に届く）、端末はクラウド側で壊れていないフレームを参照して符号化する
（例: D+DZ+RPS / D+DZ+RPS3）。フィードバックは壊れたフレームの番号だけなので、端末→クラウドの送信量は増えない。
どのフレームを NACK するかは nack（NACK ポリシー。splitcomp.temporal.nack）で選べる: 元の any は 1 パケットでも落ちたら NACK し、
keep_i / count / frame / chain / estimate / excess / damage / quantile は少しのロスを許容する（既定は frame でしきい値 5%。どの設定でも D+DZ+RPS はこれで、any は D+DZ+RPS+ANY）（例: D+DZ+RPS+KI / D+DZ+RPS+C5 / D+DZ+RPS+Q50。
configs/packet_loss_ucf101_nack.yaml）。rdo は精度の得と送信量の損を BD-rate の交換レートで比べて決め、
scripts/nack_calibrate.py で測った校正値（nack_calibration）を使う（configs/packet_loss_ucf101_nack_rdo.yaml）。
rdo_d はその校正なし版で、特徴の誤差で得を測り、交換レートも受け取ったフレームからその場で求める。
rdc_fallback: ref にすると、参照できる無事なフレームが無いときに I フレームにせず通常の参照先を参照する（例: D+DZ+RPS+NI）。
方式に sync: true を指定すると SDC（Synchronized Delta Coding。動画符号化のエラートラッキングを応用）になる: クラウドは
パケットが落ちたフレームについて落ちたパケットのビット列を返し（feedback_delay フレーム後に端末に届く）、端末はクラウドの復号を
再現して、クラウドが実際に持つ f̂ との差分で P フレームを送る（例: SDC / SDC3。configs/packet_loss_ucf101_sdc.yaml）。
方式に fec: r を指定すると FEC（パケット単位の消失訂正, Reed-Solomon 相当）になる: 各フレームのデータ k パケットに
パリティ m = ceil(r·k) パケットを付けて送り、落ちた数が m 以下ならクラウドでフレーム全体を復元する（例: D+DZ+FEC10 / D+DZ+FEC25）。
方式に arq: K を指定すると ARQ（落ちたパケットの再送）になる: 落ちたデータパケットだけを最大 K 回（-1 なら全て届くまで）送り直し、
再送の分だけ送信量が増える（例: D+DZ+ARQ1 / D+DZ+ARQ）。遅延は扱わない。
方式に gop: n を指定すると、その方式だけ GoP 長を n にする（例: D+DZ+G10 / D+DZ+G5）。
方式に codec: h264 を指定すると、中間特徴をタイル状に並べた画像を H.264（PyAV の libx264）で送る（例: H264。
splitcomp.temporal.videocodec）。スライス 1 つを 1 パケットとして落とし、欠けた部分は ffmpeg の復号器が補う。
bits の代わりに方式の qp の一覧でループし、results.csv の qp 列に QP が入る（bits 列は空欄）。

端末側の符号化（I/P の判定・差分の計算・量子化・エントロピー・パケット分割）はロスによらないので、
クリップごとに (方式, ビット数) ごとに 1 回だけ行い、その結果を全ての損失条件・シードで使い回す。
ただし D+DZ+RPS・SDC は端末の符号化がフィードバック（= ロス）に依存するので、条件ごとに符号化と復号を交互に行う（:func:`rdc_clip`・:func:`_sync_recon`）。
D+DZ+RPS でフィードバックによって符号化し直したフレームのパケット分割は、量子化インデックスが同じなら損失条件をまたいで使い回す。

並列化: 1 クリップの (方式, ビット数) 1 組を 1 タスクとして、ワーカープロセス（--workers。既定はジョブに割り当てられた
コア数 = os.sched_getaffinity）で並列に処理する（:func:`_run_task`）。各ワーカーは torch を 1 スレッドで動かし、
符号化 → 全損失条件の復号 → tail（全損失条件をまとめて 1 回のバッチ）までを行う。集計値への足し込みはメインプロセスが
クリップの順・(方式, ビット数, 条件) の順に行うので、結果は 1 プロセスで順に処理した場合と同じになる
（torch のスレッド数が違うと、tail や特徴 MSE の計算が浮動小数点の最後の桁でずれることはある）。
メインプロセスは、ワーカーが処理している間に次のクリップの head を計算して投入しておく（最大 :data:`LOOKAHEAD` クリップ先まで）。
tail のデバイスが cpu 以外（cuda / mps）のときと --workers 1 のときは、ワーカーを使わず 1 プロセスで順に処理する。
メインプロセスの torch の CPU スレッド数（head の計算用）は、ジョブに割り当てられたコア数を超えないように調整する。

出力（runs/<実験名>_<日時>/。--target で絞った場合は runs/<実験名>_<モデル名>_<日時>/。
--group-dir DIR を指定した場合は DIR/<モデル名>_<分割点>/（--target なしなら DIR/all/）。Slurm の配列ジョブで全条件を 1 つのフォルダにまとめる用）:
    results.csv    条件ごとの集計（agreement, 95% CI, 特徴 MSE, 実際の損失率, 送信量, エントロピー ...）
                   送信量（packets_per_frame, bytes_per_frame）は、量子化インデックスをパケットごとに独立した
                   適応算術符号で符号化したときの値（splitcomp.temporal.packet.entropy_layout）
    gop_curve.csv  GoP 内の位置 t ごとの agreement と特徴 MSE（誤差伝搬の様子）
    *.jsonl        同じ内容。モデル 1 つ分が終わるたびに追記されるので、途中で止まっても終わった分は残る
    checkpoint.pkl 実行中のモデルの途中経過（クリップ 1 本ごとに保存。モデルが終わると消える）

途中で止まった（セッションが切れた）実行は --resume で同じフォルダの続きから再開できる。
設定は実行フォルダの config.yaml から読むので --config は不要（devices.* だけは上書きできる）。
クリップごとの乱数は固定なので、再開しても中断なしで実行したのと同じ結果になる。

例:
    python scripts/packet_loss_sweep.py --config configs/packet_loss_ucf101.yaml
    python scripts/packet_loss_sweep.py --config configs/packet_loss_ucf101.yaml data.kwargs.num_clips=2 'seeds=[0]'

    # 新手法を試す段階: 条件を減らしたお試し設定（2 モデル・単純 Gilbert のみ）。--scheme で方式も絞れる
    python scripts/packet_loss_sweep.py --config configs/packet_loss_ucf101_quick.yaml --scheme D+DZ --scheme D+DZ+RPS

    # 多系列 DPCM（2 系列・5 系列）を通常の D+DZ と比べる
    python scripts/packet_loss_sweep.py --config configs/packet_loss_ucf101_quick.yaml --scheme D+DZ --scheme D+DZ+S2 --scheme D+DZ+S5

    # D+DZ+RPS（フィードバック遅延 1 / 3 フレーム）を通常の D+DZ と比べる
    python scripts/packet_loss_sweep.py --config configs/packet_loss_ucf101_quick.yaml --scheme D+DZ --scheme D+DZ+RPS --scheme D+DZ+RPS3

    # モデルごとに別々に実行する（時間制限のある計算機向け）。結果は scripts/merge_results.py でまとめる
    python scripts/packet_loss_sweep.py --config configs/packet_loss_ucf101.yaml --list-targets
    python scripts/packet_loss_sweep.py --config configs/packet_loss_ucf101.yaml --target resnet50

    # GoP 短縮・ARQ・H.264 を D+DZ+RPS と比べる
    python scripts/packet_loss_sweep.py --config configs/packet_loss_ucf101_quick.yaml --scheme D+DZ --scheme D+DZ+RPS --scheme D+DZ+G10 --scheme D+DZ+ARQ1 --scheme D+DZ+ARQ --scheme H264

    # FEC（パリティ 10% / 25%）を通常の D+DZ と比べる
    python scripts/packet_loss_sweep.py --config configs/packet_loss_ucf101_quick.yaml --scheme D+DZ --scheme D+DZ+FEC10 --scheme D+DZ+FEC25

    # 途中で止まった実行を再開する
    python scripts/packet_loss_sweep.py --resume runs/packet_loss_ucf101_resnet50_20261013-120000

    # 全条件の結果を 1 つのフォルダ（runs/my_group/<モデル名>_<分割点>/）に入れる。同じコマンドをもう一度実行すると続きから再開する
    # （Slurm の scripts/slurm/packet_loss.sbatch はこれを使う。まとめは python scripts/merge_results.py --group runs/my_group）
    python scripts/packet_loss_sweep.py --config configs/packet_loss_ucf101.yaml --target resnet50/layer2 --group-dir runs/my_group

    # ワーカー数を指定する（1 にするとワーカーを使わず 1 プロセスで動かす）
    python scripts/packet_loss_sweep.py --config configs/packet_loss_ucf101_quick.yaml --workers 16
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import multiprocessing
import os
import pickle
import re
import statistics
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import yaml

from splitcomp.builder import build_split
from splitcomp.cli import parse_cli
from splitcomp.config import (
    GILBERT_NAMES,
    PacketLossConfig,
    TemporalSchemeConfig,
    load_config,
    to_dict,
    upgrade_legacy_rdc_name,
    upgrade_legacy_rdc_row,
)
from splitcomp.data import build_dataset
from splitcomp.temporal.nack import DEFAULT_THRESHOLDS, DEFAULT_WINDOWS, ESTIMATING
from splitcomp.temporal.quantize import dequantize, quantize
from splitcomp.metrics import ResultWriter, make_run_dir, save_run_info
from splitcomp.temporal import (
    NACK_POLICIES,
    FrameReport,
    TemporalDecoder,
    TemporalEncoder,
    build_loss_model,
    build_nack_policy,
    estimate_damage,
    load_rdo_calibration,
    PacketLayout,
    entropy_bits,
    entropy_layout,
    fec_parity,
    fec_recover,
    load_restorer,
    received_mask,
    shuffle_permutation,
)
from splitcomp.utils import format_table, resolve_device, set_seed


class _Accumulator:
    """1 条件（方式 × ビット数 × 損失 × シード）の集計値。"""


    def __init__(self, gop: int):
        self.agree = 0
        self.frames = 0
        self.mse = 0.0
        self.lost_packets = 0
        self.packets = 0
        self.bytes = 0
        self.entropy = 0.0
        #: D+DZ+RPS: クラウドが返した NACK の数（フィードバックの量）
        self.nacks = 0
        #: フィードバックのバイト数（D+DZ+RPS の NACK は 1 つ 4 バイト、SDC のロス報告はヘッダ + パケット数ビット。ARQ の再送要求は数えない）
        self.feedback_bytes = 0
        #: D+DZ+RPS: 参照できる無事なフレームが無く I フレームにした回数
        self.forced_intra = 0
        #: FEC: 送ったパリティのパケット数
        self.parity_packets = 0
        #: FEC: 送ったデータパケット数と、FEC で復元できずに残ったデータパケットのロス数
        self.data_packets = 0
        self.residual_lost = 0
        #: ARQ: 再送したパケット数
        self.retx_packets = 0
        #: P フレームの要素数と、そのうちインデックスが範囲の端 ±2^(b−1)（飽和）になった要素数
        self.p_elements = 0
        self.p_clamped = 0
        #: P フレームの数と、その送信バイト数（パリティ込み）
        self.p_frames = 0
        self.p_bytes = 0
        #: 1 フレームの送信バイト数（パリティ込み）の最大値
        self.max_frame_bytes = 0
        self.pos_agree = np.zeros(gop)
        self.pos_mse = np.zeros(gop)
        self.pos_count = np.zeros(gop)


CHECKPOINT = "checkpoint.pkl"


def _clip_seed(seed: int, clip: int) -> int:
    return seed * 100_003 + clip


class EncodedClip:
    """1 クリップを端末側で符号化した結果（損失条件によらないので、全ての損失条件で使い回す）。"""

    def __init__(self, frames: list, entropy: list[float], layouts: list[PacketLayout], bits: int = 0):
        #: フレームごとの送信内容（EncodedFrame）
        self.frames = frames
        #: フレームごとのエントロピー [bit/要素]
        self.entropy = entropy
        #: フレームごとのパケット分割（パケットごとの適応算術符号）
        self.layouts = layouts
        #: 量子化ビット数
        self.bits = bits


def scheme_gop(cfg, scheme) -> int:
    """方式の GoP 長（方式に gop があればそれ、無ければ全体の gop）。"""
    return scheme.gop if scheme.gop is not None else cfg.gop


def scheme_rates(cfg, scheme) -> list[int]:
    """方式のレートの設定の一覧（codec を使う方式は qp、それ以外は全体の bits）。"""
    return list(scheme.qp) if scheme.codec else list(cfg.bits)


def make_encoder(cfg, scheme, bits, rdc: bool = False, sync: bool = False) -> TemporalEncoder:
    """方式の設定から端末側の符号化器を作る（rdc=True なら NACK を受けて参照を選ぶ、sync=True ならロス報告でクラウドの f̂ に合わせる）。"""
    return TemporalEncoder(
        scheme.scheme,
        bits,
        scheme_gop(cfg, scheme),
        scheme.p_quant,
        clip=scheme.clip,
        streams=scheme.streams,
        rdc=rdc,
        p_step=scheme.p_step,
        p_step_scale=scheme.p_step_scale,
        rdc_fallback=scheme.rdc_fallback if rdc else "intra",
        sync=sync,
        concealment=cfg.concealment if sync else "hold",
    )


def encoding_key(scheme, bits) -> tuple:
    """端末側の符号化を決める設定（同じキーの方式は、フィードバックなしの符号化を使い回せる）。"""
    if scheme.codec:
        return (scheme.codec, scheme.gop, bits)
    return (scheme.scheme, scheme.p_quant, scheme.streams, scheme.clip, scheme.p_step, scheme.p_step_scale, scheme.gop, bits)


def packing_perm(cfg, num_elements: int) -> torch.Tensor | None:
    """要素をパケットに詰める順番（cfg.shuffle が false なら None = 先頭から順）。"""
    return shuffle_permutation(num_elements, cfg.seed) if cfg.shuffle else None


def encode_clip(feats, cfg, scheme, bits) -> EncodedClip:
    """1 クリップ（T フレーム）を端末側で符号化する（I/P の判定・差分の計算・量子化・パケット分割）。

    端末はロスを知らないので、結果は損失モデル・シードによらない。
    """
    enc = make_encoder(cfg, scheme, bits)
    frames = [enc.encode(feats[t]) for t in range(feats.shape[0])]
    layouts = [entropy_layout(f.idx, bits, cfg.mtu, cfg.interleave, perm=packing_perm(cfg, f.idx.numel())) for f in frames]
    return EncodedClip(frames, entropy=[entropy_bits(f.idx) for f in frames], layouts=layouts, bits=bits)


def _transmit(layout: PacketLayout, loss, fec: float, acc: _Accumulator, frame=None, bits: int = 0, arq: int = 0) -> np.ndarray:
    """1 フレームのパケット（と FEC のパリティ）を送ってロスを起こし、FEC・ARQ で復元した後のデータパケットのロスを返す。

    データ k パケットの後にパリティ m = ceil(fec·k) パケットを続けて送る（fec = 0 なら m = 0 で、drop を k 個分呼ぶだけ）。
    パリティパケットの長さは一番長いデータパケットと同じとして送信量に足す。
    arq ≠ 0 なら、落ちたデータパケットだけを再送する（1 回の再送ごとに、まだ落ちているパケットを全て送り直して drop を呼ぶ）。
    最大 arq 回（-1 なら全て届くまで）くり返し、再送したパケットの長さを送信量に足す。再送の要求は 1 回ごとに NACK 1 つと数える。
    再送も同じ損失モデルで落ちる（損失モデルの状態は送った順に進むので、Gilbert モデルでは再送もバーストに巻き込まれうる）。
    frame（EncodedFrame）と bits を渡すと、P フレームの飽和率・送信量と 1 フレームの最大送信量も集計する。
    """
    k = layout.num_packets
    m = fec_parity(k, fec)
    lost = loss.drop(k + m)
    lost_data = fec_recover(lost, k) if m else lost
    acc.lost_packets += int(lost.sum())  # 通信路での損失（パリティ・再送を含む）
    acc.packets += k + m
    nbytes = layout.bytes + m * layout.max_bytes
    rounds = 0
    while arq and lost_data.any() and (arq < 0 or rounds < arq):
        resend = np.flatnonzero(lost_data)
        relost = loss.drop(len(resend))
        lost_data = lost_data.copy()
        lost_data[resend] = relost
        acc.lost_packets += int(relost.sum())
        acc.packets += len(resend)
        acc.retx_packets += len(resend)
        acc.nacks += 1
        nbytes += int(layout.packet_bytes[torch.from_numpy(resend)].sum())
        rounds += 1
    acc.bytes += nbytes
    acc.max_frame_bytes = max(acc.max_frame_bytes, nbytes)
    if frame is not None and frame.kind == "P":
        half = 1 << (bits - 1)
        acc.p_elements += frame.idx.numel()
        acc.p_clamped += int(((frame.idx == -half) | (frame.idx == half - 1)).sum())
        acc.p_frames += 1
        acc.p_bytes += nbytes
    acc.parity_packets += m
    acc.data_packets += k
    acc.residual_lost += int(lost_data.sum())
    return lost_data


#: :class:`_Accumulator` の整数のフィールドのうち、クリップごとの値を足し込むもの（max_frame_bytes は最大値を取る）
_COUNT_FIELDS = (
    "lost_packets",
    "packets",
    "bytes",
    "nacks",
    "forced_intra",
    "parity_packets",
    "data_packets",
    "residual_lost",
    "retx_packets",
    "p_elements",
    "p_clamped",
    "p_frames",
    "p_bytes",
    "feedback_bytes",
)


class _CondResult:
    """1 クリップ × 1 条件（方式 × ビット数 × 損失 × シード）の結果。ワーカーが計算し、メインが :func:`_apply` で足し込む。

    浮動小数点の和の順序が 1 プロセスで順に処理した場合と同じになるよう、足す値をそのままの形で持つ。
    """

    def __init__(self, counts: dict, entropies: list, agree: np.ndarray, mse: np.ndarray, agree_sum: int, mse_sum: float):
        #: 整数の集計値（:data:`_COUNT_FIELDS` と max_frame_bytes）
        self.counts = counts
        #: フレームごとのエントロピー [bit/要素]（足す順）
        self.entropies = entropies
        #: フレームごとの top-1 一致（0/1）と特徴 MSE（長さ T の float64）
        self.agree = agree
        self.mse = mse
        #: agree.sum() と mse.sum()（torch で和を取った値。以前の版と同じ計算）
        self.agree_sum = agree_sum
        self.mse_sum = mse_sum


def _apply(acc: _Accumulator, res: _CondResult, cfg) -> None:
    """1 クリップ × 1 条件の結果を集計値に足し込む（以前の版の decode_clip / rdc_clip / _score と同じ順序で足す）。"""
    for name in _COUNT_FIELDS:
        setattr(acc, name, getattr(acc, name) + res.counts[name])
    acc.max_frame_bytes = max(acc.max_frame_bytes, res.counts["max_frame_bytes"])
    for e in res.entropies:
        acc.entropy += e
    T = len(res.agree)
    pos = (torch.arange(T) % cfg.gop).numpy()
    acc.agree += res.agree_sum
    acc.frames += T
    acc.mse += res.mse_sum
    np.add.at(acc.pos_agree, pos, res.agree)
    np.add.at(acc.pos_mse, pos, res.mse)
    np.add.at(acc.pos_count, pos, 1)


@torch.no_grad()
def _evaluate(parts: list, feats, ref_pred, tail, tail_dev) -> list[_CondResult]:
    """復元した特徴を tail に通し、条件ごとの結果を返す。

    parts は条件ごとの (送信の集計値 _Accumulator, 復元した特徴 recon[T, ...], エントロピーの list)。
    全ての条件の recon をつなげて、tail を 1 回のバッチで呼ぶ。
    """
    T = feats.shape[0]
    recons = [recon for _, recon, _ in parts]
    batch = torch.cat(recons) if len(recons) > 1 else recons[0]
    preds = tail(batch.to(tail_dev)).argmax(-1).cpu()
    out = []
    for i, (part, recon, entropies) in enumerate(parts):
        agree = (preds[i * T : (i + 1) * T] == ref_pred).double()
        mse = (recon - feats).pow(2).flatten(1).mean(1).double()
        counts = {name: getattr(part, name) for name in _COUNT_FIELDS}
        counts["max_frame_bytes"] = part.max_frame_bytes
        out.append(_CondResult(counts, entropies, agree.numpy(), mse.numpy(), int(agree.sum()), float(mse.sum())))
    return out


@torch.no_grad()
def _decode_recon(encoded: EncodedClip, feats, cfg, loss_cfg, seed, clip, acc: _Accumulator, restorer=None, fec: float = 0.0, arq: int = 0):
    """符号化済みの 1 クリップにロスを起こして復号し、(復元した特徴, フレームごとのエントロピーの list) を返す。

    送信量などの整数の集計値は acc に加算する。損失の乱数はクリップとシードで決まり、フレームごとに drop を 1 回呼ぶ。
    """
    loss = build_loss_model(loss_cfg, _clip_seed(seed, clip))
    dec = TemporalDecoder(cfg.concealment, restorer=restorer.restore if restorer is not None else None)

    recon = torch.empty_like(feats)
    entropies = []
    for t, (frame, layout) in enumerate(zip(encoded.frames, encoded.layouts)):
        lost = _transmit(layout, loss, fec, acc, frame, encoded.bits, arq)
        recon[t] = dec.decode(frame, received_mask(lost, layout.assign) if lost.any() else None)
        entropies.append(encoded.entropy[t])
    return recon, entropies


def encode_codec_clip(feats, cfg, scheme, qp: int):
    """codec（H.264）の方式で 1 クリップを符号化する（ロスによらないので、全ての損失条件で使い回す）。"""
    from splitcomp.temporal.videocodec import H264FeatureCodec

    return H264FeatureCodec(qp, scheme_gop(cfg, scheme), cfg.mtu).encode(feats)


@torch.no_grad()
def _codec_recon(encoded, feats, cfg, scheme, loss_cfg, seed, clip, acc: _Accumulator):
    """codec（H.264）で符号化済みの 1 クリップにロスを起こして復号し、(復元した特徴, フレームごとのエントロピーの list) を返す。

    スライス 1 つ = 1 パケットとして :func:`_transmit` でロスを起こす（FEC・ARQ も同じように使える）。
    エントロピーの列には、スライスのペイロードの 1 要素あたりのビット数を入れる。
    """
    from splitcomp.temporal.videocodec import decode_h264

    loss = build_loss_model(loss_cfg, _clip_seed(seed, clip))
    lost_all = []
    for frame in encoded.frames:
        lost = _transmit(frame.layout, loss, scheme.fec, acc, None, 0, scheme.arq)
        lost_all.append(lost if lost.any() else None)
    recon = decode_h264(encoded, lost_all)
    numel = math.prod(encoded.shape)
    entropies = [sum(len(s) for s in f.slices) * 8 / numel for f in encoded.frames]
    return recon, entropies


def decode_clip(
    encoded: EncodedClip, feats, ref_pred, tail, tail_dev, cfg, loss_cfg, seed, clip, acc: _Accumulator, restorer=None, fec: float = 0.0, arq: int = 0
) -> None:
    """符号化済みの 1 クリップにロスを起こして復号し、tail を通して acc に加算する。

    損失の乱数はクリップとシードで決まり、フレームごとに drop を 1 回呼ぶので、条件ごとに独立に再現できる。
    restorer（LossRestorer）を渡すと、P フレームでロスが起きたときに欠けた要素を補う。
    fec > 0 なら、各フレームにパリティを付けて送り、落ちた数がパリティ数以下ならクラウドで全て復元する（:func:`_transmit`）。
    arq ≠ 0 なら、落ちたパケットを再送する（:func:`_transmit`）。
    """
    part = _Accumulator(cfg.gop)
    recon, entropies = _decode_recon(encoded, feats, cfg, loss_cfg, seed, clip, part, restorer, fec, arq)
    (res,) = _evaluate([(part, recon, entropies)], feats, ref_pred, tail, tail_dev)
    _apply(acc, res, cfg)


def _layout_cached(idx: torch.Tensor, bits: int, cfg, cache: dict | None) -> tuple[PacketLayout, float]:
    """量子化インデックス idx の (パケット分割, エントロピー)。cache（dict）を渡すと、同じ idx の結果を使い回す。

    キーは idx の内容のハッシュで、当たったときは idx が本当に同じかを確かめてから使う（結果は使い回さない場合と完全に一致する）。
    """
    if cache is None:
        return entropy_layout(idx, bits, cfg.mtu, cfg.interleave, perm=packing_perm(cfg, idx.numel())), entropy_bits(idx)
    key = hashlib.blake2b(idx.numpy().tobytes(), digest_size=16).digest()
    hit = cache.get(key)
    if hit is not None and torch.equal(hit[0], idx):
        return hit[1], hit[2]
    layout, entropy = entropy_layout(idx, bits, cfg.mtu, cfg.interleave, perm=packing_perm(cfg, idx.numel())), entropy_bits(idx)
    cache[key] = (idx, layout, entropy)
    return layout, entropy


@torch.no_grad()
def _rdc_recon(
    feats,
    cfg,
    scheme,
    bits,
    loss_cfg,
    seed,
    clip,
    acc: _Accumulator,
    restorer=None,
    encoded: EncodedClip | None = None,
    layout_cache: dict | None = None,
    nack_params=None,
):
    """D+DZ+RPS で 1 クリップを符号化・ロス・復号し、(復元した特徴, フレームごとのエントロピーの list) を返す（:func:`rdc_clip` の本体）。

    nack_params は nack: rdo の校正値（この target・ビット数の RdoParams）。
    """
    T = feats.shape[0]
    loss = build_loss_model(loss_cfg, _clip_seed(seed, clip))
    enc = make_encoder(cfg, scheme, bits, rdc=True)
    dec = TemporalDecoder(cfg.concealment, restorer=restorer.restore if restorer is not None else None)
    policy = build_nack_policy(
        scheme.nack, scheme.nack_threshold, scheme.nack_window, nack_params, scheme_gop(cfg, scheme), scheme.feedback_delay
    )
    arriving: dict[int, list[int]] = defaultdict(list)  # 端末に届くフレーム番号 → その時に届く NACK（壊れたフレームの番号）

    recon = torch.empty_like(feats)
    entropies = []
    for t in range(T):
        for s in arriving.pop(t, []):
            enc.nack(s)
        frame = enc.encode(feats[t])
        if encoded is not None and not enc.nacked:
            # この GoP でまだ NACK を受けていないので、フィードバックなしの符号化と同じフレーム
            frame, layout, entropy = encoded.frames[t], encoded.layouts[t], encoded.entropy[t]
        else:
            layout, entropy = _layout_cached(frame.idx, bits, cfg, layout_cache)
        lost = _transmit(layout, loss, scheme.fec, acc, frame, bits, scheme.arq)
        mask = received_mask(lost, layout.assign) if lost.any() else None
        recon[t] = dec.decode(frame, mask)
        # クラウドが NACK を返すかどうかは NACK ポリシーで決める（any なら 1 パケットでも落ちたら。D+DZ+RPS+ANY）
        report = FrameReport(t, frame.kind, frame.ref, layout.num_packets, int(lost.sum()))
        if mask is not None:
            report.lost_frac = 1.0 - mask.float().mean().item()
            if policy.needs_damage:
                base = recon[frame.ref] if frame.kind == "P" else (recon[t - 1] if t > 0 else None)
                report.damage = estimate_damage(frame, mask, base)
        if policy.needs_online_stats:
            _online_stats(report, frame, mask, layout, recon, t, enc, scheme, bits, _clip_seed(seed, clip))
        if policy.should_nack(report):
            arriving[t + scheme.feedback_delay].append(t)
            acc.nacks += 1
            acc.feedback_bytes += RDC_NACK_BYTES
        entropies.append(entropy)
    acc.forced_intra += enc.forced_intra
    return recon, entropies


def _online_stats(report: FrameReport, frame, mask, layout, recon, t: int, enc, scheme, bits: int, seed: int = 0) -> None:
    """nack: rdo_d が使う、クラウドが受け取ったフレームから求まる見積もりを report に入れる（:class:`splitcomp.temporal.nack.RdoD`）。

    rate_bits / coarse_bits / coarse_error: 届いた要素について、今のステップ幅 q と 1 bit 粗いステップ幅 2q での送信量と、
        増える量子化誤差（λ = −d ln R / dD を求める用）。量子化済みの値をそのまま粗くすると、ちょうど中間の値の丸めで誤差を
        約 2 倍に見積もるので、各値に、そのインデックスのビンの中で一様なゆらぎを足して「本来の値」を近似してから 2q で量子化し直す
        （sym はビンの中心が再構成値なので U(−q/2, q/2)。dz は 0 以外のビンが再構成値 kq から符号の向きに [−0.25q, 0.75q)、
        0 のビンが ±0.75q）。q での誤差は「本来の値」と実際の再構成値の差、2q での誤差は粗い再構成値との差で、その差が ΔD。
        送信量も実際に送ったインデックス（q）と、粗いインデックス（2q）で同じ要素について比べる。
        ゆらぎの乱数は seed（クリップとシード）とフレーム番号で決める。全てのパケットが落ちたフレームでは 0 のまま。
        bits = 2 のとき、1 bit 粗い量子化器のインデックスは [−1, 0] で正の値が 0 に潰れるので、ΔD が大きく λ が小さく出る。
    hold_ratio: 直前のフレームとの差のエネルギー比（送り直した I フレームの欠けを直前の f̂ で補ったときの誤差の見込み）。
    gap_rate: 参照の距離 g → このフレームを g フレーム前の f̂（前の GoP のものも使う。クリップの先頭より前には戻らない）との差で
        送ったときの送信量の、距離 1 のときに対する比（P フレームのステップ幅で量子化したエントロピーの比）。
        参照し直す先が GoP 先頭の I フレームのときも、距離どおりに見積もる。
    """
    report.num_bytes = layout.bytes
    if t > 0:
        report.hold_ratio = float((recon[t] - recon[t - 1]).pow(2).mean() / recon[t].pow(2).mean().clamp_min(1e-12))
    _set_gap_rate(report, frame, recon, t, enc, bits)
    sel = mask.reshape(-1) if mask is not None else torch.ones(frame.idx.numel(), dtype=torch.bool)
    n = int(sel.sum())
    if n == 0:
        return
    mode = "sym" if frame.kind == "I" else enc.p_quant
    idx = frame.idx.reshape(-1)[sel]
    value = dequantize(idx, frame.q)
    offset = _bin_dither(idx, frame.q, mode, torch.Generator().manual_seed(seed * 1000 + t))
    approx = value + offset
    coarse, cq = quantize(approx, max(bits - 1, 1), mode, enc.clip, enc.theta, enc.full_range, 2 * frame.q)
    energy = recon[t].reshape(-1)[sel].pow(2).sum().clamp_min(1e-12)
    d_fine = offset.pow(2).sum()
    d_coarse = (dequantize(coarse, cq) - approx).pow(2).sum()
    report.rate_bits = entropy_bits(idx) * n
    report.coarse_bits = entropy_bits(coarse) * n
    report.coarse_error = float((d_coarse - d_fine).clamp_min(0) / energy)


def _bin_dither(idx: torch.Tensor, q: float, mode: str, gen: torch.Generator) -> torch.Tensor:
    """インデックス idx のビンの中で一様なゆらぎ（再構成値 idx·q からのずれ）。idx·q + ゆらぎ は、同じ q で量子化すると idx に戻る。

    sym: ビンは再構成値を中心に ±q/2。dz: 0 以外のビンは再構成値から符号の向きに [−0.25q, 0.75q)、0 のビンは ±0.75q。
    """
    u = torch.rand(idx.numel(), generator=gen).reshape(idx.shape)
    if mode == "dz":
        return torch.where(idx == 0, (2 * u - 1) * 0.75, (u - 0.25) * torch.sign(idx.float())) * q
    return (u - 0.5) * q


def _set_gap_rate(report: FrameReport, frame, recon, t: int, enc, bits: int) -> None:
    """report.gap_rate（参照の距離 g → 距離 1 に対する送信量の比の見積もり）を入れる（:func:`_online_stats` を参照）。"""
    step = frame.q if frame.kind == "P" else (enc.q_intra * enc.p_step_scale if enc.p_step == "intra" else None)
    cache: dict[int, float] = {}

    def entropy_at(g: int) -> float:
        s = max(t - g, 0)
        if s not in cache:
            idx, _ = quantize(recon[t] - recon[s], bits, enc.p_quant, enc.clip, enc.theta, enc.full_range, step)
            cache[s] = entropy_bits(idx)
        return cache[s]

    def gap_rate(g: int) -> float:
        if t == 0:
            return 1.0
        base = entropy_at(1)
        return entropy_at(g) / base if base > 0 else 1.0

    report.gap_rate = gap_rate


#: D+DZ+RPS の NACK 1 つのバイト数（壊れたフレームの番号 u32）
RDC_NACK_BYTES = 4
#: SDC のロス報告 1 つのヘッダのバイト数（フレーム番号 u32 + パケット数 u16）。本体はパケット数ビットのビット列
SYNC_REPORT_HEADER = 6


@torch.no_grad()
def _sync_recon(
    feats, cfg, scheme, bits, loss_cfg, seed, clip, acc: _Accumulator, encoded: EncodedClip | None = None, layout_cache: dict | None = None
):
    """SDC で 1 クリップを符号化・ロス・復号し、(復元した特徴, フレームごとのエントロピーの list) を返す（端末とクラウドの閉ループ）。

    フレーム t でパケットが落ちると、クラウドは「どのパケットが落ちたか」を返し、端末はフレーム t + feedback_delay を
    符号化する前に受け取って、クラウドの f̂ を再現し直す（:meth:`TemporalEncoder.report_loss`）。報告の数を nacks に、
    大きさ（ヘッダ + パケット数ビット）を feedback_bytes に数える。フィードバック路ではロスは起きないとする。
    損失の乱数の使い方と、encoded / layout_cache による高速化は :func:`rdc_clip` と同じ（結果は使い回さない場合と完全に一致する）。
    """
    T = feats.shape[0]
    loss = build_loss_model(loss_cfg, _clip_seed(seed, clip))
    enc = make_encoder(cfg, scheme, bits, sync=True)
    dec = TemporalDecoder(cfg.concealment)
    arriving: dict[int, list] = defaultdict(list)  # 端末に届くフレーム番号 → その時に届くロス報告 (フレーム番号, 届いたマスク)

    recon = torch.empty_like(feats)
    entropies = []
    for t in range(T):
        for s, mask in arriving.pop(t, []):
            enc.report_loss(s, mask)
        frame = enc.encode(feats[t])
        if encoded is not None and not enc.diverged:
            # まだロスの報告を受けていないので、フィードバックなしの符号化と同じフレーム
            frame, layout, entropy = encoded.frames[t], encoded.layouts[t], encoded.entropy[t]
        else:
            layout, entropy = _layout_cached(frame.idx, bits, cfg, layout_cache)
        lost = _transmit(layout, loss, scheme.fec, acc, frame, bits)
        mask = received_mask(lost, layout.assign) if lost.any() else None
        recon[t] = dec.decode(frame, mask)
        if mask is not None:
            arriving[t + scheme.feedback_delay].append((t, mask))
            acc.nacks += 1
            acc.feedback_bytes += SYNC_REPORT_HEADER + math.ceil(layout.num_packets / 8)
        entropies.append(entropy)
    return recon, entropies


def rdc_clip(
    feats,
    ref_pred,
    tail,
    tail_dev,
    cfg,
    scheme,
    bits,
    loss_cfg,
    seed,
    clip,
    acc: _Accumulator,
    restorer=None,
    encoded: EncodedClip | None = None,
    layout_cache: dict | None = None,
    nack_params=None,
) -> None:
    """D+DZ+RPS で 1 クリップを符号化・ロス・復号し、tail を通して acc に加算する（端末とクラウドを 1 フレームずつ交互に動かす閉ループ）。

    フレーム t のロスを NACK ポリシー（scheme.nack。:mod:`splitcomp.temporal.nack`）が NACK に値すると判断すると、クラウドは t の NACK を返し、
    端末はフレーム t + feedback_delay を符号化する前に受け取る（D+DZ+RPS+ANY = nack: any は、パケットが 1 つでも落ちたら NACK）。
    フィードバック路ではロスは起きないとする。損失の乱数の使い方は :func:`decode_clip` と同じ（クリップとシードで決まり、
    フレームごとに drop を 1 回呼ぶ）なので、パケット数が同じ間は同じロスのパターンになる。

    encoded に同じ (方式, P の量子化, 系列数, ビット数) をフィードバックなしで符号化した結果（:func:`encode_clip`）を渡すと、
    今の GoP でまだ NACK を受けていない（= フィードバックなしと同じ符号化になる）フレームでは、そのパケット分割とエントロピーを
    使い回す（パケット分割が重いので。結果は使い回さない場合と完全に一致する）。
    layout_cache に dict を渡すと、NACK を受けた後のフレームでも、量子化インデックスが同じならパケット分割を使い回す
    （同じ dict を同じクリップ・方式・ビット数の損失条件の間で共有する。:func:`_layout_cached`）。
    scheme.fec > 0 なら FEC を併用し、FEC で復元できなかったフレームだけ NACK を返す。
    """
    part = _Accumulator(cfg.gop)
    recon, entropies = _rdc_recon(feats, cfg, scheme, bits, loss_cfg, seed, clip, part, restorer, encoded, layout_cache, nack_params)
    (res,) = _evaluate([(part, recon, entropies)], feats, ref_pred, tail, tail_dev)
    _apply(acc, res, cfg)


# ---------------------------------------------------------------------------
# 並列化（1 クリップの (方式, ビット数) 1 組 = 1 タスク）
# ---------------------------------------------------------------------------

#: メインプロセスが先に head を計算してタスクを投入しておくクリップ数（今のクリップの先に何本まで）
LOOKAHEAD = 2

#: タスクの実行に使う状態（:func:`_init_worker` で設定する。ワーカーを使わないときはメインプロセスで設定する）
_WORKER: dict = {}


def _init_worker(
    cfg, tail, tail_dev, restorers: dict, conditions: list, threads: int | None = None, reused_encodings=frozenset(), nack_params=None
) -> None:
    """タスクの実行に使う状態を設定する（ワーカープロセスの initializer。threads を渡すと torch のスレッド数をそれにする）。

    nack_params は nack: rdo の方式の校正値 {(方式名, ビット数): RdoParams}（今の target の分）。

    reused_encodings（複数の方式で同じになる符号化のキー）を渡すと、同じクリップの符号化をタスクの間で使い回す
    （ワーカーを使わず 1 プロセスで順に処理するとき用。ワーカーではメモリを食うので使い回さない）。
    """
    if threads:
        torch.set_num_threads(threads)
    _WORKER.clear()
    _WORKER.update(
        cfg=cfg,
        tail=tail,
        tail_dev=tail_dev,
        restorers=restorers,
        conditions=conditions,
        reused_encodings=reused_encodings,
        nack_params=nack_params or {},
        encodings=(None, {}),  # (クリップ番号, 符号化のキー → EncodedClip)
    )


@torch.no_grad()
def _run_task(clip: int, scheme_index: int, bits: int, feats, ref_pred) -> list[_CondResult]:
    """1 クリップの (方式, ビット数) 1 組を、全ての損失条件・シードについて処理し、条件の順に結果を返す。

    codec（H.264）の方式では bits の位置に QP が入る。

    符号化（損失条件によらないので 1 回）→ 条件ごとの復号（D+DZ+RPS は符号化と復号を交互に行う閉ループ）→ tail（全条件まとめて 1 回）。
    """
    w = _WORKER
    cfg = w["cfg"]
    scheme = cfg.schemes[scheme_index]
    restorer = w["restorers"].get(scheme.name)

    # 符号化が同じで復号だけ違う方式（D+DZ と D+DZ+R など）では、同じクリップの符号化を使い回す（1 プロセスで動かすときだけ）
    enc_key = encoding_key(scheme, bits)
    enc_clip, encodings = w["encodings"]
    if enc_clip != clip:
        encodings = {}
        w["encodings"] = (clip, encodings)
    if scheme.codec:
        # codec（H.264）の方式: bits の代わりに QP。符号化はロスによらないので 1 回だけ
        encoded = encodings.get(enc_key) or encode_codec_clip(feats, cfg, scheme, bits)
    else:
        encoded = encodings.get(enc_key) or encode_clip(feats, cfg, scheme, bits)
    if enc_key in w["reused_encodings"]:
        encodings[enc_key] = encoded

    # D+DZ+RPS で NACK を受けた後のフレームのパケット分割を、損失条件の間で使い回す
    # （SDC は報告を受けた後の量子化インデックスが損失条件ごとに違い、ほとんど当たらないので使わない）
    layout_cache = {} if scheme.rdc else None
    parts = []
    for loss_cfg, seed in w["conditions"]:
        part = _Accumulator(cfg.gop)
        if scheme.codec:
            recon, entropies = _codec_recon(encoded, feats, cfg, scheme, loss_cfg, seed, clip, part)
        elif scheme.rdc:
            recon, entropies = _rdc_recon(
                feats, cfg, scheme, bits, loss_cfg, seed, clip, part, restorer, encoded, layout_cache, w["nack_params"].get((scheme.name, bits))
            )
        elif scheme.sync:
            recon, entropies = _sync_recon(feats, cfg, scheme, bits, loss_cfg, seed, clip, part, encoded, layout_cache)
        else:
            recon, entropies = _decode_recon(encoded, feats, cfg, loss_cfg, seed, clip, part, restorer, scheme.fec, scheme.arq)
        parts.append((part, recon, entropies))
    return _evaluate(parts, feats, ref_pred, w["tail"], w["tail_dev"])


def available_cores() -> int:
    """このプロセスに割り当てられたコア数（os.sched_getaffinity が無い環境（macOS など）ではマシンのコア数）。"""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def limit_cpu_threads() -> int:
    """torch の CPU スレッド数を、このプロセスに割り当てられたコア数以下にして、使うスレッド数を返す。

    torch の既定はマシン全体の物理コア数なので、ジョブに一部のコアしか割り当てられていないと
    スレッドが多すぎて遅くなる。os.sched_getaffinity が無い環境（macOS など）では何もしない。
    """
    if hasattr(os, "sched_getaffinity"):
        n = len(os.sched_getaffinity(0))
        if torch.get_num_threads() > n:
            torch.set_num_threads(n)
    return torch.get_num_threads()


def target_name(target) -> str:
    return f"{target.model.name}/{target.split_point}"


def group_member_dir(group_dir: Path, targets: list, selected: bool) -> Path:
    """--group-dir のときの実行フォルダ: group_dir/<モデル名>_<分割点>（--target で絞っていなければ group_dir/all）。

    Slurm の配列ジョブでは、各ジョブが target（モデルと分割点の組）1 つずつを同じ group_dir の下の別々のフォルダに書く。
    ファイルを共有しないので、ジョブ同士で書き込みがぶつからない。
    同じモデルの分割点が複数ある（論文の 12 条件）ので、フォルダ名には分割点も入れる。target が複数なら + でつなぐ。

    以前の形式（group_dir/<モデル名>、モデル名だけのフォルダ）があり、その config.yaml の targets が
    選んだ targets と同じなら、そのフォルダを返す（以前の実行の続きから再開できるように）。
    """
    group_dir = Path(group_dir)
    if not selected:
        return group_dir / "all"
    names = [target_name(t) for t in targets]
    legacy = group_dir / "+".join(dict.fromkeys(t.model.name for t in targets))
    if (legacy / "config.yaml").exists():
        try:
            old_names = [target_name(t) for t in load_config(PacketLossConfig, legacy / "config.yaml", []).targets]
        except Exception as e:  # 読めない config.yaml のせいで、関係の無い条件の実行まで止めない
            print(f"警告: {legacy / 'config.yaml'} が読めないので、以前の形式のフォルダとしては使いません: {e}")
            old_names = None
        if old_names == names:
            return legacy
    return group_dir / "+".join(n.replace("/", "_") for n in names)


def select_targets(targets: list, names: list[str] | None) -> list:
    """names（モデル名・「モデル名/分割点」・0 始まりの番号）に一致する target を、設定ファイルの順で返す。

    names が空なら全ての target を返す。一致しない名前があればエラーにする。
    """
    if not names:
        return list(targets)
    chosen = set()
    for name in names:
        if name.isdigit() and int(name) < len(targets):
            hits = [int(name)]
        else:
            hits = [i for i, t in enumerate(targets) if name in (t.model.name, target_name(t))]
        if not hits:
            candidates = ", ".join(f"{i}: {target_name(t)}" for i, t in enumerate(targets))
            raise SystemExit(f"--target {name!r} に一致する target がありません。候補: {candidates}")
        chosen.update(hits)
    return [t for i, t in enumerate(targets) if i in chosen]


def select_schemes(schemes: list, names: list[str] | None) -> list:
    """names（方式名）に一致する方式を、設定ファイルの順で返す。

    names が空なら全ての方式を返す。一致しない名前があればエラーにする。
    """
    if not names:
        return list(schemes)
    names = [upgrade_legacy_rdc_name(n) for n in names]  # 旧名（RDC / RDC3 / RDC+F5 などや D+DZ+PRS）で指定しても受け付ける
    known = {s.name for s in schemes}
    unknown = [n for n in names if n not in known]
    if unknown:
        raise SystemExit(f"--scheme {', '.join(unknown)} に一致する方式がありません。候補: {', '.join(s.name for s in schemes)}")
    return [s for s in schemes if s.name in names]


# ---------------------------------------------------------------------------
# 途中保存・再開
# ---------------------------------------------------------------------------


def resume_config(run_dir: Path, overrides: list[str]) -> PacketLossConfig:
    """再開する実行フォルダの config.yaml から設定を読む。

    条件が変わると前回分と結果が混ざるので、上書きはデバイス（devices.*）だけ許す。
    shuffle を入れる前の実行フォルダ（config.yaml に shuffle が無い）は、当時の動作どおり shuffle=false として読む。
    NACK ポリシーを入れる前の実行フォルダ（方式に nack が無い）は、当時の動作どおり nack: any として読む
    （TemporalSchemeConfig.nack の既定値を変えても、続きが別のポリシーで計算されないように）。
    """
    path = run_dir / "config.yaml"
    if not path.exists():
        raise SystemExit(f"--resume: {path} がありません（packet_loss_sweep.py の実行フォルダを指定してください）")
    bad = [o for o in overrides if not o.startswith("devices.")]
    if bad:
        raise SystemExit(f"--resume では devices.* 以外の設定は変更できません: {bad}")
    saved = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if "shuffle" not in saved:
        print(f"{path} に shuffle がないので（並べ替えを入れる前の実行）、shuffle=false で再開します")
        overrides = [*overrides, "shuffle=false"]
    cfg = load_config(PacketLossConfig, path, overrides)
    saved_schemes = saved.get("schemes") or []
    if len(saved_schemes) == len(cfg.schemes):
        for raw, s in zip(saved_schemes, cfg.schemes):
            if isinstance(raw, dict) and "nack" not in raw:
                s.nack = "any"
    return cfg


def _read_jsonl(path: Path) -> list[dict]:
    """JSONL を読む。壊れた行（書き込み途中で止まった最終行など）は読み飛ばす。"""
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def _row_target(row: dict) -> str:
    return f"{row['model']}/{row['split_point']}"


def finished_targets(run_dir: Path, cfg: PacketLossConfig) -> set[str]:
    """results.jsonl に全条件の行がそろっている target の名前（モデル名/分割点）。

    チェックポイントの無い旧バージョンの実行フォルダでも、これで終わったモデルが分かる。
    """
    # codec（H.264）の方式は bits の代わりに qp の数だけ行が出る
    expected = sum(len(scheme_rates(cfg, s)) for s in cfg.schemes) * len(cfg.losses)
    counts = Counter(_row_target(r) for r in _read_jsonl(run_dir / "results.jsonl"))
    return {name for name, n in counts.items() if n >= expected}


def prune_unfinished(run_dir: Path, done: set[str]) -> None:
    """results / gop_curve の jsonl から、終わっていない target の行と壊れた行を取り除く（やり直す分の重複を防ぐ）。

    旧名（RDC / RDC3 / RDC+F5 などや D+DZ+PRS、rps / prs 列）の行は、ここで D+DZ+RPS の名前に読み替える（再開後の行と名前をそろえるため）。
    """
    for name in ("results", "gop_curve"):
        path = run_dir / f"{name}.jsonl"
        if not path.exists():
            continue
        rows = [upgrade_legacy_rdc_row(r) for r in _read_jsonl(path) if _row_target(r) in done]
        tmp = path.with_suffix(".jsonl.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        os.replace(tmp, path)


def save_checkpoint(run_dir: Path, target, next_clip: int, num_clips: int, shape: list[int], accs: dict) -> None:
    """実行中の target の途中経過（次に処理するクリップ番号と集計値）を保存する。

    書き込み中に止まっても前回のチェックポイントが壊れないよう、一時ファイルに書いてから置き換える。
    """
    state = {
        "target": target_name(target),
        "next_clip": next_clip,
        "num_clips": num_clips,
        "shape": shape,
        "accs": {key: vars(acc) for key, acc in accs.items()},
    }
    path = run_dir / CHECKPOINT
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(state, f)
    os.replace(tmp, path)


def load_checkpoint(run_dir: Path, target, num_clips: int, gop: int) -> tuple[int, list[int], dict] | None:
    """target のチェックポイントがあれば (次のクリップ番号, 特徴の形状, 集計値) を返す。無ければ None。"""
    path = run_dir / CHECKPOINT
    if not path.exists():
        return None
    with open(path, "rb") as f:
        state = pickle.load(f)
    if state["target"] != target_name(target):
        return None
    if state["num_clips"] != num_clips:
        raise SystemExit(f"チェックポイントのクリップ数 {state['num_clips']} が現在のデータセット {num_clips} 本と違います")
    accs = {}
    for key, fields in state["accs"].items():
        acc = _Accumulator(gop)
        vars(acc).update(fields)
        # キーは (方式名, ビット数, 損失条件, シード)。旧名の方式名（RDC / RDC3 / RDC+F5 などや D+DZ+PRS）は D+DZ+RPS の名前に読み替える
        accs[(upgrade_legacy_rdc_name(key[0]), *key[1:])] = acc
    return state["next_clip"], state["shape"], accs


def validate_schemes(cfg: PacketLossConfig) -> None:
    """方式の設定を確かめる。おかしければ SystemExit。"""
    dup = sorted({s.name for s in cfg.schemes if [t.name for t in cfg.schemes].count(s.name) > 1})
    if dup:  # 集計のキーが方式名なので、同じ名前があると結果が混ざる（旧名 RDC 系・D+DZ+PRS の読み替えで重なった場合も含む）
        raise SystemExit(f"方式名が重複しています: {dup}")
    for s in cfg.schemes:
        if s.sync and (s.scheme != "dpcm" or s.rdc or s.restorer or s.arq or s.codec):
            raise SystemExit(f"方式 {s.name}: sync（SDC）は scheme: dpcm だけで使え、rdc / restorer / arq / codec とは併用できません")
        if s.sync and not 1 <= s.feedback_delay <= scheme_gop(cfg, s) + 1:
            # 端末がクラウドの f̂ を再現する窓は前の GoP の先頭以降なので、それより古いフレームの報告は再現に反映できない
            raise SystemExit(f"方式 {s.name}: SDC の feedback_delay は 1 以上、GoP + 1 以下にしてください: {s.feedback_delay}")
        if s.rdc and (s.scheme == "fd" or s.feedback_delay < 1):
            raise SystemExit(f"方式 {s.name}: rdc は fd 以外で、feedback_delay は 1 以上にしてください")
        if s.nack not in NACK_POLICIES:
            raise SystemExit(f"方式 {s.name}: 未知の nack です: {s.nack!r}（使えるもの: {NACK_POLICIES}）")
        # 名前と中身をそろえる: D+DZ+RPS / D+DZ+RPS<d> は既定の F5（frame、しきい値 5%、rdc_fallback: intra）、+ANY の付く方式は any
        if re.fullmatch(r"D\+DZ\+RPS\d*", s.name):
            threshold = s.nack_threshold if s.nack_threshold is not None else DEFAULT_THRESHOLDS.get(s.nack)
            if not (s.rdc and s.nack == "frame" and threshold == 0.05 and s.rdc_fallback == "intra"):
                raise SystemExit(f"方式 {s.name}: D+DZ+RPS は rdc: true で既定の F5（nack: frame・しきい値 0.05・rdc_fallback: intra）にしてください。"
                                 f"ほかの NACK ポリシーには D+DZ+RPS+ANY（nack: any）や D+DZ+RPS+F10 などの名前を付けます")
        if s.name.startswith("D+DZ+RPS") and "+ANY" in s.name and s.nack != "any":
            raise SystemExit(f"方式 {s.name}: +ANY の付く方式は nack: any にしてください（今は {s.nack!r}）")
        if s.rdc_fallback not in ("intra", "ref"):
            raise SystemExit(f"方式 {s.name}: rdc_fallback は intra / ref のどちらかにしてください: {s.rdc_fallback!r}")
        # nack_window: 3 は以前の既定値で、以前の実行フォルダの config.yaml には全方式に入っている（--resume で読めるよう許す）
        window_set = s.nack_window not in ("default", 3)
        # rdc でない方式の nack は使わないので、値は問わない（以前の実行フォルダの config.yaml には、その頃の既定値 any / frame が
        # 全方式に入っている。既定をまた変えても --resume で読めるように）
        if not s.rdc and (s.nack_threshold is not None or s.rdc_fallback != "intra" or window_set):
            raise SystemExit(f"方式 {s.name}: nack_threshold / nack_window / rdc_fallback は rdc: true の方式でだけ指定できます")
        if s.nack_window not in (None, "default") and (not isinstance(s.nack_window, int) or s.nack_window < 1):
            raise SystemExit(f"方式 {s.name}: nack_window は 1 以上の整数か null にしてください: {s.nack_window}")
        if window_set and s.nack not in ESTIMATING:
            raise SystemExit(f"方式 {s.name}: nack_window は {'/'.join(ESTIMATING)} でだけ指定できます（nack: {s.nack}）")
        if s.nack_threshold is not None:
            if DEFAULT_THRESHOLDS.get(s.nack) is None:
                raise SystemExit(f"方式 {s.name}: nack: {s.nack} は nack_threshold を使いません")
            if not isinstance(s.nack_threshold, (int, float)) or s.nack_threshold < 0:
                raise SystemExit(f"方式 {s.name}: nack_threshold は 0 以上の数にしてください: {s.nack_threshold!r}")
            if s.nack == "quantile" and not 0 < s.nack_threshold < 1:
                raise SystemExit(f"方式 {s.name}: quantile の nack_threshold（分位点 q）は 0 より大きく 1 より小さくしてください: "
                                 f"{s.nack_threshold}")
        if s.nack_calibration is not None and not (s.rdc and s.nack == "rdo"):
            raise SystemExit(f"方式 {s.name}: nack_calibration は nack: rdo の方式でだけ指定できます")
        if s.rdc and s.nack == "rdo":
            if not s.nack_calibration:
                raise SystemExit(f"方式 {s.name}: nack: rdo には nack_calibration（scripts/nack_calibrate.py の出力の JSON）が要ります")
            if (cfg.concealment != "hold" or not cfg.shuffle or s.restorer or s.streams != 1 or s.rdc_fallback != "intra"
                    or s.gop is not None):
                raise SystemExit(f"方式 {s.name}: nack: rdo は concealment: hold・shuffle: true・restorer なし・streams: 1・"
                                 "rdc_fallback: intra・方式ごとの gop なしでだけ使えます（校正値の測り方と、損得の見積もりの前提）")
            if s.nack_threshold is not None and s.nack_threshold <= 0:
                raise SystemExit(f"方式 {s.name}: rdo の nack_threshold（交換レートの倍率）は 0 より大きくしてください: {s.nack_threshold}")
        if s.rdc and s.nack == "rdo_d":
            if cfg.concealment != "hold" or not cfg.shuffle or s.restorer or s.streams != 1 or s.rdc_fallback != "intra":
                raise SystemExit(f"方式 {s.name}: nack: rdo_d は concealment: hold・shuffle: true・restorer なし・streams: 1・"
                                 "rdc_fallback: intra の方式でだけ使えます（届いた要素が欠けた要素の代表になることと、損得の見積もりの前提）")
            if s.nack_threshold is not None and s.nack_threshold <= 0:
                raise SystemExit(f"方式 {s.name}: rdo_d の nack_threshold（λ の倍率）は 0 より大きくしてください: {s.nack_threshold}")
        if s.rdc and s.nack == "damage" and (cfg.concealment != "hold" or s.restorer):
            raise SystemExit(f"方式 {s.name}: nack: damage は concealment: hold で、restorer なしの方式でだけ使えます（誤差の推定の前提）")
        if s.fec < 0:
            raise SystemExit(f"方式 {s.name}: fec（パリティの比率）は 0 以上にしてください: {s.fec}")
        if s.arq < -1:
            raise SystemExit(f"方式 {s.name}: arq（再送の最大回数）は 0 以上か、無制限の -1 にしてください: {s.arq}")
        if s.arq and (s.fec or s.rdc):
            # rdc と併用すると、nacks_per_frame に再送の要求と D+DZ+RPS の NACK が混ざるので禁止する
            raise SystemExit(f"方式 {s.name}: arq は fec / rdc と併用できません")
        if s.arq < 0 and any(l.p >= 1 for l in cfg.losses):
            raise SystemExit(f"方式 {s.name}: 損失率 1 の条件があると、arq: -1（全て届くまで再送）が終わりません")
        if s.qp is not None and s.codec is None:
            raise SystemExit(f"方式 {s.name}: qp は codec を使う方式でだけ指定できます")
        if s.gop is not None and s.gop < 1:
            raise SystemExit(f"方式 {s.name}: gop は 1 以上にしてください: {s.gop}")
        if s.codec is not None:
            if s.codec != "h264":
                raise SystemExit(f"方式 {s.name}: codec は h264 だけ使えます: {s.codec!r}")
            if not isinstance(s.qp, list) or not s.qp:
                raise SystemExit(f"方式 {s.name}: codec を使う方式には qp の一覧（例: [22, 27, 32, 37, 42]）が必要です")
            if any(not isinstance(q, int) or not 0 <= q <= 51 for q in s.qp):
                raise SystemExit(f"方式 {s.name}: qp は 0〜51 の整数にしてください: {s.qp}")
            if s.rdc or s.restorer or s.streams != 1:
                raise SystemExit(f"方式 {s.name}: codec を使う方式では rdc / restorer / streams は使えません")
        if s.restorer and not Path(s.restorer).exists():
            raise SystemExit(
                f"方式 {s.name} のロス補修 net {s.restorer} がありません。先に scripts/train_restorer.py で学習するか、"
                f"設定の schemes からこの方式を外してください"
            )


def load_calibrations(cfg: PacketLossConfig) -> dict[str, dict]:
    """nack: rdo の方式の校正値を読み、{target 名: {(方式名, ビット数): RdoParams}} を返す（rdo の方式が無ければ値は空の dict）。

    全ての target・ビット数の校正値がそろっていなければ、実行を始める前に止める。
    """
    out: dict[str, dict] = {target_name(t): {} for t in cfg.targets}
    files: dict[str, dict] = {}
    for s in cfg.schemes:
        if not (s.rdc and s.nack == "rdo"):
            continue
        if s.nack_calibration not in files:
            path = Path(s.nack_calibration)
            if not path.exists():
                raise SystemExit(f"方式 {s.name}: 校正値の JSON がありません: {path}（先に scripts/nack_calibrate.py で作ってください）")
            try:
                files[s.nack_calibration] = load_rdo_calibration(path)
            except ValueError as e:
                raise SystemExit(f"方式 {s.name}: {e}") from e
        calib = files[s.nack_calibration]
        for t in cfg.targets:
            name = target_name(t)
            for b in scheme_rates(cfg, s):
                if b not in calib.get(name, {}):
                    raise SystemExit(f"方式 {s.name}: {s.nack_calibration} に {name} の {b} bit の校正値がありません"
                                     "（この設定で scripts/nack_calibrate.py を実行し直してください）")
                params = calib[name][b]
                if params.bits != sorted(scheme_rates(cfg, s)) or params.gop != scheme_gop(cfg, s):
                    raise SystemExit(f"方式 {s.name}: {name} の校正値は bits={params.bits}・gop={params.gop} で測ったもので、"
                                     f"この設定（bits={sorted(scheme_rates(cfg, s))}・gop={scheme_gop(cfg, s)}）と違います"
                                     "（μ はビット数の隣の点との差分なので、この設定で scripts/nack_calibrate.py を実行し直してください）")
                out[name][(s.name, b)] = params
    return out


def main() -> None:
    def extra(p):
        p.add_argument("--target", action="append", metavar="NAME", help="実行する target（モデル名・モデル名/分割点・番号）。複数回指定可。省略時は全て")
        p.add_argument("--scheme", action="append", metavar="NAME", help="実行する方式（設定の schemes の name）。複数回指定可。省略時は全て")
        p.add_argument("--list-targets", action="store_true", help="設定にある target を番号付きで表示して終了する")
        p.add_argument("--resume", type=Path, metavar="RUN_DIR", help="途中で止まった実行フォルダの続きから再開する（設定はそのフォルダの config.yaml を使う）")
        p.add_argument(
            "--group-dir",
            type=Path,
            metavar="DIR",
            help="実行フォルダを DIR/<モデル名>_<分割点>（--target なしなら DIR/all）にする。Slurm の配列ジョブで全条件の結果を 1 つのフォルダに"
            "まとめるため。そのフォルダが既にあれば、続きから再開する（設定はそのフォルダの config.yaml を使う）",
        )
        p.add_argument(
            "--workers",
            type=int,
            default=None,
            metavar="N",
            help="(方式, ビット数) を並列に処理するワーカープロセスの数（既定: 割り当てられたコア数）。1 ならワーカーを使わない",
        )

    cfg, args = parse_cli(PacketLossConfig, __doc__, extra_args=extra)
    if args.resume:
        if args.config or args.target or args.scheme:
            print("--resume では実行フォルダの config.yaml を使うので、--config / --target / --scheme は無視します")
        cfg = resume_config(args.resume, args.overrides)
    if args.list_targets:
        for i, t in enumerate(cfg.targets):
            print(f"{i}: {target_name(t)}")
        return
    if not args.resume:
        cfg.targets = select_targets(cfg.targets, args.target)
        cfg.schemes = select_schemes(cfg.schemes, args.scheme)
    group_run_dir = None
    if args.group_dir and not args.resume:
        group_run_dir = group_member_dir(args.group_dir, cfg.targets, bool(args.target))
        if (group_run_dir / "config.yaml").exists():
            # 同じ配列ジョブのフォルダに投げ直した（時間切れ・失敗した条件のやり直し）: 続きから再開する
            # 投げ直すときに前と同じ EXTRA（key=value の上書き）を付けても止まらないように、devices.* 以外の上書きは無視する
            ignored = [o for o in args.overrides if not o.startswith("devices.")]
            print(
                f"{group_run_dir} は既にあるので、続きから再開します（設定はそのフォルダの config.yaml を使い、--config / --scheme"
                + (f" と上書き {ignored}" if ignored else "")
                + " は無視します）"
            )
            args.resume = group_run_dir
            args.overrides = [o for o in args.overrides if o.startswith("devices.")]
            cfg = resume_config(args.resume, args.overrides)
            group_run_dir = None
    validate_schemes(cfg)
    calibrations = load_calibrations(cfg)
    set_seed(cfg.seed)
    threads = limit_cpu_threads()
    print(f"CPU スレッド数: {threads}")
    head_dev, tail_dev = resolve_device(cfg.devices.head), resolve_device(cfg.devices.tail)
    print(f"デバイス: head={head_dev}, tail={tail_dev}")
    workers = args.workers if args.workers is not None else available_cores()
    if workers > 1 and tail_dev.type != "cpu":
        print(f"tail が {tail_dev} なので、ワーカープロセスは使わず 1 プロセスで処理します（並列化は tail が cpu のときだけ）")
        workers = 1
    workers = max(1, workers)
    print(f"ワーカープロセス数: {workers}" + ("（使わない）" if workers == 1 else "（各 1 スレッド）"))
    done: set[str] = set()
    if args.resume:
        run_dir = args.resume
        done = finished_targets(run_dir, cfg)
        prune_unfinished(run_dir, done)
        meta_path = run_dir / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        meta.setdefault("resumed_at", []).append(dt.datetime.now().isoformat(timespec="seconds"))
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"再開します: {run_dir}（終わっている target: {', '.join(sorted(done)) or 'なし'}）")
    else:
        if group_run_dir is not None:
            run_dir = group_run_dir
            run_dir.mkdir(parents=True, exist_ok=True)
        else:
            # 一部の target だけを実行する場合は、どのモデルの結果か分かるようにフォルダ名に入れる
            name = cfg.experiment_name
            if args.target:
                name += "_" + "+".join(dict.fromkeys(t.model.name for t in cfg.targets))
            run_dir = make_run_dir(cfg.output_dir, name)
        save_run_info(
            run_dir, to_dict(cfg), {"head_device": str(head_dev), "tail_device": str(tail_dev), "cpu_threads": threads, "workers": workers}
        )
        print(f"結果の保存先: {run_dir}")
    print(f"途中で止まったら次のコマンドで再開できます: python scripts/packet_loss_sweep.py --resume {run_dir}")

    # ロス補修 net は方式ごとに 1 回だけ読み込む（モデル共通なので全ての target で同じものを使う）
    restorers = {s.name: load_restorer(s.restorer, tail_dev) for s in cfg.schemes if s.restorer}
    for name, r in restorers.items():
        print(f"{name}: ロス補修 net を使います（学習条件: {r.meta}）")
        # パケットへの詰め方が違うと、学習時と欠け方（まとまって欠ける / 散らばって欠ける）が変わる。
        # shuffle を入れる前に学習した net は meta に shuffle が無いので、false（並べ替えなし）とみなす
        trained = {"mtu": r.meta.get("mtu"), "interleave": r.meta.get("interleave"), "shuffle": r.meta.get("shuffle", False)}
        diff = {k: (v, getattr(cfg, k)) for k, v in trained.items() if v is not None and v != getattr(cfg, k)}
        if diff:
            print(f"警告: {name} の補修 net は評価と違う条件で学習されています（項目: (学習, 評価)）: {diff}")

    # 複数の方式で同じになる符号化（方式, P の量子化, 系列数, ビット数）。1 プロセスで動かすときは、クリップごとに 1 回だけ符号化して
    # 使い回す（D+DZ+RPS も、NACK を受けるまではフィードバックなしと同じ符号化なので、その分を使い回す）
    enc_count = Counter(encoding_key(s, b) for s in cfg.schemes for b in scheme_rates(cfg, s))
    reused_encodings = frozenset(key for key, n in enc_count.items() if n > 1)

    dataset = build_dataset(cfg.data)
    print(f"クリップ {len(dataset)} 本を評価します（GoP={cfg.gop}, MTU={cfg.mtu}, shuffle={cfg.shuffle}, concealment={cfg.concealment}）")

    # 損失率 0 の条件はシードによらないので 1 回だけ実行する
    conditions = []
    for loss_cfg in cfg.losses:
        for seed in cfg.seeds if loss_cfg.p > 0 else cfg.seeds[:1]:
            conditions.append((loss_cfg, seed))

    # 1 クリップのタスク = (方式の番号, ビット数)。結果はこの順（以前の版のループの順）に足し込む
    # codec（H.264）の方式は、ビット数の代わりに方式の QP の一覧でループする
    tasks = [(si, bits) for si in range(len(cfg.schemes)) for bits in scheme_rates(cfg, cfg.schemes[si])]
    # 投入は重い D+DZ+RPS・SDC（損失条件ごとに符号化し直す）から先にする（待ち時間を減らすため。結果の順には影響しない）
    submit_order = sorted(range(len(tasks)), key=lambda i: not (cfg.schemes[tasks[i][0]].rdc or cfg.schemes[tasks[i][0]].sync))

    with ResultWriter(run_dir) as writer, ResultWriter(run_dir, "gop_curve") as curve_writer:
        for target in cfg.targets:
            if target_name(target) in done:
                print(f"\n=== {target.model.name} / {target.split_point}: 前回の実行で終わっているのでスキップ")
                continue
            # pretrained: false のときの初期重みが、前の target を飛ばして再開しても変わらないように target ごとに乱数を戻す
            set_seed(cfg.seed)
            bundle = build_split(target.model, target.split_point)
            if not bundle.point.is_clean:
                raise ValueError(f"{target.model.name} の分割点 {target.split_point!r} は送信テンソルが複数あります（clean な点を指定してください）")
            head = bundle.head.to(head_dev).eval()
            tail = bundle.tail.to(tail_dev).eval()
            model = bundle.model.to(tail_dev).eval()
            print(f"\n=== {target.model.name} / {target.split_point}")

            # acc[(方式名, ビット数, 損失名, シード)]
            accs: dict[tuple, _Accumulator] = defaultdict(lambda: _Accumulator(cfg.gop))
            start_clip, shape = 0, None
            ckpt = load_checkpoint(run_dir, target, len(dataset), cfg.gop)
            if ckpt is not None:
                start_clip, shape, saved = ckpt
                accs.update(saved)
                print(f"  チェックポイントから再開: クリップ {start_clip + 1}/{len(dataset)} から")

            pool = None
            if workers > 1:
                # fork は torch / OpenMP のスレッドを持った状態で固まることがあるので spawn にする。
                # tail・restorer の重みは torch の仕組みで共有メモリに置かれ、ワーカーごとにはコピーされない
                pool = ProcessPoolExecutor(
                    workers,
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=_init_worker,
                    initargs=(cfg, tail, tail_dev, restorers, conditions, 1, frozenset(), calibrations[target_name(target)]),
                )
            else:
                _init_worker(cfg, tail, tail_dev, restorers, conditions, reused_encodings=reused_encodings,
                             nack_params=calibrations[target_name(target)])

            def submit(clip: int) -> tuple[list[int], dict]:
                """クリップ clip の head を計算してタスクを投入し、(特徴の形状, タスクの番号 → Future) を返す。

                ワーカーを使わないときは、Future の代わりに :func:`_run_task` の引数を返すだけ（足し込むときに実行する）。
                """
                x, _ = dataset[clip]
                with torch.no_grad():
                    ref_pred = model(x.to(tail_dev)).argmax(-1).cpu()
                    (feats,) = head(x.to(head_dev))
                feats = feats.float().cpu()
                if pool is None:
                    return list(feats.shape[1:]), {i: (clip, *tasks[i], feats, ref_pred) for i in range(len(tasks))}
                # タスクごとに特徴（resnet50/layer2 で 1 クリップ 48MB）を pickle しないよう、共有メモリに置いてから渡す
                feats.share_memory_()
                ref_pred.share_memory_()
                return list(feats.shape[1:]), {i: pool.submit(_run_task, clip, *tasks[i], feats, ref_pred) for i in submit_order}

            try:
                started = time.perf_counter()
                pending: deque[tuple[list[int], dict]] = deque()
                next_clip = start_clip
                for clip in range(start_clip, len(dataset)):
                    # ワーカーを使うときは、今のクリップを待つ間に先のクリップのタスクも投入しておく
                    while next_clip < len(dataset) and len(pending) <= (LOOKAHEAD if pool is not None else 0):
                        pending.append(submit(next_clip))
                        next_clip += 1
                    shape, jobs = pending.popleft()
                    for i, (si, bits) in enumerate(tasks):
                        results = jobs[i].result() if pool is not None else _run_task(*jobs[i])
                        for (loss_cfg, seed), res in zip(conditions, results):
                            _apply(accs[(cfg.schemes[si].name, bits, loss_cfg.display_name(), seed)], res, cfg)
                    save_checkpoint(run_dir, target, clip + 1, len(dataset), shape, accs)
                    print(f"  クリップ {clip + 1}/{len(dataset)} 完了（経過 {time.perf_counter() - started:.0f} 秒）", flush=True)
            finally:
                if pool is not None:
                    pool.shutdown(cancel_futures=True)

            rows, curve = _summarize(cfg, target, shape, accs)
            # gop_curve を先に書く（results の行がそろっていれば gop_curve もそろっている、という再開時の判定のため）
            for r in curve:
                curve_writer.write(r)
            for r in rows:
                writer.write(r)
            (run_dir / CHECKPOINT).unlink(missing_ok=True)
        summary = list(writer.rows)  # 再開した場合は前回分も含めて表示する

    cols = ["model", "split_point", "scheme", "bits", "qp", "loss", "agreement", "agreement_drop", "feature_mse", "loss_rate", "entropy_bpe"]
    print("\n" + format_table(summary, cols))
    print(f"\n全結果: {run_dir / 'results.csv'}\nGoP 位置ごと: {run_dir / 'gop_curve.csv'}")


def _summarize(cfg: PacketLossConfig, target, shape, accs) -> tuple[list[dict], list[dict]]:
    """シードごとの集計をまとめて、(results の行, gop_curve の行) を返す。"""
    by_cond: dict[tuple, list[_Accumulator]] = defaultdict(list)
    for (scheme, bits, loss, _seed), acc in accs.items():
        by_cond[(scheme, bits, loss)].append(acc)
    loss_cfgs = {l.display_name(): l for l in cfg.losses}
    schemes = {s.name: s for s in cfg.schemes}

    rows, curve = [], []
    for (scheme, bits, loss), group in by_cond.items():
        frames = sum(a.frames for a in group)
        agreement = sum(a.agree for a in group) / frames
        per_seed = [a.agree / a.frames for a in group]
        lc = loss_cfgs[loss]
        sc = schemes.get(scheme, TemporalSchemeConfig(name=scheme))
        rows.append(
            {
                "model": target.model.name,
                "split_point": target.split_point,
                "feature_shape": "x".join(map(str, shape)),
                "scheme": scheme,
                "bits": None if sc.codec else bits,
                "qp": bits if sc.codec else None,  # codec（H.264）の方式の QP（それ以外は空欄）
                "codec": sc.codec,  # 中間特徴を送るのに使った動画コーデック（空欄 = 本基盤の量子化と算術符号化）
                "streams": sc.streams if not sc.codec else None,  # 多系列 DPCM の系列数（1 = 通常）
                "rdc": sc.rdc,  # NACK による参照フレーム選択（D+DZ+RPS）
                "sync": sc.sync,  # ロス報告でクラウドの f̂ に合わせる差分符号化（SDC）
                "feedback_delay": sc.feedback_delay if sc.rdc or sc.sync else None,  # NACK・ロス報告が届くまでのフレーム数
                "nack": sc.nack if sc.rdc else None,  # D+DZ+RPS の NACK ポリシー（any = 1 パケットでも落ちたら NACK）
                # NACK ポリシーのしきい値（設定で省いたときはポリシーの既定値。しきい値を使わないポリシーは空欄）
                "nack_threshold": (sc.nack_threshold if sc.nack_threshold is not None else DEFAULT_THRESHOLDS.get(sc.nack)) if sc.rdc else None,
                # 損失率を推定するフレーム数（空欄は推定しないポリシーか、全フレームで推定し続ける）
                "nack_window": ((DEFAULT_WINDOWS[sc.nack] if sc.nack_window == "default" else sc.nack_window)
                                if sc.rdc and sc.nack in ESTIMATING else None),
                "rdc_fallback": sc.rdc_fallback if sc.rdc else None,  # 参照先が無いとき: intra（I にする）/ ref（壊れた参照のまま P）
                "fec_rate": sc.fec,  # FEC のパリティの比率 r（0 = FEC なし）
                "arq": sc.arq,  # ARQ の再送の最大回数（0 = なし、-1 = 無制限）
                "clip": sc.clip if not sc.codec else None,  # 量子化の範囲 R の決め方（p99 / max）。codec の方式は空欄
                # P フレームの q の決め方（adaptive / intra）。fd と codec の方式は空欄
                "p_step": sc.p_step if sc.scheme != "fd" and not sc.codec else None,
                "p_step_scale": sc.p_step_scale if sc.p_step == "intra" and sc.scheme != "fd" and not sc.codec else None,  # intra の倍率
                "coding": "adaptive_ac",  # パケットの符号化（packet_loss_plot.py が古い固定長の結果と見分ける用）
                # 要素を並べ替えてからパケットに詰めたか（Itahara et al. 2021）。codec の方式は空欄
                "shuffle": cfg.shuffle if not sc.codec else None,
                "gop": scheme_gop(cfg, sc),
                "loss": loss,
                "loss_model": lc.name,
                "loss_p": lc.p,
                "burst_len": lc.burst_len if lc.name in GILBERT_NAMES else None,
                "num_seeds": len(group),
                "num_frames": frames,
                "agreement": agreement,
                # 95% 信頼区間の半幅（フレームを独立とみなした正規近似。論文と同じ扱い）
                "agreement_ci95": 1.96 * math.sqrt(agreement * (1 - agreement) / frames),
                "agreement_seed_std": statistics.stdev(per_seed) if len(per_seed) > 1 else 0.0,
                "feature_mse": sum(a.mse for a in group) / frames,
                "loss_rate": sum(a.lost_packets for a in group) / sum(a.packets for a in group),
                "packets_per_frame": sum(a.packets for a in group) / frames,
                "bytes_per_frame": sum(a.bytes for a in group) / frames,
                "entropy_bpe": sum(a.entropy for a in group) / frames,
                # D+DZ+RPS のフィードバック: 1 フレームあたりの NACK 数（NACK 1 つ = 壊れたフレームの番号 u32）と強制 I フレーム数
                "nacks_per_frame": sum(a.nacks for a in group) / frames,
                "forced_intra_per_frame": sum(a.forced_intra for a in group) / frames,
                # フィードバックの 1 フレームあたりのバイト数（D+DZ+RPS の NACK は 4 バイト、SDC のロス報告はヘッダ + パケット数ビット。
                # ARQ の再送要求は数えない）
                "feedback_bytes_per_frame": sum(a.feedback_bytes for a in group) / frames,
                # FEC: 1 フレームあたりのパリティのパケット数と、FEC で復元した後のデータパケットの損失率
                # （loss_rate はパリティを含む通信路での損失率。FEC なしでは両者は一致する）
                "parity_packets_per_frame": sum(a.parity_packets for a in group) / frames,
                "residual_loss_rate": sum(a.residual_lost for a in group) / max(1, sum(a.data_packets for a in group)),
                # ARQ: 1 フレームあたりの再送したパケット数（再送の要求は nacks_per_frame に数える）
                "retx_per_frame": sum(a.retx_packets for a in group) / frames,
                # P フレームの量子化インデックスのうち、範囲の端 ±2^(b−1) に張り付いた（飽和した）要素の割合
                # （codec の方式では数えないので空欄）
                "clamp_rate": sum(a.p_clamped for a in group) / max(1, sum(a.p_elements for a in group)) if not sc.codec else None,
                # P フレーム 1 枚あたりの送信量と、1 フレームの送信量の最大値（I フレームとの差・ピークの大きさを見る用）
                "p_bytes_per_frame": sum(a.p_bytes for a in group) / max(1, sum(a.p_frames for a in group)) if not sc.codec else None,
                "max_frame_bytes": max(a.max_frame_bytes for a in group),
            }
        )
        pos_count = sum(a.pos_count for a in group)
        pos_agree = sum(a.pos_agree for a in group)
        pos_mse = sum(a.pos_mse for a in group)
        for t in range(cfg.gop):
            if pos_count[t] == 0:
                continue
            curve.append(
                {
                    "model": target.model.name,
                    "split_point": target.split_point,
                    "scheme": scheme,
                    "bits": None if sc.codec else bits,
                    "qp": bits if sc.codec else None,
                    "loss": loss,
                    "gop_position": t,
                    "num_frames": int(pos_count[t]),
                    "agreement": pos_agree[t] / pos_count[t],
                    "feature_mse": pos_mse[t] / pos_count[t],
                }
            )

    # 同じ方式・ビット数でロスがない場合（損失率 0 の条件があれば）との差
    no_loss = {(r["scheme"], r["bits"], r["qp"]): r["agreement"] for r in rows if r["loss_p"] == 0}
    for r in rows:
        base = no_loss.get((r["scheme"], r["bits"], r["qp"]))
        r["agreement_drop"] = base - r["agreement"] if base is not None else None
    return rows, curve


if __name__ == "__main__":
    main()
