"""D+DZ+RPS の NACK ポリシー rdo（splitcomp.temporal.nack.Rdo）の校正値を、モデル（分割点）× ビット数ごとに測る。

rdo は「NACK したときの精度の得」と「送信量の損」を BD-rate の交換レートで比べて NACK するかを決める。そのために要る、
ロス率によらない（モデルと符号化だけで決まる）値をオフラインで 1 回だけ測る:

    a_b(ℓ) と δ(e) : 1 フレームの要素を割合 ℓ だけ落として hold で補ったときの、そのフレーム以降（GoP の終わりまで）の
                     一致率の低下。hold では欠けたずれが参照の連鎖に沿ってそのまま残るので、「ずれ e を持つフレームの一致率の低下」
                     δ(e) として測る（e = ||f̂ᶜ − f̂ᴱ||² / ||f̂ᴱ||²。I フレームと P フレームで欠けたときの e が違うので、
                     共通の物差しにする）。ℓ から e への係数 c（e ≈ c·ℓ）も、P フレーム・クリップ先頭の I フレーム（欠けは 0 で
                     埋まる）・強制 I フレーム（欠けは直前の f̂ で埋まる）ごとに測る。
                     a_b(ℓ) = ロスなしの一致率 − δ(c·ℓ) が「1 フレームで欠けた割合 → 一致率」の関数
    ρ(g)           : 参照の距離 g の P フレームの送信量 / I フレームの送信量（NACK で参照し直したときの送信量の増え方。
                     標本のばらつきで逆転しないよう、g について単調非減少にする）
    μ              : ロスなしの R–A 曲線の、そのビット数での傾き d ln R / dA（ビット数の隣の点との差分。BD-rate の交換レート）

評価に使う 30 本（selection: paper）とは重ならないクリップ（selection: random。PAPER_CLIPS の動画は選ばれない）で測る。
方式は、設定の nack: rdo の方式（無ければ D+DZ+RPS という名前の方式）の符号化（dpcm・P の量子化・ステップ幅）を使う。
targets・bits・gop・mtu・shuffle・concealment は設定のものを使う。校正したビット数の一覧と GoP 長も JSON に書き、
packet_loss_sweep.py は評価の bits・GoP と一致するかを確かめる（μ はビット数の隣の点との差分なので、bits が違うと値が変わる）。

出力: --out のフォルダに target ごとの JSON（<モデル名>_<分割点>.json）。packet_loss_sweep.py の方式の
nack_calibration にこのフォルダを指定する（フォルダ内の JSON を全て読む）。

例:
    python scripts/nack_calibrate.py --config configs/packet_loss_ucf101_nack_rdo.yaml
    python scripts/nack_calibrate.py --config configs/packet_loss_ucf101_nack_rdo.yaml --target resnet50/layer1 --clips 4   # 動作確認
    Slurm（target ごとに配列ジョブ）: CONFIG=configs/packet_loss_ucf101_nack_rdo.yaml sbatch --array=0-3 scripts/slurm/nack_calibrate.sbatch
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from splitcomp.builder import build_split
from splitcomp.cli import parse_cli
from splitcomp.config import PacketLossConfig, to_dict
from splitcomp.data import build_dataset
from splitcomp.temporal import TemporalDecoder, entropy_layout
from splitcomp.temporal.quantize import dequantize, quantize
from splitcomp.utils import resolve_device, set_seed

from packet_loss_sweep import encode_clip, make_encoder, packing_perm, select_targets, target_name

#: 1 フレームで落とす要素の割合 ℓ
LOSS_GRID = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4)
#: 参照の距離 g（GoP 長以上のものは使わない）
GAPS = (1, 2, 3, 5, 8, 13, 21, 29)
#: 1 つの距離あたり送信量を測る P フレームの数（パケット分割が重いので、全フレームではなく等間隔に選ぶ）
FRAMES_PER_GAP = 6
#: 欠けを入れる P フレームの数（GoP 内に等間隔。I フレームは GoP 先頭の 1 枚）
P_POSITIONS = 5
#: μ の計算で、一致率の差がこれより小さいときはこの値とみなす（一致率が頭打ちの点で μ が発散しないように）
MIN_AGREEMENT_DIFF = 1e-3
#: δ(e) の折れ線の点の数（e を対数で等間隔に区切った区間ごとに平均する）
DAMAGE_BINS = 12


def rdo_scheme(cfg: PacketLossConfig):
    """校正に使う方式（nack: rdo の方式。無ければ D+DZ+RPS という名前の方式）。"""
    for s in cfg.schemes:
        if s.rdc and s.nack == "rdo":
            return s
    for s in cfg.schemes:
        if s.name == "D+DZ+RPS":
            return s
    raise SystemExit("設定に nack: rdo の方式も D+DZ+RPS という名前の方式もありません（どの符号化で測るか決められません）")


@torch.no_grad()
def gap_rates(feats: torch.Tensor, cfg, scheme, bits: int, frames, recon: torch.Tensor) -> dict[int, list[float]]:
    """参照の距離 g ごとに、P フレーム t が t − g（ロスなしの復元値）を参照したときの送信バイト数を返す（g → 値のリスト）。

    D+DZ+RPS で参照し直したフレームと同じく、ステップ幅は直近の I フレームの q から決める（p_step: intra。adaptive なら差分から）。
    g = 1 はロスなしの符号化そのものなので、呼び出し側で測る。
    """
    enc = make_encoder(cfg, scheme, bits)
    q_intra = frames[0].q
    gop = min(feats.shape[0], cfg.gop)  # 最初の GoP の中だけで測る（GoP をまたぐ参照や、別の GoP の q を使わない）
    out: dict[int, list[float]] = {}
    for g in GAPS:
        if g == 1 or g >= gop:
            continue
        ts = np.unique(np.linspace(g, gop - 1, FRAMES_PER_GAP).round().astype(int))
        out[g] = []
        for t in ts:
            step = q_intra * enc.p_step_scale if enc.p_step == "intra" else None
            idx, _ = quantize(feats[t] - recon[t - g], bits, enc.p_quant, enc.clip, enc.theta, enc.full_range, step)
            out[g].append(entropy_layout(idx, bits, cfg.mtu, cfg.interleave, perm=packing_perm(cfg, idx.numel())).bytes)
    return out


@torch.no_grad()
def intra_hold_error(feats: torch.Tensor, cfg, scheme, bits: int, clean: torch.Tensor, u: int, received: torch.Tensor) -> float:
    """フレーム u を I フレームで送り直し（強制 I フレーム）、received の要素だけ届いたときの相対誤差 e を返す。

    クラウドは直前のフレームの f̂（clean[u − 1]）を持っているので、hold では欠けた要素がそれで補われる。
    クリップ先頭の I フレーム（直前が無く 0 で埋まる）とは e の大きさが桁で違うので、係数 c_intra_hold として別に測る。
    """
    enc = make_encoder(cfg, scheme, bits)
    idx, q = quantize(feats[u], bits, "sym", enc.clip, enc.theta, enc.full_range)
    value = dequantize(idx, q).reshape(-1)
    prev = clean[u - 1].reshape(-1)
    err = (value - prev)[~received].pow(2).sum()
    return float(err / value.pow(2).sum().clamp_min(1e-12))


def pava(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """x の昇順に並んだ y を、重み w で単調非減少に当てはめる（pool adjacent violators）。"""
    blocks = [[float(y[i]), float(w[i]), 1] for i in range(len(y))]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            a, b = blocks[i], blocks[i + 1]
            wt = a[1] + b[1]
            blocks[i] = [(a[0] * a[1] + b[0] * b[1]) / wt, wt, a[2] + b[2]]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    return np.concatenate([[v] * n for v, _, n in blocks])


def damage_curve(es: np.ndarray, drops: np.ndarray) -> tuple[list[float], list[float]]:
    """(e, 一致率の低下) の組から δ(e) の折れ線を作る（対数で等間隔の区間ごとに平均し、単調非減少にする。(0, 0) から始める）。"""
    keep = es > 0
    es, drops = es[keep], drops[keep]
    edges = np.geomspace(es.min(), es.max() * (1 + 1e-9), DAMAGE_BINS + 1)
    which = np.clip(np.searchsorted(edges, es, side="right") - 1, 0, DAMAGE_BINS - 1)
    xs, ys, ws = [], [], []
    for k in range(DAMAGE_BINS):
        sel = which == k
        if sel.any():
            xs.append(float(es[sel].mean()))
            ys.append(float(drops[sel].mean()))
            ws.append(float(sel.sum()))
    ys = np.maximum(pava(np.array(xs), np.array(ys), np.array(ws)), 0.0)
    return [0.0] + xs, [0.0] + [float(v) for v in ys]


def exchange_rates(bits: list[int], rate: dict[int, float], agree: dict[int, float]) -> dict[int, float]:
    """ロスなしの R–A 曲線の、各ビット数での傾き μ = d ln R / dA（隣のビット数との差分。両側にあれば両側の点の差）。"""
    order = sorted(bits)
    if len(order) < 2:
        raise SystemExit("μ（R–A 曲線の傾き）を求めるにはビット数が 2 つ以上要ります")
    out = {}
    for i, b in enumerate(order):
        lo, hi = order[max(i - 1, 0)], order[min(i + 1, len(order) - 1)]
        da = max(agree[hi] - agree[lo], MIN_AGREEMENT_DIFF)
        out[b] = (math.log(rate[hi]) - math.log(rate[lo])) / da
    return out


@torch.no_grad()
def calibrate_target(cfg, target, scheme, dataset, head_dev, tail_dev) -> dict:
    """1 つの target（モデルと分割点）の校正値を {ビット数: dict} で返す。"""
    set_seed(cfg.seed)
    bundle = build_split(target.model, target.split_point)
    head = bundle.head.to(head_dev).eval()
    tail = bundle.tail.to(tail_dev).eval()
    model = bundle.model.to(tail_dev).eval()

    # ビット数ごとの集計
    stats = {
        b: {
            "rate": 0.0,  # ロスなしの送信バイト数の合計
            "agree": 0.0,  # ロスなしの一致の数
            "frames": 0,
            "intra": [],  # I フレームの送信バイト数
            "gap": {1: []},  # 参照の距離 → P フレームの送信バイト数
            "samples": [],  # (種類, ℓ の格子の番号, 実際の ℓ, e, 一致率の低下)
            "intra_hold": [0.0, 0.0],  # 強制 I フレームの (e の和, ℓ の和)
        }
        for b in cfg.bits
    }
    started = time.perf_counter()
    for clip in range(len(dataset)):
        x, _ = dataset[clip]
        ref_pred = model(x.to(tail_dev)).argmax(-1).cpu()
        (feats,) = head(x.to(head_dev))
        feats = feats.float().cpu()
        T = feats.shape[0]
        gop = min(T, cfg.gop)
        for b in cfg.bits:
            st = stats[b]
            encoded = encode_clip(feats, cfg, scheme, b)
            dec = TemporalDecoder(cfg.concealment)
            clean = torch.stack([dec.decode(f) for f in encoded.frames])
            clean_agree = (tail(clean.to(tail_dev)).argmax(-1).cpu() == ref_pred).double()
            st["rate"] += sum(l.bytes for l in encoded.layouts)
            st["agree"] += float(clean_agree.sum())
            st["frames"] += T
            for t, (f, l) in enumerate(zip(encoded.frames, encoded.layouts)):
                if t >= gop:
                    break
                (st["intra"] if f.kind == "I" else st["gap"][1]).append(l.bytes)
            for g, v in gap_rates(feats, cfg, scheme, b, encoded.frames, clean).items():
                st["gap"].setdefault(g, []).extend(v)

            # 欠けを入れる位置: GoP 先頭の I フレームと、等間隔の P フレーム
            positions = [0] + sorted(set(np.linspace(1, gop - 1, P_POSITIONS + 2)[1:-1].round().astype(int).tolist()))
            for u in positions:
                for li, loss in enumerate(LOSS_GRID):
                    gen = torch.Generator().manual_seed(((cfg.seed * 1009 + clip) * 31 + b) * 1013 + u * 17 + li)
                    numel = encoded.frames[u].idx.numel()
                    received = torch.rand(numel, generator=gen) >= loss
                    dec = TemporalDecoder(cfg.concealment)
                    recon = torch.stack([dec.decode(f, received if t == u else None) for t, f in enumerate(encoded.frames)])
                    end = (u // gop + 1) * gop  # 欠けが残るのは GoP の終わりまで
                    agree = (tail(recon[u:end].to(tail_dev)).argmax(-1).cpu() == ref_pred[u:end]).double()
                    drop = float((clean_agree[u:end] - agree).mean())
                    e = float((recon[u] - clean[u]).pow(2).sum() / clean[u].pow(2).sum().clamp_min(1e-12))
                    real_loss = 1.0 - float(received.float().mean())
                    st["samples"].append((encoded.frames[u].kind, li, real_loss, e, drop))
                    if u > 0:  # 同じ位置を I フレームで送り直したとき（直前の f̂ で補える）の e
                        st["intra_hold"][0] += intra_hold_error(feats, cfg, scheme, b, clean, u, received)
                        st["intra_hold"][1] += real_loss
        print(f"  クリップ {clip + 1}/{len(dataset)} 完了（経過 {time.perf_counter() - started:.0f} 秒）", flush=True)

    rate = {b: stats[b]["rate"] / len(dataset) for b in cfg.bits}
    agree = {b: stats[b]["agree"] / stats[b]["frames"] for b in cfg.bits}
    mu = exchange_rates(list(cfg.bits), rate, agree)
    out = {}
    for b in cfg.bits:
        st = stats[b]
        intra = float(np.mean(st["intra"]))
        gaps = sorted(st["gap"])
        # ρ(g) は参照が遠いほど大きいはず。g ごとに標本数が違い（g = 1 は全 P フレーム、ほかは数フレーム）ばらつくので、
        # 標本数の重みで単調非減少にする（ρ(g) < ρ(1) だと参照し直す損が負になり、得が 0 でも NACK してしまうため）
        rho = pava(np.array(gaps), np.array([np.mean(st["gap"][g]) / intra for g in gaps]),
                   np.array([len(st["gap"][g]) for g in gaps], dtype=float))
        kinds = np.array([s[0] for s in st["samples"]])
        grid = np.array([s[1] for s in st["samples"]])
        ls, es, drops = (np.array([s[i] for s in st["samples"]], dtype=float) for i in (2, 3, 4))
        c = {k: float(es[kinds == k].sum() / max(ls[kinds == k].sum(), 1e-12)) for k in ("I", "P")}
        damage_e, damage_drop = damage_curve(es, drops)
        # a_b(ℓ) の表（ℓ の格子ごとの平均。ℓ は実際に落ちた割合の平均）
        loss_curve = {}
        for k in ("I", "P"):
            rows = {"loss": [], "e": [], "drop": [], "agreement": []}
            for li in range(len(LOSS_GRID)):
                idx = (kinds == k) & (grid == li)
                rows["loss"].append(float(ls[idx].mean()))
                rows["e"].append(float(es[idx].mean()))
                rows["drop"].append(float(drops[idx].mean()))
                rows["agreement"].append(agree[b] - float(drops[idx].mean()))
            loss_curve[k] = rows
        out[str(b)] = {
            "damage_e": damage_e,
            "damage_drop": damage_drop,
            "c_intra": c["I"],
            "c_inter": c["P"],
            "c_intra_hold": st["intra_hold"][0] / max(st["intra_hold"][1], 1e-12),
            "rho_gap": gaps,
            "rho": [float(v) for v in rho],
            "mu": mu[b],
            "bits": sorted(cfg.bits),
            "gop": cfg.gop,
            # 以下は確認用（rdo は使わない）
            "agreement": agree[b],
            "rate_bytes_per_clip": rate[b],
            "loss_curve": loss_curve,
        }
    return out


def print_summary(name: str, calib: dict) -> None:
    print(f"\n=== {name}")
    print(f"{'bits':>4} {'μ':>8} {'A(ロスなし)':>11} {'c_I':>7} {'c_I(hold)':>9} {'c_P':>8} {'ρ(1)':>6} {'ρ(5)':>6}   a_b(ℓ)（P フレーム: ℓ → 一致率の低下）")
    for b, p in calib.items():
        rho5 = float(np.interp(5, p["rho_gap"], p["rho"]))
        curve = "  ".join(f"{l:.3f}→{d:+.4f}" for l, d in zip(p["loss_curve"]["P"]["loss"], p["loss_curve"]["P"]["drop"]))
        print(f"{b:>4} {p['mu']:8.2f} {p['agreement']:11.4f} {p['c_intra']:7.3f} {p['c_intra_hold']:9.5f} {p['c_inter']:8.5f} {p['rho'][0]:6.3f} {rho5:6.3f}   {curve}")


def main() -> None:
    def extra(p):
        p.add_argument("--target", action="append", metavar="NAME", help="測る target（モデル名・モデル名/分割点・番号）。複数回指定可。省略時は全て")
        p.add_argument("--clips", type=int, default=30, help="校正に使うクリップ数（既定 30。評価用の 30 本とは重ならない）")
        p.add_argument("--data-seed", type=int, default=1, help="校正に使うクリップを選ぶ乱数シード（既定 1）")
        p.add_argument("--out", type=Path, default=Path("runs/nack_calibration"), help="出力フォルダ（既定 runs/nack_calibration）")

    cfg, args = parse_cli(PacketLossConfig, __doc__, extra_args=extra)
    cfg.targets = select_targets(cfg.targets, args.target)
    scheme = rdo_scheme(cfg)
    print(f"校正に使う符号化: 方式 {scheme.name}（{scheme.scheme} / P の量子化 {scheme.p_quant} / ステップ幅 {scheme.p_step}）")
    if cfg.concealment != "hold":
        raise SystemExit("rdo は concealment: hold の前提なので、校正も hold で測ります（設定の concealment を hold にしてください）")
    if not cfg.shuffle:
        raise SystemExit("校正は要素をランダムに落として測るので、パケットのロスがそれに近くなる shuffle: true の設定でだけ使えます")
    if scheme.gop is not None:
        raise SystemExit(f"方式 {scheme.name} に gop があります。rdo は全体の gop（{cfg.gop}）で校正・評価する前提です")

    # 評価用（selection: paper）とは重ならないクリップで測る
    data = copy.deepcopy(cfg.data)
    data.kwargs = dict(data.kwargs or {}, selection="random", seed=args.data_seed, num_clips=args.clips)
    dataset = build_dataset(data)
    print(f"クリップ {len(dataset)} 本で測ります（selection: random, seed={args.data_seed}。評価用の 30 本とは重ならない）")

    head_dev, tail_dev = resolve_device(cfg.devices.head), resolve_device(cfg.devices.tail)
    print(f"デバイス: head={head_dev}, tail={tail_dev}")
    args.out.mkdir(parents=True, exist_ok=True)
    for target in cfg.targets:
        name = target_name(target)
        print(f"\n=== {name}")
        calib = calibrate_target(cfg, target, scheme, dataset, head_dev, tail_dev)
        meta = {
            "created": dt.datetime.now().isoformat(timespec="seconds"),
            "config": args.config,
            "scheme": to_dict(scheme),
            "gop": cfg.gop,
            "mtu": cfg.mtu,
            "shuffle": cfg.shuffle,
            "concealment": cfg.concealment,
            "clips": len(dataset),
            "data_seed": args.data_seed,
            "loss_grid": list(LOSS_GRID),
        }
        path = args.out / f"{name.replace('/', '_')}.json"
        path.write_text(json.dumps({"meta": meta, "targets": {name: calib}}, ensure_ascii=False, indent=1), encoding="utf-8")
        print_summary(name, calib)
        print(f"保存しました: {path}")


if __name__ == "__main__":
    main()
