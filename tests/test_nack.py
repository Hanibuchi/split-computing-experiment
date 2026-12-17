"""RDC の NACK ポリシー（splitcomp.temporal.nack）と、参照先が無いときの端末の振る舞い（rdc_fallback）のテスト。"""

import importlib.util
import math
from pathlib import Path

import pytest
import torch

from splitcomp.config import LossConfig, PacketLossConfig, TemporalSchemeConfig
from splitcomp.temporal import EncodedFrame, FrameReport, TemporalDecoder, TemporalEncoder, build_nack_policy, estimate_damage


def _report(t, kind="P", ref=None, k=10, lost=0, frac=None, damage=0.0):
    ref = t - 1 if kind == "P" and ref is None else ref
    return FrameReport(t, kind, ref, k, lost, lost / k if frac is None else frac, damage)


def _load_sweep():
    path = Path(__file__).resolve().parents[1] / "scripts" / "packet_loss_sweep.py"
    spec = importlib.util.spec_from_file_location("packet_loss_sweep", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- ポリシーごとの判定 -------------------------------------------------------------


def test_any_nacks_every_lossy_frame():
    """any（元の RDC）は落ちたフレームすべてに NACK を返す。参照先が NACK 済みでも省かない。"""
    p = build_nack_policy("any")
    assert p.should_nack(_report(0, "I", lost=1))
    assert p.should_nack(_report(1, lost=1))  # 参照先 0 は NACK 済みだが、元の RDC と同じく返す
    assert not p.should_nack(_report(2))


def test_keep_i():
    p = build_nack_policy("keep_i")
    assert not p.should_nack(_report(0, "I", lost=5))  # I は許容
    assert p.should_nack(_report(1, lost=1))
    assert not p.should_nack(_report(2, lost=1))  # 参照先 1 が NACK 済み → 端末が推論できるので省く
    assert not p.should_nack(_report(3, ref=0))


def test_count_and_frame_thresholds():
    p = build_nack_policy("count", 1)
    assert not p.should_nack(_report(0, "I", lost=1))
    assert p.should_nack(_report(1, ref=0, lost=2))
    f = build_nack_policy("frame", 0.05)
    assert not f.should_nack(_report(0, "I", k=100, lost=5))  # 5% ちょうどは許容
    assert f.should_nack(_report(1, k=100, lost=6))


def test_chain_accumulates_along_references_and_resets_at_i():
    p = build_nack_policy("chain", 0.05)
    assert not p.should_nack(_report(0, "I", k=100, lost=2))  # D = 0.02
    assert not p.should_nack(_report(1, k=100, lost=2))  # D = 0.04
    assert p.should_nack(_report(2, k=100, lost=2))  # D = 0.06 > 0.05
    assert not p.should_nack(_report(3, ref=1, k=100, lost=1))  # 参照し直すと D = 0.04 + 0.01
    assert not p.should_nack(_report(30, "I", k=100, lost=4))  # I で D が 0 からやり直し（D = 0.04）


def test_estimate_gates_on_intact_probability():
    """最初の window フレームで p̂ を推定し、(1 − p̂)^k が threshold 未満なら許容する。"""
    p = build_nack_policy("estimate", 0.5, window=2)
    assert not p.should_nack(_report(0, "I", k=100, lost=10))  # 推定中: I は許容
    assert p.should_nack(_report(1, k=100, lost=10))  # 推定中: P は keep_i と同じ
    assert p.p_hat == pytest.approx(0.1)
    # p̂ = 0.1 → 60 パケットのフレームが無傷で届く確率 0.9^60 ≈ 0.002 < 0.5 → 許容
    assert not p.should_nack(_report(2, ref=0, k=60, lost=3))
    # 3 パケットなら 0.9^3 ≈ 0.73 ≥ 0.5 → 1 パケットでも落ちたら NACK
    assert p.should_nack(_report(3, ref=0, k=3, lost=1))
    assert p.p_hat == pytest.approx(0.1)  # 窓の後は推定を更新しない


def test_estimate_running_window():
    p = build_nack_policy("estimate", 0.5, window=None)
    p.should_nack(_report(0, "I", k=10, lost=1))
    p.should_nack(_report(1, k=10, lost=3))
    assert p.p_hat == pytest.approx(0.2)  # 全フレームで推定し続ける


def test_excess_nacks_only_unexpected_losses():
    p = build_nack_policy("excess", 2.0, window=1)
    p.should_nack(_report(0, "I", k=100, lost=5))  # p̂ = 0.05
    limit = 100 * 0.05 + 2 * math.sqrt(100 * 0.05 * 0.95)  # ≈ 9.36
    assert not p.should_nack(_report(1, ref=0, k=100, lost=9))
    assert p.should_nack(_report(2, ref=0, k=100, lost=math.ceil(limit)))


def test_damage_accumulates_estimated_error():
    p = build_nack_policy("damage", 0.01)
    assert p.needs_damage
    assert not p.should_nack(_report(0, "I", lost=1, damage=0.006))
    assert p.should_nack(_report(1, lost=1, damage=0.006))  # 0.012 > 0.01


def test_build_nack_policy_errors_and_defaults():
    with pytest.raises(KeyError):
        build_nack_policy("unknown")
    with pytest.raises(ValueError):
        build_nack_policy("estimate", window=0)
    assert build_nack_policy("chain").threshold == 0.05
    assert build_nack_policy("excess").threshold == 2.0


# --- 誤差の推定 -----------------------------------------------------------------


def test_estimate_damage():
    """P フレームは 欠損率 × mean(届いた差分²) / mean(参照先²)。ロスなしは 0、何も届かなければ inf。"""
    idx = torch.tensor([1, -1, 1, -1], dtype=torch.int32)
    frame = EncodedFrame(1, "P", idx, 0.5, (4,), 0)
    ref = torch.ones(4)
    received = torch.tensor([True, True, True, False])
    assert estimate_damage(frame, received, ref) == pytest.approx(0.25 * 0.25 / 1.0)
    assert estimate_damage(frame, torch.ones(4, dtype=torch.bool), ref) == 0.0
    assert estimate_damage(frame, torch.zeros(4, dtype=torch.bool), ref) == math.inf


# --- 端末: 参照先が無いときの振る舞い ----------------------------------------------------


def test_rdc_fallback_ref_avoids_intra():
    """GoP 先頭の I フレームが NACK されると、intra（既定）は I フレームにし、ref は通常の参照先を参照する P フレームにする。"""
    torch.manual_seed(0)
    feats = torch.randn(6, 4, 8, 8)
    for fallback, kind in [("intra", "I"), ("ref", "P")]:
        enc = TemporalEncoder("dpcm", 8, 30, "dz", rdc=True, rdc_fallback=fallback)
        frames = []
        for t, f in enumerate(feats):
            if t == 1:
                enc.nack(0)
            frames.append(enc.encode(f))
        assert frames[1].kind == kind
        assert enc.forced_intra == (1 if fallback == "intra" else 0)
        if fallback == "ref":
            assert frames[1].ref == 0
    with pytest.raises(KeyError):
        TemporalEncoder("dpcm", 8, rdc=True, rdc_fallback="unknown")


# --- シミュレーション全体 ---------------------------------------------------------------


def _run(sweep, feats, p=0.05, **scheme):
    cfg = PacketLossConfig()
    sc = TemporalSchemeConfig(name="x", rdc=True, **scheme)
    acc = sweep._Accumulator(cfg.gop)
    sweep._rdc_recon(feats, cfg, sc, 4, LossConfig("bernoulli", p), 0, 0, acc)
    return acc


def test_rdc_recon_with_policies():
    """any は落ちたフレームの数だけ NACK する（元の RDC）。keep_i / rdc_fallback: ref は I フレームへの逃げが起きない。"""
    sweep = _load_sweep()
    torch.manual_seed(0)
    base = torch.randn(64, 28, 28)
    feats = torch.stack([base + 0.01 * t * torch.randn(64, 28, 28) for t in range(30)])
    plain = _run(sweep, feats, p=0.0)
    assert plain.nacks == 0 and plain.forced_intra == 0
    for nack in ("any", "keep_i", "count", "frame", "chain", "estimate", "excess", "damage"):
        assert _run(sweep, feats, p=0.0, nack=nack).bytes == plain.bytes  # ロスなしではどれも同じ
    lossy = _run(sweep, feats)
    assert lossy.nacks > 0 and lossy.forced_intra > 0
    assert _run(sweep, feats, nack="keep_i").forced_intra == 0
    assert _run(sweep, feats, rdc_fallback="ref").forced_intra == 0
    assert _run(sweep, feats, nack="count", nack_threshold=100).nacks == 0  # 全て許容 → NACK なし


def test_nack_config():
    """検証用の設定（configs/packet_loss_ucf101_nack.yaml）: D+DZ を基準に、RDC と RDC+… の全手法を比べる。"""
    from splitcomp.config import load_config
    from splitcomp.temporal import NACK_POLICIES

    cfg = load_config(PacketLossConfig, Path(__file__).resolve().parents[1] / "configs" / "packet_loss_ucf101_nack.yaml")
    names = [s.name for s in cfg.schemes]
    assert names[:2] == ["D+DZ", "RDC"] and all(n.startswith("RDC+") for n in names[2:])
    assert cfg.bits == [2, 4, 6, 8] and len(cfg.targets) == 4
    rdcs = [s for s in cfg.schemes if s.rdc]
    assert {s.nack for s in rdcs} == set(NACK_POLICIES)  # 全ポリシーを含む
    assert all(s.feedback_delay == 1 for s in rdcs)
    assert [s.name for s in rdcs if s.rdc_fallback == "ref"] == ["RDC+NI", "RDC+F5+NI", "RDC+F10+NI"]
    for s in rdcs:  # 設定の値で実際に作れる
        build_nack_policy(s.nack, s.nack_threshold, s.nack_window)


@pytest.mark.parametrize("name", ["estimate", "excess"])
def test_estimating_without_observed_loss_keeps_intra(name):
    """推定に使ったパケットが 1 つも落ちていない（p̂ = 0）間は keep_i と同じ（I フレームを NACK しない）。"""
    p = build_nack_policy(name, window=1)
    assert not p.should_nack(_report(0, "I", k=100))  # 窓: ロスなし → p̂ = 0
    assert not p.should_nack(_report(1, "I", ref=None, k=100, lost=1))  # I は許容
    assert p.should_nack(_report(2, ref=1, k=100, lost=1))  # P は 1 パケットでも落ちたら


def test_estimate_damage_intra():
    """I フレームは 欠損率 × mean(届いた (値 − 直前の f̂)²) / mean(届いた値²)。直前が無ければ 0 と比べる。"""
    idx = torch.tensor([2, 2, 2, 2], dtype=torch.int32)
    frame = EncodedFrame(0, "I", idx, 0.5, (4,), None)  # 値は 1
    received = torch.tensor([True, True, False, False])
    assert estimate_damage(frame, received, torch.full((4,), 0.5)) == pytest.approx(0.5 * 0.25 / 1.0)
    assert estimate_damage(frame, received, None) == pytest.approx(0.5 * 1.0 / 1.0)


def test_plot_rdc_policies(tmp_path):
    """packet_loss_plot の RDC 系の比較: 総合表に最良の太字・件数・「ロスあり全体」が出る。RDC 系が 1 つなら出さない。"""
    import pandas as pd

    path = Path(__file__).resolve().parents[1] / "scripts" / "packet_loss_plot.py"
    spec = importlib.util.spec_from_file_location("packet_loss_plot", path)
    plot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plot)
    rows = []
    for loss, model_name, p in [("no_loss", "bernoulli", 0.0), ("bernoulli(p=0.05)", "bernoulli", 0.05)]:
        for scheme, rdc, scale in [("D+DZ", False, 1.0), ("RDC", True, 2.0), ("RDC+KI", True, 1.2)]:
            for bits, r, a in [(2, 10.0, 0.5), (4, 20.0, 0.7), (8, 40.0, 0.8)]:
                s = scale if p > 0 else 1.0
                rows.append({"model": "resnet50", "split_point": "layer1", "scheme": scheme, "rdc": rdc, "bits": bits,
                             "loss": loss, "loss_model": model_name, "loss_p": p, "rate_kb_per_frame": r * s,
                             "agreement": a, "forced_intra_per_frame": 0.0, "nacks_per_frame": 0.0})
    df = plot.label_conditions(pd.DataFrame(rows))
    assert plot.rdc_schemes(df) == ["RDC", "RDC+KI"]
    assert plot.loss_order(df) == ["no_loss", "bernoulli(p=0.05)"]
    out = tmp_path / "rdc_policies.md"
    assert plot.write_rdc_policies(df, out, bits=4)
    text = out.read_text()
    assert "**+20.0** (1/1)" in text  # RDC+KI の BD-rate（1.2 倍）が最良
    assert "ロスあり全体" in text and "## 4 bit での詳細" in text
    assert not plot.write_rdc_policies(df[df.scheme != "RDC+KI"], tmp_path / "none.md", bits=4)


def test_nack_sub_configs_use_registered_schemes():
    """絞り込み用の設定（configs/packet_loss_ucf101_nack_*.yaml）は、nack に登録した方式だけを同じ設定で使う。

    方式の定義を nack に集めておき、名前が同じなら中身も同じになるようにする（結果を実行をまたいで比べられるように）。
    """
    import dataclasses

    from splitcomp.config import load_config

    configs = Path(__file__).resolve().parents[1] / "configs"
    registered = {s.name: s for s in load_config(PacketLossConfig, configs / "packet_loss_ucf101_nack.yaml").schemes}
    subs = sorted(configs.glob("packet_loss_ucf101_nack_*.yaml"))
    assert subs  # 少なくとも 1 つ（packet_loss_ucf101_nack_tune.yaml）
    for path in subs:
        cfg = load_config(PacketLossConfig, path)
        for s in cfg.schemes:
            assert s.name in registered, f"{path.name}: {s.name} が packet_loss_ucf101_nack.yaml に登録されていない"
            assert dataclasses.asdict(s) == dataclasses.asdict(registered[s.name]), f"{path.name}: {s.name} の設定が nack と違う"


def test_nack_tune_config():
    """packet_loss_ucf101_nack_tune.yaml: 実行時間を抑えた絞り込み（方式 7・ビット数 3・損失 5）。targets は nack と同じ。"""
    from splitcomp.config import load_config

    configs = Path(__file__).resolve().parents[1] / "configs"
    cfg = load_config(PacketLossConfig, configs / "packet_loss_ucf101_nack_tune.yaml")
    base = load_config(PacketLossConfig, configs / "packet_loss_ucf101_nack.yaml")
    assert [s.name for s in cfg.schemes] == ["D+DZ", "RDC", "RDC+F5", "RDC+F10", "RDC+F20", "RDC+F5+NI", "RDC+F10+NI"]
    assert cfg.bits == [2, 4, 8] and len(cfg.losses) == 5 and sum(l.p == 0 for l in cfg.losses) == 1
    assert cfg.targets == base.targets and cfg.seeds == base.seeds
