"""D+DZ+RPS の NACK ポリシー（splitcomp.temporal.nack）と、参照先が無いときの端末の振る舞い（rdc_fallback）のテスト。"""

import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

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
    """any（D+DZ+RPS+ANY）は落ちたフレームすべてに NACK を返す。参照先が NACK 済みでも省かない。"""
    p = build_nack_policy("any")
    assert p.should_nack(_report(0, "I", lost=1))
    assert p.should_nack(_report(1, lost=1))  # 参照先 0 は NACK 済みだが、D+DZ+RPS+ANY と同じく返す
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


def test_binomial_quantile():
    from splitcomp.temporal.nack import binomial_quantile

    assert binomial_quantile(60, 0.0, 0.5) == 0
    assert binomial_quantile(60, 1.0, 0.5) == 60
    assert binomial_quantile(10, 0.01, 0.5) == 0  # P(X = 0) = 0.904 ≥ 0.5
    assert binomial_quantile(100, 0.05, 0.5) == 5  # 中央値 ≈ 平均 5
    assert binomial_quantile(100, 0.05, 0.3) < binomial_quantile(100, 0.05, 0.5) < binomial_quantile(100, 0.05, 0.7)
    # k が大きく (1 − p)^k が 0 に潰れても、中央値 ≈ k·p を返す
    assert binomial_quantile(8000, 0.1, 0.5) == 800
    assert binomial_quantile(2000, 0.5, 0.5) == 1000
    # 定義どおり: P(X ≤ m) ≥ q となる最小の m
    k, p, q = 60, 0.1, 0.7
    cdf = lambda m: sum(math.comb(k, i) * p**i * (1 - p) ** (k - i) for i in range(m + 1))
    m = binomial_quantile(k, p, q)
    assert cdf(m) >= q > cdf(m - 1)


def test_quantile_follows_loss_rate():
    """ロス率が低いと 1 パケットでも NACK（D+DZ+RPS+ANY と同じ）、高いと普通の程度のロスは許容し、それより多いと NACK する。"""
    low = build_nack_policy("quantile", 0.5)
    assert low.window is None  # 既定は全フレームで推定し続ける
    assert not low.should_nack(_report(0, "I", k=100, lost=1))  # 最初のフレームは I を許容（keep_i と同じ）
    for t in range(1, 20):
        low.should_nack(_report(t, k=100, lost=0))
    assert low.p_hat < 0.001
    assert low.should_nack(_report(20, k=100, lost=1))  # 分位点 0 → 1 パケットでも NACK

    high = build_nack_policy("quantile", 0.5)
    high.should_nack(_report(0, "I", k=100, lost=10))  # p̂ = 0.1（I は許容）
    assert not high.should_nack(_report(1, ref=0, k=100, lost=10))  # 中央値（10）以下は許容
    assert high.should_nack(_report(2, ref=0, k=100, lost=20))  # 普通より多い → NACK


def test_quantile_nacks_while_no_loss_observed():
    """quantile は p̂ = 0 のとき keep_i に戻さず、1 パケットでも落ちたら NACK する（I フレームも）。"""
    p = build_nack_policy("quantile", 0.5)
    p.should_nack(_report(0, "I", k=10))
    assert p.should_nack(_report(1, "I", ref=None, k=10, lost=1))


def test_quantile_threshold_must_be_a_fraction():
    for q in (0.0, 1.0, 1.5):
        with pytest.raises(ValueError):
            build_nack_policy("quantile", q)
    assert build_nack_policy("quantile").threshold == 0.5
    assert build_nack_policy("quantile", window=3).window == 3
    assert build_nack_policy("estimate").window == 3  # estimate / excess の既定は 3 のまま


def test_validate_schemes():
    """方式の検証: quantile の q は (0, 1)、nack_window は推定するポリシーだけ。以前の既定値 3 は --resume のために許す。"""
    sweep = _load_sweep()

    def check(**kw):
        sweep.validate_schemes(PacketLossConfig(schemes=[TemporalSchemeConfig(name="X", **kw)]))

    check(rdc=True, nack="quantile", nack_threshold=0.3)
    check(rdc=True, nack="quantile", nack_window=None)
    check(nack_window=3)  # 以前の実行フォルダの config.yaml（全方式に nack_window: 3）
    check(rdc=True, nack="frame", nack_threshold=0.05, nack_window=3)
    for kw in [dict(rdc=True, nack="quantile", nack_threshold=1.0), dict(rdc=True, nack="frame", nack_window=None),
               dict(nack_window=None), dict(rdc=True, nack="estimate", nack_window=0)]:
        with pytest.raises(SystemExit):
            check(**kw)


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
    """any は落ちたフレームの数だけ NACK する（D+DZ+RPS+ANY）。keep_i / rdc_fallback: ref は I フレームへの逃げが起きない。"""
    sweep = _load_sweep()
    torch.manual_seed(0)
    base = torch.randn(64, 28, 28)
    feats = torch.stack([base + 0.01 * t * torch.randn(64, 28, 28) for t in range(30)])
    plain = _run(sweep, feats, p=0.0)
    assert plain.nacks == 0 and plain.forced_intra == 0
    for nack in ("any", "keep_i", "count", "frame", "chain", "estimate", "excess", "damage", "quantile"):  # rdo は校正値が要るので別に確かめる
        assert _run(sweep, feats, p=0.0, nack=nack).bytes == plain.bytes  # ロスなしではどれも同じ
    lossy = _run(sweep, feats, nack="any")
    assert lossy.nacks > 0 and lossy.forced_intra > 0
    assert _run(sweep, feats, nack="keep_i").forced_intra == 0
    assert _run(sweep, feats, nack="any", rdc_fallback="ref").forced_intra == 0
    assert _run(sweep, feats, nack="count", nack_threshold=100).nacks == 0  # 全て許容 → NACK なし


def test_nack_config():
    """検証用の設定（configs/packet_loss_ucf101_nack.yaml）: D+DZ を基準に、D+DZ+RPS と D+DZ+RPS+… の全手法を比べる。"""
    from splitcomp.config import load_config
    from splitcomp.temporal import NACK_POLICIES

    cfg = load_config(PacketLossConfig, Path(__file__).resolve().parents[1] / "configs" / "packet_loss_ucf101_nack.yaml")
    names = [s.name for s in cfg.schemes]
    assert names[:3] == ["D+DZ", "D+DZ+RPS", "D+DZ+RPS+ANY"] and all(n.startswith("D+DZ+RPS+") for n in names[2:])
    assert cfg.bits == [2, 4, 6, 8] and len(cfg.targets) == 4
    rdcs = [s for s in cfg.schemes if s.rdc]
    assert {s.nack for s in rdcs} == set(NACK_POLICIES)  # 全ポリシーを含む
    assert all(s.feedback_delay == 1 for s in rdcs)
    assert [s.name for s in rdcs if s.rdc_fallback == "ref"] == ["D+DZ+RPS+ANY+NI", "D+DZ+RPS+NI", "D+DZ+RPS+F10+NI"]
    # +ANY の付く方式は nack: any（既定は F5 なので、書かないと D+DZ+RPS / D+DZ+RPS+NI と同じになってしまう）
    assert {s.name: s.nack for s in rdcs if "ANY" in s.name} == {"D+DZ+RPS+ANY": "any", "D+DZ+RPS+ANY+NI": "any"}
    assert {s.name: (s.nack, s.nack_threshold) for s in rdcs if s.name in ("D+DZ+RPS", "D+DZ+RPS+NI")} == {
        "D+DZ+RPS": ("frame", None), "D+DZ+RPS+NI": ("frame", None)}  # 既定の F5
    for s in rdcs:  # 設定の値で実際に作れる（rdo は校正値の代わりに仮の値で）
        build_nack_policy(s.nack, s.nack_threshold, s.nack_window, params=_rdo_params() if s.nack == "rdo" else None)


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
    """packet_loss_plot の D+DZ+RPS 系の比較: 総合表に最良の太字・件数・「ロスあり全体」が出る。D+DZ+RPS 系が 1 つなら出さない。"""
    import pandas as pd

    path = Path(__file__).resolve().parents[1] / "scripts" / "packet_loss_plot.py"
    spec = importlib.util.spec_from_file_location("packet_loss_plot", path)
    plot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plot)
    rows = []
    for loss, model_name, p in [("no_loss", "bernoulli", 0.0), ("bernoulli(p=0.05)", "bernoulli", 0.05)]:
        for scheme, rdc, scale in [("D+DZ", False, 1.0), ("D+DZ+RPS", True, 2.0), ("D+DZ+RPS+KI", True, 1.2)]:
            for bits, r, a in [(2, 10.0, 0.5), (4, 20.0, 0.7), (8, 40.0, 0.8)]:
                s = scale if p > 0 else 1.0
                rows.append({"model": "resnet50", "split_point": "layer1", "scheme": scheme, "rdc": rdc, "bits": bits,
                             "loss": loss, "loss_model": model_name, "loss_p": p, "rate_kb_per_frame": r * s,
                             "agreement": a, "forced_intra_per_frame": 0.0, "nacks_per_frame": 0.0})
    df = plot.label_conditions(pd.DataFrame(rows))
    assert plot.rdc_schemes(df) == ["D+DZ+RPS", "D+DZ+RPS+KI"]
    assert plot.loss_order(df) == ["no_loss", "bernoulli(p=0.05)"]
    out = tmp_path / "rdc_policies.md"
    assert plot.write_rdc_policies(df, out, bits=4)
    text = out.read_text()
    assert "**+20.0** (1/1)" in text  # D+DZ+RPS+KI の BD-rate（1.2 倍）が最良
    assert "ロスあり全体" in text and "## 4 bit での詳細" in text
    assert not plot.write_rdc_policies(df[df.scheme != "D+DZ+RPS+KI"], tmp_path / "none.md", bits=4)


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
    assert [s.name for s in cfg.schemes] == ["D+DZ", "D+DZ+RPS+ANY", "D+DZ+RPS", "D+DZ+RPS+F10", "D+DZ+RPS+F20", "D+DZ+RPS+NI", "D+DZ+RPS+F10+NI"]
    assert cfg.bits == [2, 4, 8] and len(cfg.losses) == 5 and sum(l.p == 0 for l in cfg.losses) == 1
    assert cfg.targets == base.targets and cfg.seeds == base.seeds


def test_nack_adaptive_config():
    """packet_loss_ucf101_nack_adaptive.yaml: D+DZ+RPS+Q30 / Q50 / Q70 を固定しきい値（既定の F5 = D+DZ+RPS）・D+DZ+RPS+ANY と比べる。低ロス 0.002 を含む。"""
    from splitcomp.config import load_config

    configs = Path(__file__).resolve().parents[1] / "configs"
    cfg = load_config(PacketLossConfig, configs / "packet_loss_ucf101_nack_adaptive.yaml")
    base = load_config(PacketLossConfig, configs / "packet_loss_ucf101_nack.yaml")
    assert [s.name for s in cfg.schemes] == ["D+DZ", "D+DZ+RPS+ANY", "D+DZ+RPS", "D+DZ+RPS+Q30", "D+DZ+RPS+Q50", "D+DZ+RPS+Q70"]
    assert [s.nack_threshold for s in cfg.schemes if s.nack == "quantile"] == [0.3, 0.5, 0.7]
    assert cfg.bits == [2, 4, 8] and min(l.p for l in cfg.losses if l.p > 0) == 0.002
    assert cfg.targets == base.targets and cfg.seeds == base.seeds
    sweep = _load_sweep()
    sweep.validate_schemes(cfg)
    sweep.validate_schemes(base)


def test_resume_reads_old_runs_as_original_rdc(tmp_path):
    """nack の無い古い config.yaml を再開すると、当時の既定どおり nack: any として読む（方式名も D+DZ+RPS+ANY になる）。nack があればそのまま。"""
    import yaml

    sweep = _load_sweep()
    cfg = {"schemes": [{"name": "D+DZ", "scheme": "dpcm", "p_quant": "dz"},
                       {"name": "RDC", "scheme": "dpcm", "p_quant": "dz", "rdc": True},
                       {"name": "RDC+F5", "scheme": "dpcm", "p_quant": "dz", "rdc": True, "nack": "frame",
                        "nack_threshold": 0.05}], "shuffle": True}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    loaded = sweep.resume_config(tmp_path, [])
    assert [(s.name, s.nack) for s in loaded.schemes] == [("D+DZ", "any"), ("D+DZ+RPS+ANY", "any"), ("D+DZ+RPS", "frame")]


# --- rdo（RD 最適化の NACK ポリシー） --------------------------------------------------------


def _rdo_params(**kw):
    from splitcomp.temporal import RdoParams

    base = dict(
        damage_e=[0.0, 0.01, 0.1, 1.0],
        damage_drop=[0.0, 0.001, 0.02, 0.3],
        c_intra=1.0,
        c_inter=0.1,
        c_intra_hold=0.3,
        rho_gap=[1, 2, 5, 29],
        rho=[0.3, 0.4, 0.6, 0.9],
        mu=20.0,
    )
    base.update(kw)
    return RdoParams(**base)


def _rdo(threshold=None, gop=30, delay=1, **kw):
    return build_nack_policy("rdo", threshold, params=_rdo_params(**kw), gop=gop, delay=delay)


def test_rdo_needs_calibration():
    with pytest.raises(ValueError):
        build_nack_policy("rdo")


def test_rdo_compares_gain_and_cost():
    """欠けが大きく参照し直す先があれば NACK、欠けが小さい・GoP の終わり際・ロスなしなら許容する。"""
    p = _rdo()
    assert not p.should_nack(_report(0, "I", k=100))  # ロスなし
    assert not p.should_nack(_report(1, k=10, lost=1, frac=0.01))  # 小さな欠け: 得 μ·δ(0.001)·28 ≈ 0.06 < 損 (ρ(2) − ρ(1))/R̄ ≈ 0.31
    p = _rdo()
    p.should_nack(_report(0, "I", k=100))
    assert p.should_nack(_report(1, k=10, lost=5, frac=0.5))  # 大きな欠け: 0 を参照し直す損（ρ(2) − ρ(1)）は小さい
    p = _rdo()
    for t in range(29):
        p.should_nack(_report(t, "I" if t == 0 else "P", k=10))
    assert not p.should_nack(_report(29, k=10, lost=5, frac=0.5))  # GoP の最後のフレーム: 次の I フレームが先に来る


def test_rdo_scale_changes_aggressiveness():
    """threshold（μ の倍率）が大きいほど NACK しやすい。0 に近いと NACK しない。"""
    def nacks(threshold):
        p = _rdo(threshold)
        p.should_nack(_report(0, "I", k=100))
        return p.should_nack(_report(1, k=10, lost=1, frac=0.1))

    assert nacks(100.0) and not nacks(1e-3)


def test_rdo_intra_cost_grows_with_loss_rate():
    """参照し直す先が無い（I フレームにする）ときの損は、ロス率が高いほど（送り直した I フレームもまた欠けるので）大きい。"""
    costs = []
    for lost in (0, 5, 20):
        p = _rdo()
        p.sent, p.lost = 100, lost
        costs.append(p.intra_cost(horizon=28, k_intra=100))
    assert costs[0] < costs[1] < costs[2]
    assert costs[0] == pytest.approx((1 - 0.3) / ((1 + 29 * 0.3) / 30))


def test_rdo_i_frame_loss_tolerated_at_high_loss_rate():
    """同じ I フレームの欠け（10%）でも、それまでのロス率が低いと NACK し、高いと許容する。

    ロス率が高いと、送り直した I フレームも同じくらい欠ける見込みなので、参照し直しても得が無い（I フレームを送り直し続けない）。
    """
    def decide(lost_per_frame):  # 2 つ目の GoP の I フレームは直前の f̂ で補えるので e = c_intra_hold·ℓ
        p = _rdo()
        p.should_nack(_report(0, "I", k=100))
        for t in range(1, 30):  # 1 つ目の GoP（ロス率 lost_per_frame / 10）
            p.should_nack(_report(t, k=10, lost=lost_per_frame))
        return p.should_nack(_report(30, "I", k=100, lost=10, frac=0.1))  # 2 つ目の GoP の先頭

    assert decide(0)  # p̂ ≈ 0.02
    assert not decide(3)  # p̂ ≈ 0.2


def test_rdo_anchor_skips_broken_frames():
    p = _rdo()
    p.should_nack(_report(0, "I", k=100))
    p.should_nack(_report(1, k=10))
    assert p.should_nack(_report(2, k=10, lost=8, frac=0.8))
    assert p.anchor(3) == 1  # 2 は NACK 済み
    assert p.anchor(1) == 0


def test_load_rdo_calibration(tmp_path):
    import dataclasses
    import json

    from splitcomp.temporal import load_rdo_calibration

    params = dataclasses.asdict(_rdo_params())
    for name in ("a/x", "b/y"):
        data = {"meta": {}, "targets": {name: {"4": dict(params, agreement=0.9, loss_curve={})}}}
        (tmp_path / f"{name.replace('/', '_')}.json").write_text(json.dumps(data))
    calib = load_rdo_calibration(tmp_path)
    assert set(calib) == {"a/x", "b/y"} and calib["a/x"][4] == _rdo_params()
    assert set(load_rdo_calibration(tmp_path / "a_x.json")) == {"a/x"}
    (tmp_path / "a_x_copy.json").write_text((tmp_path / "a_x.json").read_text())
    with pytest.raises(ValueError):
        load_rdo_calibration(tmp_path)  # 同じ target が 2 つ


def test_validate_rdo_schemes(tmp_path):
    sweep = _load_sweep()

    def check(cfg_kw=None, **kw):
        cfg = PacketLossConfig(schemes=[TemporalSchemeConfig(name="X", **kw)], **(cfg_kw or {}))
        sweep.validate_schemes(cfg)

    check(rdc=True, nack="rdo", nack_calibration="c")
    for bad in (
        dict(rdc=True, nack="rdo"),  # 校正値が無い
        dict(rdc=True, nack="frame", nack_calibration="c"),  # rdo 以外に校正値
        dict(rdc=True, nack="rdo", nack_calibration="c", streams=2),
        dict(rdc=True, nack="rdo", nack_calibration="c", rdc_fallback="ref"),
        dict(rdc=True, nack="rdo", nack_calibration="c", nack_threshold=0),
        dict(rdc=True, nack="rdo", nack_calibration="c", gop=10),
    ):
        with pytest.raises(SystemExit):
            check(**bad)
    for cfg_kw in ({"concealment": "zero"}, {"shuffle": False}):
        with pytest.raises(SystemExit):
            check(cfg_kw, rdc=True, nack="rdo", nack_calibration="c")


def test_load_calibrations_checks_targets_and_bits(tmp_path):
    import dataclasses
    import json

    sweep = _load_sweep()
    params = dataclasses.asdict(_rdo_params(bits=[2, 4], gop=30))
    data = {"meta": {}, "targets": {"resnet50/layer1": {"2": params, "4": params}}}
    (tmp_path / "resnet50_layer1.json").write_text(json.dumps(data))
    scheme = TemporalSchemeConfig(name="R", rdc=True, nack="rdo", nack_calibration=str(tmp_path))
    cfg = PacketLossConfig(schemes=[TemporalSchemeConfig(name="D"), scheme], bits=[2, 4])
    cfg.targets = [SimpleNamespace(model=SimpleNamespace(name="resnet50"), split_point="layer1")]
    calib = sweep.load_calibrations(cfg)
    assert set(calib["resnet50/layer1"]) == {("R", 2), ("R", 4)}
    cfg.gop = 20
    with pytest.raises(SystemExit):
        sweep.load_calibrations(cfg)  # GoP が違う
    cfg.gop = 30
    cfg.bits = [2, 4, 8]
    with pytest.raises(SystemExit):
        sweep.load_calibrations(cfg)  # bits の一覧が違う（μ の差分が変わる）
    cfg.bits = [2, 8]
    with pytest.raises(SystemExit):
        sweep.load_calibrations(cfg)  # 8 bit の校正値が無い
    scheme.nack_calibration = str(tmp_path / "none")
    with pytest.raises(SystemExit):
        sweep.load_calibrations(cfg)  # ファイルが無い


def test_rdc_recon_with_rdo():
    """rdo: ロスなしでは元の符号化と同じ。μ が極端に小さければ NACK しない、大きければ NACK する。"""
    sweep = _load_sweep()
    torch.manual_seed(0)
    base = torch.randn(64, 28, 28)
    feats = torch.stack([base + 0.01 * t * torch.randn(64, 28, 28) for t in range(30)])
    cfg = PacketLossConfig()

    def run(p, threshold):
        sc = TemporalSchemeConfig(name="x", rdc=True, nack="rdo", nack_threshold=threshold, nack_calibration="c")
        acc = sweep._Accumulator(cfg.gop)
        sweep._rdc_recon(feats, cfg, sc, 4, LossConfig("bernoulli", p), 0, 0, acc, nack_params=_rdo_params())
        return acc

    assert run(0.0, 1.0).bytes == _run(sweep, feats, p=0.0).bytes
    assert run(0.05, 1e-6).nacks == 0
    assert run(0.05, 1e6).nacks > 0


def _load_calibrate(monkeypatch):
    import sys

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    monkeypatch.delitem(sys.modules, "nack_calibrate", raising=False)
    import nack_calibrate

    return nack_calibrate


def test_calibrate_helpers(monkeypatch):
    import numpy as np

    cal = _load_calibrate(monkeypatch)
    # pava: 単調非減少に当てはめる（違反した隣どうしを重み付き平均）
    assert cal.pava(np.arange(4), np.array([0.0, 2.0, 1.0, 3.0]), np.ones(4)).tolist() == [0.0, 1.5, 1.5, 3.0]
    # μ = d ln R / dA（両側の点の差。一致率の差が小さすぎるときは下限）
    mu = cal.exchange_rates([2, 4, 8], {2: 1.0, 4: math.e, 8: math.e**2}, {2: 0.5, 4: 0.75, 8: 0.75})
    assert mu[2] == pytest.approx(4.0) and mu[4] == pytest.approx(2 / 0.25)
    assert mu[8] == pytest.approx(1 / cal.MIN_AGREEMENT_DIFF)
    # δ(e): (0, 0) から始まり単調非減少
    rng = np.random.default_rng(0)
    es = 10 ** rng.uniform(-4, 0, 500)
    drops = 0.3 * es + rng.normal(0, 0.01, 500)
    xs, ys = cal.damage_curve(es, drops)
    assert xs[0] == 0 and ys[0] == 0 and all(np.diff(xs) > 0) and all(np.diff(ys) >= 0)


def test_nack_rdo_config():
    """packet_loss_ucf101_nack_rdo.yaml: D+DZ+RPS+RDO（倍率 0.5 / 1 / 2）を固定しきい値（既定の F5 = D+DZ+RPS / F10）・D+DZ+RPS+ANY と比べる。"""
    from splitcomp.config import load_config

    configs = Path(__file__).resolve().parents[1] / "configs"
    cfg = load_config(PacketLossConfig, configs / "packet_loss_ucf101_nack_rdo.yaml")
    base = load_config(PacketLossConfig, configs / "packet_loss_ucf101_nack.yaml")
    assert [s.name for s in cfg.schemes] == ["D+DZ", "D+DZ+RPS+ANY", "D+DZ+RPS", "D+DZ+RPS+F10", "D+DZ+RPS+RDO", "D+DZ+RPS+RDO50", "D+DZ+RPS+RDO200", "D+DZ+RPS+RDO-D"]
    assert [s.nack_threshold for s in cfg.schemes if s.nack == "rdo"] == [None, 0.5, 2.0]
    assert cfg.bits == [2, 4, 8] and cfg.targets == base.targets and cfg.seeds == base.seeds
    sweep = _load_sweep()
    sweep.validate_schemes(cfg)
    sweep.validate_schemes(base)


def test_rdo_intra_cost_is_a_fixed_point():
    """π_I は π = f(π)（f: 損を base/(1 − π) としたときに送り直した I フレームがまた NACK される確率）の交点として求まる。

    単純な反復では f が離散値で飛ぶため 2 つの値を行き来することがある（例: μ=5, p̂=0.1, k=5, H=15）。二分法なら、
    f の飛びをはさむ点に収束し、その前後で f(π) − π の符号が変わる。
    """
    from splitcomp.temporal.nack import PI_INTRA_MAX

    for mu in (5.0, 20.0, 100.0):
        for lost in (2, 10, 30):
            for k in (5, 30, 100):
                for horizon in (5, 15, 28):
                    p = _rdo(mu=mu)
                    p.sent, p.lost = 100, lost
                    base = (1 - p.params.rate(1)) / p.mean_rate
                    pi = 1 - base / p.intra_cost(horizon, k)
                    assert 0 <= pi <= PI_INTRA_MAX + 1e-12
                    if 0 < pi < PI_INTRA_MAX - 1e-6:
                        assert p._renack_prob(max(pi - 1e-4, 0), horizon, k) >= pi - 1e-4
                        assert p._renack_prob(min(pi + 1e-4, PI_INTRA_MAX), horizon, k) <= pi + 1e-4


# --- rdo_d（校正なし版） ----------------------------------------------------------------------


def _online(t, kind="P", ref=None, k=10, lost=0, frac=None, damage=0.0, nbytes=1000, rate=1000.0, coarse=600.0,
            cerr=0.01, hold=0.05, gap_rate=None):
    r = _report(t, kind, ref, k, lost, frac, damage)
    r.num_bytes, r.rate_bits, r.coarse_bits, r.coarse_error, r.hold_ratio = nbytes, rate, coarse, cerr, hold
    r.gap_rate = gap_rate or (lambda g: 1.0 + 0.1 * (g - 1))
    return r


def test_rdo_d_needs_no_calibration():
    p = build_nack_policy("rdo_d")
    assert p.needs_damage and p.needs_online_stats and p.threshold == 1.0


def test_rdo_d_lambda_from_coarse_quantization():
    """λ は GoP 1 個分（I 1 枚 + P K−1 枚）の構成で ln(R(q)/R(2q)) / 1 フレームあたりの ΔD。threshold を掛ける。

    P フレームがまだ無ければ I フレームだけ。GoP の中の位置（それまでに受けた P フレームの数）によらない。
    """
    p = build_nack_policy("rdo_d", threshold=2.0, gop=10)
    assert p.lam == 0.0
    p.should_nack(_online(0, "I", rate=1000.0, coarse=500.0, cerr=0.02, nbytes=3000))
    assert p.lam == pytest.approx(2.0 * math.log(2) / 0.02)
    p.should_nack(_online(1, rate=200.0, coarse=100.0, cerr=0.04))
    want = 2.0 * math.log((1000 + 9 * 200) / (500 + 9 * 100)) / ((0.02 + 9 * 0.04) / 10)
    assert p.lam == pytest.approx(want)
    for t in range(2, 8):
        p.should_nack(_online(t, rate=200.0, coarse=100.0, cerr=0.04))
    assert p.lam == pytest.approx(want)  # 同じ P フレームが続けば変わらない
    assert p._mean_rate() == pytest.approx((3000 + 9 * 1000) / 10)


def test_rdo_d_compares_error_and_rate():
    """欠けた誤差が大きく参照し直す損が小さければ NACK、誤差が小さければ許容、GoP の終わり際も許容する。"""
    def run(damage, t_last=1):
        p = build_nack_policy("rdo_d")
        p.should_nack(_online(0, "I", nbytes=3000))
        for t in range(1, t_last):
            p.should_nack(_online(t))
        return p.should_nack(_online(t_last, lost=5, frac=0.5, damage=damage))

    # λ = ln(1000/600)/0.01 ≈ 51。得 ≈ λ·28·damage、損 ≈ 0.1·R_P/R̄（参照の距離 2）
    assert run(0.05)
    assert not run(1e-5)
    assert not run(0.05, t_last=29)


def test_rdo_d_first_frame_uses_its_own_rate():
    """クリップの最初の I フレーム: P フレームの送信量は 0、平均はそのフレーム自身とみなす（損 = 1/(1 − π_I)）。"""
    p = build_nack_policy("rdo_d")
    assert p.should_nack(_online(0, "I", k=100, lost=50, frac=0.5, damage=0.5, nbytes=3000))
    p = build_nack_policy("rdo_d")
    assert not p.should_nack(_online(0, "I", k=100, lost=1, frac=0.01, damage=1e-6, nbytes=3000))


def test_rdc_recon_with_rdo_d():
    """rdo_d: ロスなしでは元の符号化と同じ。λ の倍率が極端に小さければ NACK しない、大きければ NACK する。

    特徴はランダムウォークにする（遠いフレームほど差が大きく、参照し直すと送信量が増える）。フレームごとに独立なノイズだと
    参照し直す損が 0 と見積もられ、λ がどれだけ小さくても得があれば NACK する（それは正しい動き）。
    """
    sweep = _load_sweep()
    torch.manual_seed(0)
    feats = torch.randn(64, 28, 28) + torch.cumsum(0.05 * torch.randn(30, 64, 28, 28), 0)
    plain = _run(sweep, feats, p=0.0)
    assert _run(sweep, feats, p=0.0, nack="rdo_d").bytes == plain.bytes
    assert _run(sweep, feats, nack="rdo_d", nack_threshold=1e-9).nacks == 0
    assert _run(sweep, feats, nack="rdo_d", nack_threshold=1e9).nacks > 0


def test_online_stats_estimates_coarse_quantization():
    """_online_stats: 1 bit 粗くすると送信量が減って誤差が増える。直前との差の比・距離ごとの送信量の比も入る。"""
    sweep = _load_sweep()
    torch.manual_seed(0)
    base = torch.randn(64, 28, 28)
    feats = base + torch.cumsum(0.05 * torch.randn(6, 64, 28, 28), 0)  # ランダムウォーク: 遠いフレームほど差が大きい
    cfg = PacketLossConfig()
    sc = TemporalSchemeConfig(name="x", rdc=True, nack="rdo_d")
    enc = sweep.make_encoder(cfg, sc, 4, rdc=True)
    dec = TemporalDecoder(cfg.concealment)
    recon = torch.empty_like(feats)
    for t in range(6):
        frame = enc.encode(feats[t])
        layout, _ = sweep._layout_cached(frame.idx, 4, cfg, None)
        recon[t] = dec.decode(frame)
        r = FrameReport(t, frame.kind, frame.ref, layout.num_packets, 0)
        sweep._online_stats(r, frame, None, layout, recon, t, enc, sc, 4)
        assert r.num_bytes == layout.bytes
        # P フレームの小さな差分は、2q にすると dead-zone で全て 0 になりうる（エントロピー 0）
        assert r.rate_bits > r.coarse_bits >= 0 and r.coarse_error > 0
        assert (r.hold_ratio >= 0) == (t > 0)
        if t >= 1:
            assert r.gap_rate(1) == 1.0 and r.gap_rate(t + 2) >= r.gap_rate(t) > 1.0 - 1e-9  # 遠いフレームとの差ほど大きい
        if t >= 2:
            assert r.gap_rate(2) > 1.0  # 参照し直す先が GoP 先頭（距離 2）でも、損を 0 にしない


def test_bin_dither_stays_in_quantizer_bins():
    """ゆらぎを足した「本来の値」は、同じ q で量子化し直すと元のインデックスに戻る（sym / dz とも）。sym の誤差は約 q²/12。"""
    sweep = _load_sweep()
    from splitcomp.temporal.quantize import dequantize, quantize

    torch.manual_seed(0)
    x = torch.randn(20000) * 3
    for mode in ("sym", "dz"):
        idx, q = quantize(x, 8, mode, step=0.5)
        inner = idx.abs() < 100  # 飽和したビン（端）は開いているので除く
        offset = sweep._bin_dither(idx, q, mode, torch.Generator().manual_seed(0))
        again, _ = quantize(dequantize(idx, q) + offset, 8, mode, step=q)
        assert torch.equal(again[inner], idx[inner])
        if mode == "sym":
            assert offset.pow(2).mean().item() == pytest.approx(q * q / 12, rel=0.05)


def test_validate_rdo_d_schemes():
    sweep = _load_sweep()

    def check(cfg_kw=None, **kw):
        sweep.validate_schemes(PacketLossConfig(schemes=[TemporalSchemeConfig(name="X", **kw)], **(cfg_kw or {})))

    check(rdc=True, nack="rdo_d")
    for bad in (dict(rdc=True, nack="rdo_d", streams=2), dict(rdc=True, nack="rdo_d", rdc_fallback="ref"),
                dict(rdc=True, nack="rdo_d", nack_threshold=0), dict(rdc=True, nack="rdo_d", nack_calibration="c")):
        with pytest.raises(SystemExit):
            check(**bad)
    for cfg_kw in ({"concealment": "zero"}, {"shuffle": False}):
        with pytest.raises(SystemExit):
            check(cfg_kw, rdc=True, nack="rdo_d")


def test_rps_name_must_match_policy():
    """D+DZ+RPS / D+DZ+RPS3 は既定の F5、+ANY の付く方式は nack: any でないと検証で止まる（名前と中身の食い違いを防ぐ）。"""
    sweep = _load_sweep()

    def check(*schemes):
        sweep.validate_schemes(PacketLossConfig(schemes=list(schemes)))

    check(TemporalSchemeConfig("D+DZ+RPS", "dpcm", "dz", rdc=True),
          TemporalSchemeConfig("D+DZ+RPS3", "dpcm", "dz", rdc=True, feedback_delay=3),
          TemporalSchemeConfig("D+DZ+RPS+ANY", "dpcm", "dz", rdc=True, nack="any"),
          TemporalSchemeConfig("D+DZ+RPS+F10", "dpcm", "dz", rdc=True, nack_threshold=0.1))
    for bad in (TemporalSchemeConfig("D+DZ+RPS", "dpcm", "dz", rdc=True, nack="any"),
                TemporalSchemeConfig("D+DZ+RPS", "dpcm", "dz", rdc=True, nack_threshold=0.1),
                TemporalSchemeConfig("D+DZ+RPS3", "dpcm", "dz", rdc=True, feedback_delay=3, rdc_fallback="ref"),
                TemporalSchemeConfig("D+DZ+RPS+ANY", "dpcm", "dz", rdc=True)):
        with pytest.raises(SystemExit):
            check(bad)
