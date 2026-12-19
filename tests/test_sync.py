"""SDC（Synchronized Delta Coding, TemporalEncoder の sync=True）のテスト。

端末がクラウドのロス報告からクラウドの復号を再現し、クラウドが実際に持つ f̂ との差分で P フレームを送ること、
ロスが無ければフィードバックなしの DPCM と同じ符号化になること、実験スクリプトの閉ループと検証を確かめる。
"""

import importlib.util
from pathlib import Path

import pytest
import torch

from splitcomp.config import LossConfig, PacketLossConfig, TemporalSchemeConfig
from splitcomp.temporal import TemporalDecoder, TemporalEncoder

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _feats(T=40, shape=(16, 8, 8)):
    torch.manual_seed(0)
    base = torch.randn(shape)
    return torch.stack([base + 0.02 * t * torch.randn(shape) for t in range(T)])


def _closed_loop(feats, sync, d=1, p=0.1, gop=15, concealment="hold", lose_first=False, streams=1, shuffle_reports=False):
    """端末とクラウドを 1 フレームずつ動かす。(フレームごとの特徴の誤差, 端末の再現とクラウドの f̂ の最大のずれ) を返す。

    shuffle_reports なら、同じフレームに届く報告の順番を逆にする（報告が順不同に届く場合）。
    """
    enc = TemporalEncoder("dpcm", 4, gop, "dz", streams=streams, sync=sync, concealment=concealment)
    dec = TemporalDecoder(concealment)
    g = torch.Generator().manual_seed(1)
    pending: dict[int, list] = {}
    outs, errs, mismatch = {}, [], 0.0
    for t in range(feats.shape[0]):
        reports = pending.pop(t, [])
        for s, m in (reversed(reports) if shuffle_reports else reports):
            enc.report_loss(s, m)
        if sync:  # 報告が届いたフレーム（t − d 以前）は、端末の再現がクラウドと完全に一致する
            for k, v in enc.mirror.items():
                if k <= t - d:
                    mismatch = max(mismatch, (v - outs[k]).abs().max().item())
        frame = enc.encode(feats[t])
        mask = torch.rand(frame.idx.numel(), generator=g) > p
        if lose_first and t == 0:
            mask[: mask.numel() // 2] = False  # I フレームの半分を落とす
        outs[t] = dec.decode(frame, mask).clone()
        pending.setdefault(t + d, []).append((t, mask))
        errs.append((outs[t] - feats[t]).pow(2).mean().item())
    return errs, mismatch


def test_sync_without_loss_matches_plain_dpcm():
    feats = _feats()
    a = TemporalEncoder("dpcm", 4, 15, "dz")
    b = TemporalEncoder("dpcm", 4, 15, "dz", sync=True)
    for t in range(feats.shape[0]):
        fa, fb = a.encode(feats[t]), b.encode(feats[t])
        assert torch.equal(fa.idx, fb.idx) and fa.q == fb.q and fa.ref == fb.ref
        b.report_loss(t, torch.ones(fb.idx.numel(), dtype=torch.bool))  # ロスの無い報告では何も変わらない
    assert not b.diverged


@pytest.mark.parametrize("concealment", ["hold", "zero"])
@pytest.mark.parametrize("d", [1, 3])
def test_mirror_matches_cloud(d, concealment):
    """報告が届いたフレームについて、端末が再現したクラウドの f̂ は実際のクラウドの f̂ と完全に一致する（GoP をまたいでも）。"""
    errs, mismatch = _closed_loop(_feats(), sync=True, d=d, concealment=concealment)
    assert mismatch == 0.0


def test_mirror_matches_cloud_with_streams_and_unordered_reports():
    feats = _feats()
    assert _closed_loop(feats, sync=True, d=3, streams=2)[1] == 0.0
    assert _closed_loop(feats, sync=True, d=4, gop=5, p=0.2, shuffle_reports=True)[1] == 0.0
    assert _closed_loop(feats, sync=True, d=6, gop=5, p=0.2)[1] == 0.0  # GoP + 1 まで


def test_sync_reduces_drift():
    """ロスがあると、SDC の特徴の誤差は DPCM より小さく、報告が早いほど小さい。"""
    feats = _feats()
    plain = sum(_closed_loop(feats, sync=False)[0])
    d1 = sum(_closed_loop(feats, sync=True, d=1)[0])
    d3 = sum(_closed_loop(feats, sync=True, d=3)[0])
    assert d1 < d3 < plain


def test_sync_repairs_lost_intra():
    """I フレームの欠けも、その後の P フレームで埋まる（DPCM では GoP の終わりまで残る）。"""
    feats = _feats(T=15)
    plain, _ = _closed_loop(feats, sync=False, p=0.0, lose_first=True)
    sync, _ = _closed_loop(feats, sync=True, p=0.0, lose_first=True)
    assert sync[0] == pytest.approx(plain[0])  # 欠けたフレーム自体は同じ
    assert sync[-1] < 0.2 * plain[-1]


def test_sync_rejects_other_modes():
    with pytest.raises(ValueError):
        TemporalEncoder("fd", 4, sync=True)
    with pytest.raises(ValueError):
        TemporalEncoder("dpcm", 4, rdc=True, sync=True)


def test_sync_recon_in_sweep():
    """実験スクリプトの閉ループ: ロスなしなら D+DZ と同じ、ロスありなら誤差が小さく、ロス報告とその大きさを数える。"""
    sweep = _load_script("packet_loss_sweep")
    feats = _feats(T=30, shape=(64, 28, 28))
    cfg = PacketLossConfig()
    plain_sc = TemporalSchemeConfig(name="D+DZ", scheme="dpcm", p_quant="dz")
    sync_sc = TemporalSchemeConfig(name="SDC", scheme="dpcm", p_quant="dz", sync=True)

    def run(sc, p):
        acc = sweep._Accumulator(cfg.gop)
        loss = LossConfig("bernoulli", p)
        if sc.sync:
            recon, _ = sweep._sync_recon(feats, cfg, sc, 4, loss, 0, 0, acc)
        else:
            recon, _ = sweep._decode_recon(sweep.encode_clip(feats, cfg, sc, 4), feats, cfg, loss, 0, 0, acc)
        return recon, acc

    r_plain, _ = run(plain_sc, 0.0)
    r_sync, acc = run(sync_sc, 0.0)
    assert torch.equal(r_plain, r_sync) and acc.nacks == 0 and acc.feedback_bytes == 0
    r_plain, _ = run(plain_sc, 0.1)
    r_sync, acc = run(sync_sc, 0.1)
    assert (r_sync - feats).pow(2).mean() < (r_plain - feats).pow(2).mean()
    assert acc.nacks > 0 and acc.feedback_bytes >= acc.nacks * (sweep.SYNC_REPORT_HEADER + 1)
    assert acc.forced_intra == 0
    # フィードバックなしの符号化（encoded）を使い回しても、結果は同じ
    encoded = sweep.encode_clip(feats, cfg, sync_sc, 4)
    acc2 = sweep._Accumulator(cfg.gop)
    r_cached, _ = sweep._sync_recon(feats, cfg, sync_sc, 4, LossConfig("bernoulli", 0.1), 0, 0, acc2, encoded, {})
    assert torch.equal(r_cached, r_sync) and acc2.bytes == acc.bytes


def test_validate_sync_schemes():
    sweep = _load_script("packet_loss_sweep")

    def check(**kw):
        sweep.validate_schemes(PacketLossConfig(schemes=[TemporalSchemeConfig(name="X", **kw)]))

    check(sync=True, feedback_delay=3)
    check(sync=True, feedback_delay=6, gop=5)  # GoP + 1 まで
    for kw in [dict(sync=True, scheme="fd"), dict(sync=True, rdc=True), dict(sync=True, arq=1),
               dict(sync=True, feedback_delay=0), dict(sync=True, scheme="dwd"), dict(sync=True, feedback_delay=7, gop=5)]:
        with pytest.raises(SystemExit):
            check(**kw)


def test_sdc_config():
    from splitcomp.config import load_config

    configs = ROOT / "configs"
    cfg = load_config(PacketLossConfig, configs / "packet_loss_ucf101_sdc.yaml")
    adaptive = load_config(PacketLossConfig, configs / "packet_loss_ucf101_nack_adaptive.yaml")
    assert [(s.name, s.sync, s.feedback_delay) for s in cfg.schemes] == [
        ("D+DZ", False, 1), ("D+DZ+RPS+ANY", False, 1), ("D+DZ+RPS", False, 1), ("SDC", True, 1), ("SDC3", True, 3)]
    # D+DZ+RPS 系は nack の設定と同じ定義（実行をまたいで比べられるように）
    import dataclasses

    nack = {s.name: s for s in load_config(PacketLossConfig, configs / "packet_loss_ucf101_nack.yaml").schemes}
    for s in cfg.schemes:
        if s.rdc:
            assert dataclasses.asdict(s) == dataclasses.asdict(nack[s.name])
    # nack_adaptive の結果と並べて比べられるよう、条件・ビット数・損失・シードをそろえる
    assert cfg.targets == adaptive.targets and cfg.bits == adaptive.bits and cfg.seeds == adaptive.seeds
    assert [l.display_name() for l in cfg.losses] == [l.display_name() for l in adaptive.losses]
    _load_script("packet_loss_sweep").validate_schemes(cfg)


def test_plot_counts_sync_as_feedback_scheme():
    import pandas as pd

    plot = _load_script("packet_loss_plot")
    df = pd.DataFrame({"scheme": ["D+DZ", "D+DZ+RPS", "SDC"], "rdc": [False, True, False], "sync": [False, False, True]})
    assert plot.rdc_schemes(df) == ["SDC", "D+DZ+RPS"]  # SCHEMES の順（提案手法の SDC が先）
    assert plot.rdc_schemes(df.drop(columns="sync")) == ["D+DZ+RPS"]  # sync 列の無い古い結果
