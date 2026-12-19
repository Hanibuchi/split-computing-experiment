"""フィードバック方式（SDC・D+DZ+RPS）の比較手法（GoP 短縮・ARQ・H.264）のテスト。"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from splitcomp.config import LossConfig, TemporalSchemeConfig
from splitcomp.temporal import TemporalEncoder, build_loss_model, entropy_layout


def _load_sweep():
    path = Path(__file__).resolve().parents[1] / "scripts" / "packet_loss_sweep.py"
    spec = importlib.util.spec_from_file_location("packet_loss_sweep", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def sweep():
    return _load_sweep()


def _feats(T=30, C=16, H=14, W=14, seed=0):
    g = torch.Generator().manual_seed(seed)
    base = torch.relu(torch.randn(C, H, W, generator=g))
    return torch.stack([base + 0.05 * t / T + 0.02 * torch.randn(C, H, W, generator=g) for t in range(T)])


# --- GoP 短縮 -----------------------------------------------------------------


def test_scheme_gop_sets_intra_period(sweep):
    """方式の gop: 10 で、t mod 10 = 0 のフレームが I フレームになる（全体の gop は 30 のまま）。"""

    class Cfg:
        gop = 30

    scheme = TemporalSchemeConfig("D+DZ+G10", "dpcm", "dz", gop=10)
    enc = sweep.make_encoder(Cfg, scheme, 4)
    kinds = [enc.encode(f).kind for f in _feats()]
    assert [t for t, k in enumerate(kinds) if k == "I"] == [0, 10, 20]
    assert sweep.scheme_gop(Cfg, TemporalSchemeConfig("D+DZ")) == 30


def test_encoding_key_distinguishes_gop_and_codec(sweep):
    base = sweep.encoding_key(TemporalSchemeConfig("D+DZ", "dpcm", "dz"), 4)
    assert sweep.encoding_key(TemporalSchemeConfig("D+DZ+G10", "dpcm", "dz", gop=10), 4) != base
    # ARQ は送り方だけ違うので、符号化は D+DZ と使い回せる
    assert sweep.encoding_key(TemporalSchemeConfig("D+DZ+ARQ", "dpcm", "dz", arq=-1), 4) == base
    assert sweep.encoding_key(TemporalSchemeConfig("H264", codec="h264", qp=[27]), 27) != base


# --- ARQ ----------------------------------------------------------------------


def _layout():
    enc = TemporalEncoder("fd", 8)
    frame = enc.encode(torch.randn(64, 28, 28))
    return entropy_layout(frame.idx, 8, 1400)


def test_layout_has_packet_bytes():
    layout = _layout()
    assert layout.packet_bytes is not None and len(layout.packet_bytes) == layout.num_packets
    assert int(layout.packet_bytes.sum()) == layout.bytes


def test_arq_without_loss_sends_same_bytes(sweep):
    layout = _layout()
    acc = sweep._Accumulator(30)
    loss = build_loss_model(LossConfig(name="bernoulli", p=0.0), 0)
    lost = sweep._transmit(layout, loss, 0.0, acc, arq=-1)
    assert not lost.any() and acc.bytes == layout.bytes and acc.retx_packets == 0 and acc.nacks == 0


def test_unlimited_arq_recovers_all_packets(sweep):
    layout = _layout()
    acc = sweep._Accumulator(30)
    loss = build_loss_model(LossConfig(name="bernoulli", p=0.3), 1)
    for _ in range(20):
        assert not sweep._transmit(layout, loss, 0.0, acc, arq=-1).any()
    assert acc.retx_packets > 0 and acc.residual_lost == 0
    assert acc.bytes > 20 * layout.bytes


def test_arq_once_adds_bytes_of_resent_packets(sweep):
    """arq=1: 1 回目に落ちたパケットの長さの分だけ送信量が増え、再送でも落ちたものは残る。"""
    layout = _layout()
    p = 0.5
    ref_loss = build_loss_model(LossConfig(name="bernoulli", p=p), 3)
    first = ref_loss.drop(layout.num_packets)
    second = ref_loss.drop(int(first.sum()))

    acc = sweep._Accumulator(30)
    lost = sweep._transmit(layout, build_loss_model(LossConfig(name="bernoulli", p=p), 3), 0.0, acc, arq=1)
    resent = np.flatnonzero(first)
    assert acc.retx_packets == len(resent) and acc.nacks == 1
    assert acc.bytes == layout.bytes + int(layout.packet_bytes[torch.from_numpy(resent)].sum())
    expected = np.zeros(layout.num_packets, dtype=bool)
    expected[resent] = second
    assert np.array_equal(lost, expected)


# --- H.264 --------------------------------------------------------------------

av = pytest.importorskip("av")
from splitcomp.temporal.videocodec import (  # noqa: E402
    H264FeatureCodec,
    from_image,
    split_nal_units,
    tile_shape,
    to_image,
)


@pytest.mark.parametrize("C", [1, 16, 30, 64])
def test_tiling_round_trip(C):
    f = torch.rand(C, 7, 9)
    img = to_image(f, 0.0, 1.0)
    rows, cols = tile_shape(C)
    assert rows * cols >= C and img.shape[0] % 2 == 0 and img.shape[1] % 2 == 0
    back = from_image(img, (C, 7, 9), 0.0, 1.0)
    assert back.shape == f.shape and float((back - f).abs().max()) <= 0.5 / 255 + 1e-6


def test_split_nal_units():
    data = b"\x00\x00\x00\x01\x67abc\x00\x00\x01\x68de\x00\x00\x00\x01\x65fgh"
    nals = split_nal_units(data)
    assert b"".join(nals) == data and len(nals) == 3


def test_h264_lossless_channel_and_qp_order():
    feats = _feats()
    mses, sizes = [], []
    for qp in (22, 40):
        codec = H264FeatureCodec(qp, gop=30, mtu=1400)
        clip = codec.encode(feats)
        assert len(clip.frames) == 30
        assert all(f.layout.max_bytes <= 1400 for f in clip.frames)
        assert clip.frames[0].headers and not clip.frames[1].headers  # SPS / PPS は GoP 先頭にだけ付く
        recon = codec.decode(clip, [None] * 30)
        assert recon.shape == feats.shape
        mses.append(float((recon - feats).pow(2).mean()))
        sizes.append(sum(f.layout.bytes for f in clip.frames))
    assert mses[0] < mses[1] and sizes[0] > sizes[1]


def test_h264_decodes_with_lost_slices():
    """スライスが落ちても全フレームが復号され（欠けた部分は補われる）、ロスなしより誤差が大きい。"""
    feats = _feats(C=64, H=28, W=28)
    codec = H264FeatureCodec(22, gop=30, mtu=400)
    clip = codec.encode(feats)
    clean = float((codec.decode(clip, [None] * 30) - feats).pow(2).mean())
    rng = np.random.default_rng(0)
    lost = [rng.random(n) < 0.3 for n in clip.num_packets]
    lost[5][:] = True  # フレームのスライスが全部落ちても止まらない
    recon = codec.decode(clip, lost)
    assert torch.isfinite(recon).all()
    assert float((recon - feats).pow(2).mean()) > clean


def test_h264_scheme_through_sweep(sweep):
    """sweep の codec の経路（符号化 → ロス → 復号）が動き、ロスなしでは送信量がレイアウトの合計と一致する。"""

    class Cfg:
        gop = 30
        mtu = 1400

    scheme = TemporalSchemeConfig("H264", codec="h264", qp=[30])
    feats = _feats()
    encoded = sweep.encode_codec_clip(feats, Cfg, scheme, 30)
    acc = sweep._Accumulator(30)
    recon, entropies = sweep._codec_recon(encoded, feats, Cfg, scheme, LossConfig(name="bernoulli", p=0.0), 0, 0, acc)
    assert recon.shape == feats.shape and len(entropies) == 30
    assert acc.bytes == sum(f.layout.bytes for f in encoded.frames)


def test_finished_targets_counts_qp_rows(sweep, tmp_path):
    """全行そろったかの判定は、H264 の行数を bits ではなく qp の数で数える。"""
    import json

    from splitcomp.config import PacketLossConfig

    cfg = PacketLossConfig(
        schemes=[TemporalSchemeConfig("D+DZ"), TemporalSchemeConfig("H264", codec="h264", qp=[22, 27, 32])],
        bits=[4],
        losses=[LossConfig(name="bernoulli", p=0.0, label="no_loss"), LossConfig(name="bernoulli", p=0.1)],
    )
    row = {"model": "resnet50", "split_point": "layer2"}
    path = tmp_path / "results.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for _ in range(7)), encoding="utf-8")
    assert sweep.finished_targets(tmp_path, cfg) == set()  # (1 + 3) × 2 = 8 行に 1 行足りない
    path.write_text("".join(json.dumps(row) + "\n" for _ in range(8)), encoding="utf-8")
    assert sweep.finished_targets(tmp_path, cfg) == {"resnet50/layer2"}
