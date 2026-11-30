"""中間特徴を既存の動画コーデック（H.264）で送る比較手法（パケットロスの実験用）。

分割推論で中間特徴を圧縮する定番のやり方（特徴マップのチャネルをタイル状に並べて 1 枚の画像にし、動画コーデックで符号化する。
例: H. Choi and I. V. Bajić, ICASSP 2018 / MPEG の Feature Coding for Machines）を、パケットロスのある通信路で評価する。
符号化・復号は PyAV に同梱の libx264 と ffmpeg の h264 復号器を使い、ここで書いているのは次のつなぎの部分だけ:

1. タイル化: 特徴 [C, H, W] をチャネルごとのタイル（cols = ceil(√C) 列）に並べて、グレー画像（yuv420p の Y。U/V は 128 固定）にする。
   値は GoP 先頭のフレームの 0.5〜99.5 パーセンタイル [lo, hi] を 0〜255 に線形に写す（GoP 内は同じ範囲。範囲外はクリップ）。
   lo / hi は GoP ごとに 8 バイトの付加情報として送る扱いにする（:data:`RANGE_BYTES`）
2. 符号化: libx264（B フレームなし・GoP 長 = keyint・QP 固定・``slice-max-size`` で 1 スライスが 1 パケットに収まるようにする）
3. パケット化とロス: 出力のビット列を NAL ユニットに分け、スライスの NAL 1 つを 1 パケット（RTP ヘッダ :data:`RTP_HEADER_BYTES` を足す）とする。
   SPS / PPS（ストリームの設定）は落ちない前提（別経路で確実に送る）で送信量だけに足す。SEI（エンコーダの情報）は送らない
4. 復号: 届いたスライスだけを復号器に渡す。欠けたスライスは ffmpeg の error concealment（周りや前のフレームから推定）で補われる。
   フレームのスライスが全て落ちたなどで復号器が何も出さなかったフレームは、直前に出たフレームで補う（hold）

使い方::

    codec = H264FeatureCodec(qp=27, gop=30, mtu=1400)
    clip = codec.encode(feats)                  # feats: [T, C, H, W]（ロスによらないので 1 回だけ）
    lost = [loss.drop(n) for n in clip.num_packets]   # フレームごとのスライスのロス（True = ロス）
    recon = codec.decode(clip, lost)            # [T, C, H, W]
"""

from __future__ import annotations

import fractions
import math
from dataclasses import dataclass

import numpy as np
import torch

from .packet import PacketLayout

#: 1 パケット（= 1 スライス）に付く RTP ヘッダのバイト数
RTP_HEADER_BYTES = 12
#: GoP ごとに送る値の範囲 lo / hi（float32 × 2）のバイト数
RANGE_BYTES = 8
#: 値の範囲を決めるパーセンタイル（下側・上側）
RANGE_QUANTILES = (0.005, 0.995)
#: H.264 の NAL ユニットの種類
NAL_SLICE, NAL_IDR, NAL_SEI, NAL_SPS, NAL_PPS = 1, 5, 6, 7, 8
#: 範囲の計算に使う要素数の上限（torch.quantile の制限と速度のため間引く）
_QUANTILE_MAX = 1 << 20


def _import_av():
    try:
        import av
    except ImportError as e:  # pragma: no cover - 環境による
        raise ImportError("H.264 の方式には PyAV が必要です: pip install -e '.[video]'（または pip install av）") from e
    import av.logging

    # 欠けたスライスを復号するたびに ffmpeg がエラーのログを大量に出すので、致命的なもの以外は出さない
    av.logging.set_level(av.logging.PANIC)
    return av


def tile_shape(channels: int) -> tuple[int, int]:
    """チャネル数 C を並べるタイルの (行数, 列数)。列数は ceil(√C)。"""
    cols = math.ceil(math.sqrt(channels))
    return math.ceil(channels / cols), cols


def value_range(f: torch.Tensor) -> tuple[float, float]:
    """特徴 f の値の範囲 [lo, hi]（:data:`RANGE_QUANTILES` のパーセンタイル。幅 0 を避ける）。"""
    a = f.detach().flatten().float()
    if a.numel() > _QUANTILE_MAX:
        a = a[:: a.numel() // _QUANTILE_MAX + 1]
    lo, hi = (float(v) for v in torch.quantile(a, torch.tensor(RANGE_QUANTILES)))
    return lo, max(hi, lo + 1e-8)


def to_image(f: torch.Tensor, lo: float, hi: float) -> np.ndarray:
    """特徴 [C, H, W] を 8 bit のグレー画像 [rows·H, cols·W]（偶数に切り上げ）にする。空いたタイルは 128。"""
    C, H, W = f.shape
    rows, cols = tile_shape(C)
    v = ((f.float().clamp(lo, hi) - lo) / (hi - lo) * 255.0).round().to(torch.uint8)
    pad = torch.full((rows * cols - C, H, W), 128, dtype=torch.uint8)
    tiles = torch.cat([v, pad]).view(rows, cols, H, W).permute(0, 2, 1, 3).reshape(rows * H, cols * W)
    img = np.full((rows * H + (rows * H) % 2, cols * W + (cols * W) % 2), 128, dtype=np.uint8)
    img[: rows * H, : cols * W] = tiles.numpy()
    return img


def from_image(img: np.ndarray, shape: tuple[int, int, int], lo: float, hi: float) -> torch.Tensor:
    """:func:`to_image` の逆。グレー画像から特徴 [C, H, W] に戻す。"""
    C, H, W = shape
    rows, cols = tile_shape(C)
    t = torch.from_numpy(np.ascontiguousarray(img[: rows * H, : cols * W])).float()
    t = t.view(rows, H, cols, W).permute(0, 2, 1, 3).reshape(rows * cols, H, W)[:C]
    return t / 255.0 * (hi - lo) + lo


def split_nal_units(data: bytes) -> list[bytes]:
    """Annex B のビット列を NAL ユニット（開始コード込み）に分ける。"""
    starts = []
    i = data.find(b"\x00\x00\x01")
    while i >= 0:
        starts.append(i - 1 if i > 0 and data[i - 1] == 0 else i)  # 4 バイトの開始コード 00 00 00 01
        i = data.find(b"\x00\x00\x01", i + 3)
    return [data[s : (starts[k + 1] if k + 1 < len(starts) else len(data))] for k, s in enumerate(starts)]


def _start_code_len(nal: bytes) -> int:
    """NAL ユニットの先頭の開始コードのバイト数（3 か 4）。"""
    return 4 if nal[2] == 0 else 3


def nal_type(nal: bytes) -> int:
    """NAL ユニット（開始コード込み）の種類。"""
    return nal[_start_code_len(nal)] & 0x1F


@dataclass
class H264Frame:
    """1 フレームの送信内容。"""

    #: スライスの NAL ユニット（1 つ = 1 パケット）
    slices: list[bytes]
    #: 落ちない前提で送る NAL ユニット（GoP 先頭の SPS / PPS）
    headers: list[bytes]
    #: 送信量の計算用のパケット分割（packet_bytes = スライス + RTP ヘッダ。付加情報は bytes にだけ足す）
    layout: PacketLayout
    #: 値の範囲（この GoP の lo, hi）
    lo: float
    hi: float


@dataclass
class H264Clip:
    """1 クリップを H.264 で符号化した結果（ロスによらないので、全ての損失条件で使い回す）。"""

    frames: list[H264Frame]
    #: 特徴 1 枚の形 (C, H, W)
    shape: tuple[int, int, int]
    #: 画像の大きさ (高さ, 幅)
    image_size: tuple[int, int]

    @property
    def num_packets(self) -> list[int]:
        return [f.layout.num_packets for f in self.frames]


class H264FeatureCodec:
    """中間特徴の H.264 符号化器・復号器（モジュールの説明を参照）。

    Args:
        qp: 量子化パラメータ（0〜51。小さいほど高画質で送信量が多い）。
        gop: GoP 長（IDR フレームの間隔）。
        mtu: パケットの大きさの上限 [バイト]（RTP ヘッダ込み）。スライスは mtu − RTP ヘッダ以下になる。
        preset: x264 のプリセット。
    """

    def __init__(self, qp: int, gop: int = 30, mtu: int = 1400, preset: str = "medium"):
        if not 0 <= qp <= 51:
            raise ValueError(f"qp は 0〜51 にしてください: {qp}")
        if gop < 1:
            raise ValueError(f"gop は 1 以上にしてください: {gop}")
        self.qp = qp
        self.gop = gop
        self.mtu = mtu
        self.preset = preset

    # ------------------------------------------------------------------ 符号化
    def _encoder(self, width: int, height: int):
        av = _import_av()
        cc = av.CodecContext.create("libx264", "w")
        cc.width, cc.height = width, height
        cc.pix_fmt = "yuv420p"
        cc.time_base = fractions.Fraction(1, 30)
        cc.thread_count = 1  # スライスの切り方と結果を決定的にする
        params = f"slice-max-size={self.mtu - RTP_HEADER_BYTES}:repeat-headers=1:sliced-threads=0"
        cc.options = {
            "qp": str(self.qp),
            "g": str(self.gop),
            "keyint_min": str(self.gop),
            "bf": "0",
            "sc_threshold": "0",  # シーンチェンジで I フレームを挟まない（GoP を固定する）
            "preset": self.preset,
            "tune": "zerolatency",
            "x264-params": params,
        }
        cc.open()
        return cc

    def encode(self, feats: torch.Tensor) -> H264Clip:
        """特徴 [T, C, H, W] を符号化する。"""
        av = _import_av()
        T = feats.shape[0]
        shape = tuple(feats.shape[1:])
        ranges = []
        for t in range(T):
            ranges.append(value_range(feats[t]) if t % self.gop == 0 else ranges[-1])
        images = [to_image(feats[t], *ranges[t]) for t in range(T)]
        h, w = images[0].shape
        cc = self._encoder(w, h)
        uv = np.full((h // 2, w // 2), 128, dtype=np.uint8)
        packets: list[list[bytes]] = []
        for t, img in enumerate(images):
            vf = av.VideoFrame(w, h, "yuv420p")
            for plane, arr in zip(vf.planes, (img, uv, uv)):
                _write_plane(plane, arr)
            vf.pts = t
            packets.extend(_by_pts(cc.encode(vf)))
        packets.extend(_by_pts(cc.encode(None)))
        if len(packets) != T:
            raise RuntimeError(f"H.264 の出力が {len(packets)} フレームでした（入力 {T} フレーム）")

        frames = []
        for t, data in enumerate(packets):
            nals = split_nal_units(data)
            slices = [n for n in nals if nal_type(n) in (NAL_SLICE, NAL_IDR)]
            headers = [n for n in nals if nal_type(n) in (NAL_SPS, NAL_PPS)]
            # RTP では Annex B の開始コード（00 00 01 / 00 00 00 01）は送らないので引く
            sizes = torch.tensor([len(s) - _start_code_len(s) + RTP_HEADER_BYTES for s in slices], dtype=torch.int64)
            extra = sum(len(n) - _start_code_len(n) + RTP_HEADER_BYTES for n in headers) + (RANGE_BYTES if t % self.gop == 0 else 0)
            layout = PacketLayout(
                assign=torch.empty(0, dtype=torch.int64),
                num_packets=len(slices),
                bytes=int(sizes.sum()) + extra,
                max_bytes=int(sizes.max()) if len(slices) else 0,
                packet_bytes=sizes,
            )
            frames.append(H264Frame(slices, headers, layout, *ranges[t]))
        return H264Clip(frames, shape, (h, w))

    # ------------------------------------------------------------------ 復号
    def decode(self, clip: H264Clip, lost: list[np.ndarray | None]) -> torch.Tensor:
        """届いたスライスだけを復号して特徴 [T, C, H, W] に戻す（:func:`decode_h264`）。"""
        return decode_h264(clip, lost)


def decode_h264(clip: H264Clip, lost: list[np.ndarray | None]) -> torch.Tensor:
    """届いたスライスだけを復号して特徴 [T, C, H, W] に戻す（復号には QP などの設定は要らない）。

    Args:
        clip: :meth:`H264FeatureCodec.encode` の結果。
        lost: フレームごとのスライスのロス（長さ = そのフレームのスライス数の bool。True = ロス）。None なら全て届いた。
    """
    av = _import_av()
    dc = av.CodecContext.create("h264", "r")
    dc.thread_count = 1  # error concealment の結果を決定的にする
    T = len(clip.frames)
    h, w = clip.image_size
    out: dict[int, np.ndarray] = {}
    for t, (frame, lt) in enumerate(zip(clip.frames, lost)):
        kept = frame.slices if lt is None else [s for s, x in zip(frame.slices, lt) if not x]
        if not kept:
            continue  # スライスが全て落ちた: 復号器には何も渡さない（hold で補う）
        pkt = av.Packet(b"".join(frame.headers + kept))
        pkt.pts = t
        out.update(_decoded(dc, pkt, h, w))
    out.update(_decoded(dc, None, h, w))

    recon = torch.empty((T, *clip.shape))
    prev = None  # 直前のフレームの復元した特徴
    for t, frame in enumerate(clip.frames):
        img = out.get(t)
        if img is not None:
            recon[t] = from_image(img, clip.shape, frame.lo, frame.hi)
        elif prev is not None:
            # 復号器が出さなかったフレーム: 直前のフレームの特徴で補う（前の GoP のフレームでも、その GoP の範囲で戻した値を使う）
            recon[t] = prev
        else:
            # 最初のフレームから出なかった: 画像の値 128（値の範囲の中央）で埋める
            recon[t] = from_image(np.full((h, w), 128, dtype=np.uint8), clip.shape, frame.lo, frame.hi)
        prev = recon[t]
    return recon


def _write_plane(plane, arr: np.ndarray) -> None:
    """VideoFrame の 1 面に画像を書く（行の幅 line_size が画像の幅より大きい場合に対応）。"""
    h, w = arr.shape
    buf = np.frombuffer(plane, dtype=np.uint8).reshape(-1, plane.line_size)
    buf[:h, :w] = arr


def _by_pts(packets) -> list[bytes]:
    return [bytes(p) for p in sorted(packets, key=lambda p: p.pts)]


def _decoded(dc, pkt, h: int, w: int) -> dict[int, np.ndarray]:
    """復号器にパケットを渡し、出てきたフレームの Y 面を {pts: 画像} で返す（壊れたビット列で例外が出たら何も出さない）。"""
    try:
        frames = dc.decode(pkt)
    except Exception:  # 欠けたスライスで復号器がエラーを出すことがある: そのフレームは hold で補う
        return {}
    res = {}
    for f in frames:
        y = f.planes[0]
        img = np.frombuffer(y, dtype=np.uint8).reshape(-1, y.line_size)[:h, :w].copy()
        res[int(f.pts)] = img
    return res
