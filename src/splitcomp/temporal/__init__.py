"""動画の中間特徴の時系列符号化（Delta coding / DPCM / dead-zone 量子化）とパケットロスのシミュレーション。

参考: H. Shiba et al., "Delta Coding With Dead-Zone Quantization for Bandwidth-Efficient
Split Computing on Video Streams," IEEE Access, vol. 14, 2026.

- :mod:`.quantize` : P99 範囲の対称量子化 / dead-zone 量子化、エントロピー
- :mod:`.coding`   : TemporalEncoder（端末）/ TemporalDecoder（クラウド）: FD / DwD / DPCM（多系列・NACK による参照フレーム選択 RDC）
- :mod:`.nack`     : RDC でクラウドが NACK を返す条件（NACK ポリシー。少しのロスを許容する条件など）
- :mod:`.packet`   : パケット分割（固定長 / パケットごとの適応算術符号。要素の並べ替え shuffle も）、FEC（パケット単位の消失訂正）と損失モデル（Bernoulli / Gilbert-Elliott / フレーム単位）
- :mod:`.restore`  : ロスで欠けた特徴をクラウド側で補う、モデル共通のロス補修 net（D+DZ+R）
- :mod:`.videocodec` : 比較手法 H264（中間特徴をタイル状に並べて H.264 で送る。PyAV が必要なので、ここでは import しない）
"""

from .coding import EncodedFrame, TemporalDecoder, TemporalEncoder
from .nack import NACK_POLICIES, FrameReport, NackPolicy, RdoParams, build_nack_policy, estimate_damage, load_rdo_calibration
from .packet import (
    AC_HEADER_BYTES,
    AC_TAIL_BYTES,
    HEADER_BYTES,
    BernoulliLoss,
    FrameLoss,
    GilbertElliottLoss,
    LossModel,
    PacketLayout,
    adaptive_code_bits,
    build_loss_model,
    elements_per_packet,
    entropy_layout,
    fec_parity,
    fec_recover,
    frame_bytes,
    num_packets,
    packet_assignment,
    packetize,
    received_mask,
    register_loss_model,
    shuffle_permutation,
)
from .quantize import clip_range, deadzone_quantize, dequantize, entropy_bits, p99_range, quantize, symmetric_quantize
from .restore import LossRestorer, load_restorer, save_restorer

__all__ = [
    "TemporalEncoder",
    "TemporalDecoder",
    "EncodedFrame",
    "NACK_POLICIES",
    "FrameReport",
    "NackPolicy",
    "RdoParams",
    "build_nack_policy",
    "estimate_damage",
    "load_rdo_calibration",
    "LossModel",
    "BernoulliLoss",
    "GilbertElliottLoss",
    "FrameLoss",
    "build_loss_model",
    "register_loss_model",
    "HEADER_BYTES",
    "AC_HEADER_BYTES",
    "AC_TAIL_BYTES",
    "PacketLayout",
    "entropy_layout",
    "adaptive_code_bits",
    "fec_parity",
    "fec_recover",
    "elements_per_packet",
    "num_packets",
    "packet_assignment",
    "packetize",
    "frame_bytes",
    "received_mask",
    "shuffle_permutation",
    "quantize",
    "symmetric_quantize",
    "deadzone_quantize",
    "dequantize",
    "p99_range",
    "clip_range",
    "entropy_bits",
    "LossRestorer",
    "load_restorer",
    "save_restorer",
]
