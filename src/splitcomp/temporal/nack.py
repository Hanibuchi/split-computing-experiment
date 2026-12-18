"""RDC で、クラウドが NACK（「フレーム t が壊れた」）を返すかどうかを決める条件（NACK ポリシー）。

RDC（:mod:`.coding`）は、クラウドが壊れたフレームの番号を NACK で返し、端末がクラウド側で壊れていないフレームを参照して
符号化し直す方式。元の RDC（ポリシー ``any``）は「パケットが 1 つでも落ちたフレーム」を NACK する。1 フレームが多くの
パケットに分かれる分割点（ResNet50 layer1 は P フレームで約 60、I フレームで約 160 パケット）では、損失率が数 % でも
ほぼ全フレームが NACK され、GoP 先頭の I フレームまで壊れて参照できるフレームが無くなり、P フレームの代わりに I フレームを
送り続ける（送信量が数倍になる）。そこで、少しのロスは許容する（NACK しない）条件を選べるようにする。

NACK しなかったフレームは、届かなかった要素を concealment（hold など）で補ったまま、端末からは「無事」とみなされて
参照され続ける（小さなずれを許容する）。NACK したフレームと、それを参照するフレームは壊れたとみなされる（:meth:`TemporalEncoder.is_broken`）。

クラウドが判断に使えるのは、そのフレームについて分かること（:class:`FrameReport`）だけ:
データパケットの数と落ちた数（シーケンス番号から分かる）、落ちた要素の割合、フレームの種類と参照先（ヘッダ）、
届いた値から推定した誤差の大きさ。

ポリシー（設定 ``nack``。``threshold`` の意味と既定値はポリシーごと）:

    any      : 1 パケットでも落ちたら NACK（元の RDC）
    keep_i   : I フレームは必ず許容する。P フレームは 1 パケットでも落ちたら NACK。GoP 先頭の I フレームが常に参照先として残るので、
               参照先が無くなって I フレームを送り直すことがなくなる
    count    : 落ちたパケット数が threshold（既定 1）を超えたら NACK
    frame    : そのフレームで落ちた要素の割合が threshold（既定 0.02）を超えたら NACK。許容するパケット数がパケット数に比例する
    chain    : 参照の連鎖に沿って足した欠損率 D(t) = D(参照先) + 欠損率(t)（I フレームは D = 欠損率）が threshold（既定 0.05）を
               超えたら NACK。許容したずれが GoP の中で積み重なりすぎるのを防ぐ
    estimate : 最初の window フレーム（既定 3）でパケット損失率 p̂ を推定する（その間は keep_i と同じ）。以降は、k パケットの
               フレームが無傷で届く確率 (1 − p̂)^k が threshold（既定 0.5）未満なら、NACK して参照し直しても無傷のフレームは
               ほとんど得られないので許容する。threshold 以上なら 1 パケットでも落ちたら NACK
    excess   : estimate と同じく p̂ を推定し、落ちたパケット数が二項分布の上側 k·p̂ + z·√(k·p̂(1 − p̂))（z = threshold、既定 2）を
               超えたら NACK。平均的なロスは許容し、バーストなど想定より多いロスだけ NACK する
    damage   : 欠けた量ではなく、欠けたことによる特徴の誤差で判断する。フレームの推定誤差 e(t)（:func:`estimate_damage`。
               P フレームは 欠損率 × mean(届いた差分²) / mean(参照先の f̂²)、I フレームは 欠損率 × mean(届いた (値 − 直前の f̂)²) /
               mean(届いた値²)）を参照の連鎖に沿って足し、threshold（既定 0.01）を超えたら NACK。concealment が hold（欠けた要素を
               参照先・直前の f̂ で補う）である前提の推定なので、hold 以外や restorer とは組み合わせない
    quantile : ロス率に追従するしきい値。それまでに受けた全パケットから損失率 p̂ を推定し続け（window の既定は None で累積）、
               k パケットのフレームで落ちた数が二項分布 Bin(k, p̂) の q 分位点（q = threshold、既定 0.5）を超えたら NACK する。
               ロス率が低い（k·p̂ ≪ 1）と分位点は 0 になり、1 パケットでも落ちたら NACK（元の RDC と同じ）。ロス率が高いと
               分位点が上がり、そのロス率で普通に起きる程度のロスは許容して、普通より多く落ちたフレームだけを NACK する。
               q は「どこまでを普通とみなすか」の割合で、ロス率によらない。落ちた数が本当に Bin(k, p̂) に従うなら、
               NACK されるフレームの割合は高々 1 − q（離散分布なので、ロス率が低いとそれよりずっと少ない）。
               frame の固定しきい値（5% など）と違い、ロス率が変わっても効き方が大きくは変わらない
    rdo      : NACK したときの「精度の得」と「送信量の損」を、BD-rate の交換レートで比べて決める（RD 最適化。:class:`Rdo`）。
               使う値はモデル（分割点）× ビット数ごとにオフラインで測った校正値（:class:`RdoParams`。scripts/nack_calibrate.py）
               と、そのクリップで推定し続けるパケット損失率 p̂。しきい値をロス率ごとに調整する必要が無い。
               threshold は交換レート μ に掛ける倍率（既定 1.0。1 からずらすのは感度の確認用）

any 以外のポリシーは、参照先をたどると NACK 済みのフレームがある（= 端末はそのフレームを壊れたと推論できる）フレームには
NACK を送らない（重複した NACK を省く）。any は元の RDC と結果を一致させるため、落ちたフレームすべてに NACK を送る。

推定の窓 window を None にすると、最初のフレームだけ keep_i と同じ扱いにして、以降はそれまでの全フレームから p̂ を推定し続ける。
quantile は最初のフレームだけ keep_i と同じ扱いにし、p̂ = 0 の間は分位点 0（1 パケットでも落ちたら NACK）のまま使う
（ロスがまだ無いなら、参照し直すための無事なフレームが十分あるので、元の RDC と同じ扱いで困らない）。
estimate / excess は、推定に使ったパケットが 1 つも落ちていない（p̂ = 0）間は keep_i と同じ扱いにする（p̂ = 0 のままだと
どちらも「1 パケットでも落ちたら NACK」になり、I フレームまで NACK して元の RDC の問題に戻るため）。
また、estimate / excess は許容したずれの累積に上限が無い（許容すると決めたフレームは、どれだけ欠けていても許容する）。
"""

from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .quantize import dequantize

NACK_POLICIES = ("any", "keep_i", "count", "frame", "chain", "estimate", "excess", "damage", "quantile", "rdo")
#: ポリシーごとの threshold の既定値（threshold を使わないポリシーは None）
DEFAULT_THRESHOLDS: dict[str, float | None] = {
    "any": None,
    "keep_i": None,
    "count": 1,
    "frame": 0.02,
    "chain": 0.05,
    "estimate": 0.5,
    "excess": 2.0,
    "damage": 0.01,
    "quantile": 0.5,
    "rdo": 1.0,
}
#: p̂ を推定するポリシー（window を使う）
ESTIMATING = ("estimate", "excess", "quantile")
#: window を指定しないときの既定（quantile はクリップの先頭から累積で推定し続ける）
DEFAULT_WINDOWS: dict[str, int | None] = {"estimate": 3, "excess": 3, "quantile": None}


@dataclass
class FrameReport:
    """クラウドが 1 フレームを受け取ったときに分かること。"""

    #: フレーム番号（クリップの先頭が 0）
    t: int
    #: "I" または "P"
    kind: str
    #: 参照先のフレーム番号（I フレームは None）
    ref: int | None
    #: データパケットの数（FEC のパリティは含まない）
    num_packets: int
    #: 落ちたデータパケットの数（FEC で復元できた分は含まない）
    num_lost: int
    #: 届かなかった要素の割合（0〜1）
    lost_frac: float = 0.0
    #: 届いた値から推定した、欠けたことによる特徴の相対誤差（damage ポリシーだけが使う。ロスが無ければ 0）
    damage: float = 0.0


def estimate_damage(frame, received: torch.Tensor, ref_hat: torch.Tensor | None) -> float:
    """届いた値から、欠けた要素を補ったことによる特徴の相対誤差を推定する（damage ポリシー用。クラウドだけで計算できる）。

    欠けた要素の誤差は、届いた要素の誤差と同じ分布だとみなす:
        P フレーム: 補う値は参照先の f̂（差分 0）なので、誤差 = 差分。e = 欠損率 × mean(届いた差分²) / mean(参照先の f̂²)
        I フレーム: 補う値は直前の f̂（無ければ 0）なので、誤差 = 値 − 直前の f̂。e = 欠損率 × mean(届いた誤差²) / mean(届いた値²)

    Args:
        frame: 受け取ったフレーム（:class:`~splitcomp.temporal.coding.EncodedFrame`）。
        received: 要素ごとの「届いた」マスク（frame.idx と同じ並び）。
        ref_hat: P フレームなら参照先の f̂、I フレームなら直前の f̂（無ければ None）。
    """
    received = received.reshape(-1)
    lost_frac = 1.0 - received.float().mean().item()
    if lost_frac == 0:
        return 0.0
    if not received.any():
        return math.inf  # 何も届いていないので推定できない。壊れたとみなす
    value = dequantize(frame.idx, frame.q).reshape(-1).float()
    ref = ref_hat.reshape(-1).float() if ref_hat is not None else torch.zeros_like(value)
    if frame.kind == "P":
        err, norm = value[received], ref.pow(2).mean().item()
    else:
        err, norm = (value - ref)[received], value[received].pow(2).mean().item()
    if norm == 0:
        return math.inf if err.abs().max() > 0 else 0.0
    return lost_frac * err.pow(2).mean().item() / norm


class NackPolicy:
    """NACK ポリシーの基底クラス。1 クリップ（1 本のストリーム）ごとに作る。:meth:`should_nack` をフレームの順に呼ぶ。"""

    name = "any"
    #: 参照先をたどると NACK 済みのフレームがあるフレームには NACK を送らない（any 以外）
    skip_implied = True
    #: :attr:`FrameReport.damage` を使うか（使わないなら呼び出し側は計算しなくてよい）
    needs_damage = False

    def __init__(self, threshold: float | None = None):
        self.threshold = threshold
        self.refs: dict[int, int | None] = {}
        self.nacked: set[int] = set()

    def is_broken(self, t: int | None) -> bool:
        """フレーム t、またはその参照先をたどった先が NACK 済みか。"""
        while t is not None:
            if t in self.nacked:
                return True
            t = self.refs.get(t)
        return False

    def should_nack(self, r: FrameReport) -> bool:
        """フレーム r の NACK を返すか。返すときは内部の NACK 済みの集合にも入れる。"""
        self.refs[r.t] = r.ref
        self.observe(r)
        if self.skip_implied and self.is_broken(r.ref):
            return False  # 端末は参照先の NACK から壊れたと推論できる
        nack = self.decide(r)
        if nack:
            self.nacked.add(r.t)
        return nack

    def observe(self, r: FrameReport) -> None:
        """判断の前に呼ぶ（損失率の推定など、状態の更新用）。"""

    def decide(self, r: FrameReport) -> bool:
        return r.num_lost > 0


class AnyLoss(NackPolicy):
    """1 パケットでも落ちたら NACK（元の RDC）。参照先が NACK 済みでも NACK を送る。"""

    name = "any"
    skip_implied = False


class KeepIntra(NackPolicy):
    """I フレームは許容し、P フレームは 1 パケットでも落ちたら NACK。"""

    name = "keep_i"

    def decide(self, r: FrameReport) -> bool:
        return r.kind != "I" and r.num_lost > 0


class LostCount(NackPolicy):
    """落ちたパケット数が threshold を超えたら NACK。"""

    name = "count"

    def decide(self, r: FrameReport) -> bool:
        return r.num_lost > self.threshold


class LostFraction(NackPolicy):
    """そのフレームで落ちた要素の割合が threshold を超えたら NACK。"""

    name = "frame"

    def decide(self, r: FrameReport) -> bool:
        return r.lost_frac > self.threshold


class ChainLoss(NackPolicy):
    """参照の連鎖に沿って足した量（既定は欠損率）が threshold を超えたら NACK。"""

    name = "chain"

    def __init__(self, threshold: float | None = None):
        super().__init__(threshold)
        #: フレーム番号 → 参照の連鎖に沿って足した量
        self.level: dict[int, float] = {}

    def amount(self, r: FrameReport) -> float:
        return r.lost_frac

    def decide(self, r: FrameReport) -> bool:
        base = self.level.get(r.ref, 0.0) if r.ref is not None else 0.0
        self.level[r.t] = base + self.amount(r)
        return self.level[r.t] > self.threshold


class Damage(ChainLoss):
    """推定した特徴の相対誤差を参照の連鎖に沿って足し、threshold を超えたら NACK。"""

    name = "damage"
    needs_damage = True

    def amount(self, r: FrameReport) -> float:
        return r.damage


class _Estimating(NackPolicy):
    """パケット損失率 p̂ を最初の window フレーム（None なら全フレーム）から推定するポリシーの基底。推定中は keep_i と同じ。"""

    def __init__(self, threshold: float | None = None, window: int | None = 3):
        super().__init__(threshold)
        self.window = window
        self.sent = 0
        self.lost = 0

    @property
    def p_hat(self) -> float:
        return self.lost / self.sent if self.sent else 0.0

    def warming_up(self, r: FrameReport) -> bool:
        return r.t < (self.window if self.window is not None else 1)

    def should_nack(self, r: FrameReport) -> bool:
        nack = super().should_nack(r)
        # 判断した後で、推定に使うフレーム（固定の窓なら最初の window フレーム、None なら全フレーム）を足す
        if self.window is None or r.t < self.window:
            self.sent += r.num_packets
            self.lost += r.num_lost
        return nack

    def decide(self, r: FrameReport) -> bool:
        if self.warming_up(r) or self.p_hat == 0:  # 推定中と、まだロスを観測していない間は keep_i と同じ
            return r.kind != "I" and r.num_lost > 0
        return self.decide_estimated(r, self.p_hat)

    def decide_estimated(self, r: FrameReport, p: float) -> bool:
        raise NotImplementedError


class Estimate(_Estimating):
    """無傷で届く確率 (1 − p̂)^k が threshold 未満なら許容し、それ以外は 1 パケットでも落ちたら NACK。"""

    name = "estimate"

    def decide_estimated(self, r: FrameReport, p: float) -> bool:
        return r.num_lost > 0 and (1 - p) ** r.num_packets >= self.threshold


class Excess(_Estimating):
    """落ちたパケット数が二項分布の上側 k·p̂ + z·√(k·p̂(1 − p̂))（z = threshold）を超えたら NACK。"""

    name = "excess"

    def decide_estimated(self, r: FrameReport, p: float) -> bool:
        k = r.num_packets
        return r.num_lost > k * p + self.threshold * math.sqrt(k * p * (1 - p))


def binomial_quantile(k: int, p: float, q: float) -> int:
    """二項分布 Bin(k, p) の q 分位点（P(X ≤ m) ≥ q となる最小の m）。"""
    if p <= 0:
        return 0
    if p >= 1:
        return k
    # k が大きいと (1 − p)^k が 0 に潰れるので、確率は対数で持つ
    log_pmf = k * math.log1p(-p)  # log P(X = 0)
    log_ratio = math.log(p) - math.log1p(-p)
    cdf, m = math.exp(log_pmf), 0
    while cdf < q - 1e-12 and m < k:
        log_pmf += math.log((k - m) / (m + 1)) + log_ratio  # P(X = m + 1) = P(X = m) · (k − m)/(m + 1) · p/(1 − p)
        m += 1
        cdf += math.exp(log_pmf)
    return m


class Quantile(_Estimating):
    """落ちたパケット数が Bin(k, p̂) の q 分位点（q = threshold）を超えたら NACK。p̂ = 0 なら 1 パケットでも落ちたら NACK。"""

    name = "quantile"

    def decide(self, r: FrameReport) -> bool:
        if self.warming_up(r):  # 推定に使える履歴が無い間は keep_i と同じ
            return r.kind != "I" and r.num_lost > 0
        return r.num_lost > binomial_quantile(r.num_packets, self.p_hat, self.threshold)


@dataclass
class RdoParams:
    """rdo ポリシーの校正値（モデル（分割点）× ビット数ごと。scripts/nack_calibrate.py が測って JSON に書く）。

    記号（docs/experiments.md の「RDC+RDO」と同じ）:
        e   : 端末とクラウドの復元値のずれの相対誤差 ||f̂ᶜ − f̂ᴱ||² / ||f̂ᴱ||²。hold では参照の連鎖に沿って足されていく
        ℓ   : フレームで届かなかった要素の割合
        δ(e): ずれ e を持つフレームの一致率の低下（ロスなしの量子化だけのときとの差）
        ρ(g): 参照の距離 g の P フレームの送信量 / I フレームの送信量
        μ   : BD-rate の交換レート d ln R / dA（ロスなしの R–A 曲線の、そのビット数での傾き）
    """

    #: δ(e) の折れ線の点（e は昇順、drop は単調非減少。点の間は線形補間、範囲外は端の値）
    damage_e: list[float]
    damage_drop: list[float]
    #: 欠けの割合 ℓ あたりの相対誤差 e。e ≈ c·ℓ。I フレームは、直前の f̂ が無い（クリップ先頭。欠けは 0 で埋まる）ときの c_intra と、
    #: 直前の f̂ で補えるとき（強制 I フレーム・2 つ目以降の GoP の先頭）の c_intra_hold を分ける
    c_intra: float
    c_inter: float
    c_intra_hold: float
    #: ρ(g) の折れ線の点（g は昇順。点の間は線形補間、範囲外は端の値）
    rho_gap: list[int]
    rho: list[float]
    #: 交換レート μ = d ln R / dA
    mu: float
    #: 校正したときのビット数の一覧と GoP 長（μ は隣のビット数との差分なので、評価の bits と同じか確かめる用）
    bits: list[int] | None = None
    gop: int | None = None

    def drop(self, e):
        """δ(e): 相対誤差 e のフレームの一致率の低下（e は数か numpy 配列）。"""
        return np.interp(e, self.damage_e, self.damage_drop)

    def rate(self, gap: int) -> float:
        """ρ(g): 参照の距離 g の P フレームの送信量（I フレームの送信量を 1 とする）。"""
        return float(np.interp(gap, self.rho_gap, self.rho))


def load_rdo_calibration(path: str | Path) -> dict[str, dict[int, RdoParams]]:
    """scripts/nack_calibrate.py が書いた校正の JSON を読み、{target 名（モデル名/分割点）: {ビット数: RdoParams}} を返す。

    path がフォルダなら、その中の JSON（target ごとに 1 つ）を全て読んでまとめる。
    """
    path = Path(path)
    files = sorted(path.glob("*.json")) if path.is_dir() else [path]
    fields = {f.name for f in dataclasses.fields(RdoParams)}
    out: dict[str, dict[int, RdoParams]] = {}
    for f in files:
        raw = json.loads(f.read_text(encoding="utf-8"))
        for target, per_bits in raw["targets"].items():
            if target in out:
                raise ValueError(f"{path} に {target} の校正値が 2 つあります（{f.name} と、それより前に読んだファイル）")
            out[target] = {int(b): RdoParams(**{k: v for k, v in p.items() if k in fields}) for b, p in per_bits.items()}
    return out


class Rdo(NackPolicy):
    """NACK したときの精度の得と送信量の損を、BD-rate の交換レート μ で比べて決める（RD 最適化）。

    BD-rate は同じ一致率を得るのに要る ln R の差なので、各ビット数の点で J = ln R − μ·A を小さくすれば BD-rate が良くなる
    （動画符号化の RDO で λ を QP から決めるのと同じ考え方）。フレーム t の NACK で J が下がる（ΔlnR < μ·ΔA）なら NACK する。
    クリップ 1 本の送信量を T·R̄（R̄ は 1 フレームの平均送信量）とすると、両辺の T が消えて次の比較になる:

        NACK ⇔ μ · Σ_s [δ(e_s^許容) − δ(e_s^NACK)] > ΔR / R̄

    精度の得（左辺）: NACK が端末に届く t + d から GoP の終わりまでの H フレームが、壊れていない参照に切り替わる。
        許容したときのずれ: e_t（参照の連鎖に沿って足した相対誤差）に、これから届くフレームの欠けの期待値 c_P·p̂ が毎フレーム足される。
        NACK したときのずれ: 参照し直す先のずれから始まる（無事な最新のフレーム s のずれ e_s か、I フレームにするなら 0）。
    送信量の損（右辺。I フレームの送信量を 1 とした単位）:
        無事なフレームが残っているとき: 参照の距離が延びた分 ρ(t + d − s) − ρ(1)
        残っていないとき（I フレームにする）: (1 − ρ(1)) / (1 − π_I)。π_I は、送り直した I フレームもまた欠けて NACK される確率
        （p̂ の二項分布から、π_I = f(π_I) を二分法で解いて求める）。ロス率が高いほど π_I が 1 に近づいて損が膨らみ、I フレームを送り直し続ける失敗を防ぐ
    R̄ = (1 + (K − 1)·ρ(1)) / K（ロスなしの GoP の平均）。

    p̂ はそのクリップで受けた全パケット（判断するフレームも含む）から推定し続ける。
    参照の距離は 1（streams = 1）、参照先が無いときは I フレームにする（rdc_fallback = "intra"）前提。
    """

    name = "rdo"

    def __init__(self, threshold: float | None = None, params: RdoParams | None = None, gop: int = 30, delay: int = 1):
        super().__init__(threshold)
        if params is None:
            raise ValueError("rdo には校正値（RdoParams。scripts/nack_calibrate.py）が要ります")
        self.params = params
        self.gop = gop
        self.delay = delay
        self.mu = params.mu * (1.0 if threshold is None else threshold)
        self.mean_rate = (1 + (gop - 1) * params.rate(1)) / gop
        #: フレーム番号 → 参照の連鎖に沿って足した相対誤差 e
        self.level: dict[int, float] = {}
        self.sent = 0
        self.lost = 0
        #: 直近の I フレームのパケット数（送り直す I フレームのパケット数の見込み）
        self.intra_packets: int | None = None

    @property
    def p_hat(self) -> float:
        return self.lost / self.sent if self.sent else 0.0

    def observe(self, r: FrameReport) -> None:
        self.sent += r.num_packets
        self.lost += r.num_lost
        if r.kind == "P":
            c = self.params.c_inter
        else:  # クリップ先頭の I フレームだけ、欠けを補う直前の f̂ が無い
            c = self.params.c_intra if r.t == 0 else self.params.c_intra_hold
        base = self.level.get(r.ref, 0.0) if r.ref is not None else 0.0
        self.level[r.t] = base + c * r.lost_frac
        if r.kind == "I":
            self.intra_packets = r.num_packets

    def gain(self, e_keep: float, e_new: float, horizon: int) -> float:
        """μ · Σ_{j<horizon} [δ(e_keep + c_P·p̂·(d + j)) − δ(e_new + c_P·p̂·j)]（参照し直した分の一致率の得を ln R に換算）。"""
        if horizon <= 0:
            return 0.0
        step = self.params.c_inter * self.p_hat * np.arange(horizon)
        keep = self.params.drop(e_keep + self.params.c_inter * self.p_hat * self.delay + step)
        new = self.params.drop(e_new + step)
        return self.mu * float((keep - new).sum())

    def anchor(self, t: int) -> int | None:
        """フレーム t を NACK したとき、t + d が参照し直す先（今の GoP で t より前の、壊れていない最新のフレーム）。

        t + 1 .. t + d − 1 はまだ届いておらず、t を参照するので壊れるとみなす。
        """
        head = t - t % self.gop
        for s in range(t - 1, head - 1, -1):
            if s in self.refs and not self.is_broken(s):
                return s
        return None

    def _renack_prob(self, pi: float, horizon: int, k_intra: int) -> float:
        """損を base / (1 − pi) と仮定したとき、送り直した I フレーム（t + d）がまた NACK される確率。

        落ちたパケット数 m のとき e = c·m/k で、得は m について単調なので、NACK に値する最小の m を二分探索で求め、
        Bin(k, p̂) で m 個以上落ちる確率を返す。その NACK が効くのは、さらに d フレーム後からの horizon − d フレーム。
        """
        c = self.params.c_intra_hold
        cost = (1 - self.params.rate(1)) / self.mean_rate / (1 - pi)
        e_new = c * self.p_hat
        lo, hi = 1, k_intra + 1
        while lo < hi:
            m = (lo + hi) // 2
            if self.gain(c * m / k_intra, e_new, horizon - self.delay) > cost:
                hi = m
            else:
                lo = m + 1
        return _binomial_sf(k_intra, self.p_hat, lo) if lo <= k_intra else 0.0

    def intra_cost(self, horizon: int, k_intra: int) -> float:
        """I フレームにするときの送信量の損 (1 − ρ(1)) / (1 − π_I) / R̄。π_I は送り直した I フレームも NACK される確率。

        π_I は損の大きさに依存する（損が大きいほど NACK しにくく、π_I が下がる）ので、π = f(π) を解く。f は π について
        単調減少なので、f(π) − π の符号が変わる点はただ 1 つで、それを二分法で求める（f は離散値で飛ぶので、単純な反復では
        2 つの値を行き来して収束しないことがある）。π は 0.95 までに抑える。
        """
        lo, hi = 0.0, PI_INTRA_MAX
        if self._renack_prob(lo, horizon, k_intra) <= lo:
            return (1 - self.params.rate(1)) / self.mean_rate
        if self._renack_prob(hi, horizon, k_intra) >= hi:
            lo = hi
        else:
            for _ in range(20):
                mid = (lo + hi) / 2
                if self._renack_prob(mid, horizon, k_intra) > mid:
                    lo = mid
                else:
                    hi = mid
        return (1 - self.params.rate(1)) / self.mean_rate / (1 - lo)

    def decide(self, r: FrameReport) -> bool:
        if r.num_lost == 0:
            return False
        horizon = self.gop - r.t % self.gop - self.delay  # NACK が効く t + d から GoP の終わりまで
        if horizon <= 0:
            return False  # 次の I フレームのほうが先に来る
        p = self.p_hat
        s = self.anchor(r.t)
        if s is not None:
            e_new = self.level[s] + self.params.c_inter * p  # t + d は s を参照する P フレーム（それ自身も欠けうる）
            cost = (self.params.rate(r.t + self.delay - s) - self.params.rate(1)) / self.mean_rate
        else:
            e_new = self.params.c_intra_hold * p  # t + d は I フレーム（欠けは直前の f̂ で補われる）
            k_intra = self.intra_packets or max(1, round(r.num_packets / max(self.params.rate(1), 1e-9)))
            cost = self.intra_cost(horizon, k_intra)
        return self.gain(self.level[r.t], e_new, horizon) > cost


def _binomial_sf(k: int, p: float, m: int) -> float:
    """二項分布 Bin(k, p) で X ≥ m となる確率。"""
    if m <= 0:
        return 1.0
    if p <= 0:
        return 0.0
    return max(0.0, 1.0 - _binomial_cdf(k, p, m - 1))


def _binomial_cdf(k: int, p: float, m: int) -> float:
    """二項分布 Bin(k, p) で X ≤ m となる確率（対数で足していく）。"""
    if p >= 1:
        return 1.0 if m >= k else 0.0
    log_pmf = k * math.log1p(-p)
    log_ratio = math.log(p) - math.log1p(-p)
    cdf = math.exp(log_pmf)
    for i in range(min(m, k)):
        log_pmf += math.log((k - i) / (i + 1)) + log_ratio
        cdf += math.exp(log_pmf)
    return min(cdf, 1.0)


#: rdo で、送り直した I フレームがまた NACK される確率 π_I の上限（損 1 / (1 − π_I) が発散しないように）
PI_INTRA_MAX = 0.95

_CLASSES = {c.name: c for c in (AnyLoss, KeepIntra, LostCount, LostFraction, ChainLoss, Estimate, Excess, Damage,
                                Quantile, Rdo)}


def build_nack_policy(
    name: str = "any",
    threshold: float | None = None,
    window: int | None | str = "default",
    params: RdoParams | None = None,
    gop: int = 30,
    delay: int = 1,
) -> NackPolicy:
    """ポリシー名から NACK ポリシーを作る。

    threshold が None ならポリシーごとの既定値（:data:`DEFAULT_THRESHOLDS`）、window が "default" なら
    ポリシーごとの既定値（:data:`DEFAULT_WINDOWS`）。params / gop / delay は rdo だけが使う
    （校正値、GoP 長、NACK が端末に届くまでのフレーム数）。
    """
    if name not in _CLASSES:
        raise KeyError(f"未知の NACK ポリシーです: {name!r}（使えるもの: {NACK_POLICIES}）")
    if threshold is None:
        threshold = DEFAULT_THRESHOLDS[name]
    if name == "rdo":
        return Rdo(threshold, params, gop, delay)
    if name == "quantile" and not 0 < threshold < 1:
        raise ValueError(f"quantile の threshold（分位点 q）は 0 より大きく 1 より小さくしてください（{threshold}）")
    if name in ESTIMATING:
        if window == "default":
            window = DEFAULT_WINDOWS[name]
        if window is not None and window < 1:
            raise ValueError(f"window は 1 以上か None にしてください（{window}）")
        return _CLASSES[name](threshold, window)
    return _CLASSES[name](threshold)
