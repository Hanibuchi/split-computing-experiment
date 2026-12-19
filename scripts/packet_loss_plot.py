"""packet_loss_sweep の結果（results.csv / gop_curve.csv）を可視化し、要約表を書き出す。

出力（既定は <run_dir>/figures/）:
    agreement_vs_loss_<損失の系列>.png  損失率ごとの一致率（行=条件、列=ビット数、線=方式）。系列は bernoulli /
                                        gilbert_L4（Gilbert はバースト長ごと）/ frame
    agreement_drop_heatmap.png          ロスなしからの一致率の低下（モデル平均）
    dpcm_vs_fd.png                      D+DZ と F+Sym の一致率の差（0 を下回ると DPCM が負ける）
    gop_curve_<条件>.png                GoP 内の位置ごとの一致率と特徴 MSE（ロスの伝搬）
    rate_vs_agreement.png               送信量（パケットごとにエントロピー符号化した実際の送信量）と一致率
    rate_vs_agreement_mean.png          要素あたりのビット数と一致率を条件について平均した曲線（代表の損失条件 3 つ）
    loss_rate_check.png                 指定した損失率と実際のパケット損失率
    clamp_rate.png                      ロスなしで、P フレームのインデックスが範囲の端に飽和した割合（列 clamp_rate がある結果のみ）
    bd_vs_D+DZ.csv                      D+DZ を基準にした BD-rate [%] / BD-agreement [pt]（条件 × 損失条件 × 方式）
    bd_summary.png / bd_summary.md      卒論の本文用のまとめ: 横軸 = 損失率の BD-agreement（条件平均と 95% 信頼区間、列 = 損失の系列）と、
                                        BD-agreement の平均 ± 標準偏差の表・ロスなしの BD-rate の表・損失ありの BD-rate（参考、
                                        D+DZ と一致率の範囲が重ならなかった条件の数付き）
    burst_length.png                    Gilbert のバースト長が 2 つ以上あるとき: 横軸 = バースト長（左端は Bernoulli）の BD 値
    summary.md                          ロスなしの表、損失の系列ごとの表、DPCM が FD を下回る損失率、BD-rate / BD-agreement の表、
                                        バースト長ごとの BD-rate / BD-agreement の表
    rdc_policies.md / rdc_policies.png  フィードバックを使う方式（D+DZ+RPS 系・SDC）が 2 つ以上あるとき: NACK ポリシーや SDC の比較（BD の総合表・
                                        D+DZ+RPS 基準の表・--bits での詳細）と、D+DZ・フィードバック方式だけの rate–agreement 図

図と表は「条件」（モデルと分割点の組）ごとに分ける。論文の 12 条件は略称（Eff-S4, RN-L2, VGG-16, MN-S14 など）で表し、
論文 Table 3 の順に並べる（表の model 列も、この略称になる）。

例:
    python scripts/packet_loss_plot.py runs/packet_loss_ucf101_merged
    python scripts/packet_loss_plot.py runs/packet_loss_ucf101_merged -o figs --bits 2
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

from splitcomp.config import upgrade_legacy_loss_name, upgrade_legacy_rdc_name  # noqa: E402
from splitcomp.temporal.paper_values import KEYS, LABEL  # noqa: E402

# 方式の表示順と色・マーカー（すべての図で共通）。結果に無い方式は main で除く
SCHEMES = ["F+Sym", "D+Sym", "D+DZ", "D+DZ+QA", "D+DZ+R", "D+DZ+S2", "D+DZ+S5", "SDC", "SDC3", "D+DZ+RPS", "D+DZ+RPS3",
           "D+DZ+RPS+ANY", "D+DZ+RPS3+ANY", "D+DZ+RPS+KI", "D+DZ+RPS+ANY+NI", "D+DZ+RPS+N1", "D+DZ+RPS+N3", "D+DZ+RPS+F2",
           "D+DZ+RPS+F10", "D+DZ+RPS+F20", "D+DZ+RPS+NI", "D+DZ+RPS+F10+NI", "D+DZ+RPS+C5", "D+DZ+RPS+C10", "D+DZ+RPS+E", "D+DZ+RPS+EB", "D+DZ+RPS+M1",
           "D+DZ+RPS+Q30", "D+DZ+RPS+Q50", "D+DZ+RPS+Q70", "D+DZ+RPS+RDO", "D+DZ+RPS+RDO50", "D+DZ+RPS+RDO200", "D+DZ+RPS+RDO-D",
           "D+DZ+FEC10", "D+DZ+FEC25",
           "D+DZ+G10", "D+DZ+G5", "D+DZ+ARQ1", "D+DZ+ARQ", "H264", "D+DZ+Cmax", "D+DZ+QI", "D+DZ+QI0.5", "D+DZ+QI2"]
SCHEME_STYLE = {
    "F+Sym": {"color": "#2a78d6", "marker": "o"},
    "D+Sym": {"color": "#1baf7a", "marker": "^"},
    "D+DZ": {"color": "#eda100", "marker": "D"},
    "D+DZ+QA": {"color": "#eda100", "marker": "d", "linestyle": "--"},  # 論文の設定（P フレームごとに q を決め直す）
    "D+DZ+R": {"color": "#c2185b", "marker": "s"},
    "D+DZ+S2": {"color": "#7b4fd6", "marker": "v"},  # 多系列 DPCM（2 系列）
    "D+DZ+S5": {"color": "#6d4c41", "marker": "P"},  # 多系列 DPCM（5 系列）
    "D+DZ+RPS": {"color": "#00897b", "marker": "X"},  # D+DZ+RPS（既定の F5。NACK が 1 フレーム後に届く）
    "D+DZ+RPS3": {"color": "#5c6bc0", "marker": "*"},  # D+DZ+RPS（既定の F5。NACK が 3 フレーム後に届く）
    # D+DZ+RPS の NACK ポリシー（configs/packet_loss_ucf101_nack.yaml）。似た考え方の手法は同じ色で、しきい値の違いは線種で分ける
    "D+DZ+RPS+ANY": {"color": "#4db6ac", "marker": "X", "linestyle": "--"},  # 1 パケットでも落ちたら NACK（元の D+DZ+RPS）
    "D+DZ+RPS3+ANY": {"color": "#9fa8da", "marker": "*", "linestyle": "--"},  # 同（NACK が 3 フレーム後に届く）
    "D+DZ+RPS+KI": {"color": "#d81b60", "marker": "o"},  # I フレームは必ず許容
    "D+DZ+RPS+ANY+NI": {"color": "#8e24aa", "marker": "s"},  # ANY で、参照先が無いとき I にしない
    "D+DZ+RPS+N1": {"color": "#1e88e5", "marker": "v"},  # 落ちたパケット数 > 1
    "D+DZ+RPS+N3": {"color": "#1e88e5", "marker": "^", "linestyle": "--"},  # 同 > 3
    "D+DZ+RPS+F2": {"color": "#43a047", "marker": "<"},  # フレームの欠損率 > 2%
    "D+DZ+RPS+F10": {"color": "#43a047", "marker": "s", "linestyle": "-."},  # 同 > 10%
    "D+DZ+RPS+F20": {"color": "#43a047", "marker": "o", "linestyle": ":"},  # 同 > 20%
    "D+DZ+RPS+NI": {"color": "#9e9d24", "marker": ">", "linestyle": "--"},  # D+DZ+RPS（F5）に NI（参照先が無いとき I にしない）を組み合わせる
    "D+DZ+RPS+F10+NI": {"color": "#9e9d24", "marker": "s", "linestyle": "-."},  # F10 に NI を組み合わせる
    "D+DZ+RPS+C5": {"color": "#fb8c00", "marker": "D"},  # 連鎖の累積欠損率 > 5%
    "D+DZ+RPS+C10": {"color": "#fb8c00", "marker": "d", "linestyle": "--"},  # 同 > 10%
    "D+DZ+RPS+E": {"color": "#6d4c41", "marker": "P"},  # 推定した損失率で NACK するか決める
    "D+DZ+RPS+EB": {"color": "#6d4c41", "marker": "X", "linestyle": "--"},  # 推定より多く落ちたら NACK
    "D+DZ+RPS+M1": {"color": "#00acc1", "marker": "h"},  # 推定した誤差の累積 > 1%
    # quantile（ロス率に追従するしきい値。落ちた数 > Bin(k, p̂) の q 分位点）
    "D+DZ+RPS+Q30": {"color": "#3949ab", "marker": "<", "linestyle": ":"},
    "D+DZ+RPS+Q50": {"color": "#3949ab", "marker": "o"},
    "D+DZ+RPS+Q70": {"color": "#3949ab", "marker": ">", "linestyle": "--"},
    # rdo（精度の得と送信量の損を BD-rate の交換レート μ で比べる。50 / 200 は μ の倍率 0.5 / 2）
    "D+DZ+RPS+RDO": {"color": "#f4511e", "marker": "*"},
    "D+DZ+RPS+RDO50": {"color": "#f4511e", "marker": "<", "linestyle": ":"},
    "D+DZ+RPS+RDO200": {"color": "#f4511e", "marker": ">", "linestyle": "--"},
    "D+DZ+RPS+RDO-D": {"color": "#bf360c", "marker": "D", "linestyle": "-."},  # rdo_d（校正なし。特徴の誤差で比べる）
    # SDC（ロス報告でクラウドの f̂ に合わせる差分符号化）
    "SDC": {"color": "#b71c1c", "marker": "P"},  # 卒論の提案手法（ほかと重ならない濃い赤）
    "SDC3": {"color": "#b71c1c", "marker": "*", "linestyle": "--"},
    "D+DZ+FEC10": {"color": "#90a4ae", "marker": "h"},  # FEC（パリティ 10%。FEC25 と同じ青灰色の系統）
    "D+DZ+FEC25": {"color": "#546e7a", "marker": "p"},  # FEC（パリティ 25%）
    "D+DZ+G10": {"color": "#8d6e63", "marker": "<", "linestyle": ":"},  # GoP 10
    "D+DZ+G5": {"color": "#a1887f", "marker": ">", "linestyle": ":"},  # GoP 5
    "D+DZ+ARQ1": {"color": "#f06292", "marker": "1", "linestyle": "-."},  # ARQ（再送 1 回まで）
    "D+DZ+ARQ": {"color": "#ad1457", "marker": "2", "linestyle": "-."},  # ARQ（全て届くまで再送）
    "H264": {"color": "#212121", "marker": "s", "linestyle": "--"},  # 中間特徴を H.264 で送る（点は QP）
    "D+DZ+Cmax": {"color": "#008300", "marker": "d"},  # 範囲 R = max|x|（クリップしない）
    "D+DZ+QI": {"color": "#e34948", "marker": "o", "linestyle": "--"},  # P フレームの q を I フレームの q に固定
    "D+DZ+QI0.5": {"color": "#e87ba4", "marker": "v", "linestyle": "--"},  # 同（q × 0.5）
    "D+DZ+QI2": {"color": "#6250d6", "marker": "^", "linestyle": "--"},  # 同（q × 2）
}
# ビット数・損失モデル用の色（固定の順に使う）
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]
LOSS_MODELS = ["bernoulli", "gilbert", "frame"]
LOSS_MODEL_LABEL = {"bernoulli": "Bernoulli", "gilbert": "Gilbert", "frame": "Frame loss"}
# GoP 曲線で並べる代表的な損失条件
#   結果にある最初の 4 つまで使う（今の本番・thesis では no_loss / B0.05 / B0.1 / Gil(0.1, L=4)。p=0.2 は以前の本番の結果用）
GOP_LOSSES = ["no_loss", "bernoulli(p=0.05)", "bernoulli(p=0.2)", "gilbert(p=0.2,L=4)",
              "bernoulli(p=0.1)", "gilbert(p=0.1,L=4)", "gilbert(p=0.1,L=16)"]

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 150,
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#8a8984",
    "axes.grid": True,
    "grid.color": "#e4e3df",
    "grid.linewidth": 0.6,
    "lines.linewidth": 1.6,
    "lines.markersize": 4,
    "legend.frameon": False,
})


# ---------------------------------------------------------------- 読み込み

def load(run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """results と gop_curve を読む。gop_curve には results の loss_model / loss_p を付ける。"""
    df = pd.read_csv(run_dir / "results.csv")
    # 以前の損失モデル名 gilbert_elliott（中身は単純 Gilbert モデルで同じ）の結果は gilbert に読み替える
    df = upgrade_legacy_loss_columns(df)
    # 旧名（RDC / RDC3 / RDC+F5 などや D+DZ+PRS、rps / prs 列）の結果は D+DZ+RPS の名前に読み替える
    #   rps / prs 列があれば 2026-12-11 より前の結果（NACK の既定が any）なので、D+DZ+RPS も D+DZ+RPS+ANY にする
    legacy_rps = any(k in df for k in ("rps", "prs"))
    if "rdc" not in df:
        old = next((k for k in ("rps", "prs") if k in df), None)  # 両方あっても rdc 列は 1 本だけにする
        if old:
            df = df.rename(columns={old: "rdc"})
    df["scheme"] = df["scheme"].map(lambda n: upgrade_legacy_rdc_name(n, legacy_rps=legacy_rps))
    df["loss_p"] = df["loss_p"].astype(float)
    # H264 の行は bits が空欄なので、そのままだと float になり「2.0 bit」と表示される。欠損を許す整数にする
    df["bits"] = df["bits"].astype("Int64")
    df["num_elements"] = df["feature_shape"].map(lambda s: math.prod(int(v) for v in str(s).split("x")))
    # エントロピー符号化した場合の 1 フレームあたりの送信量（参考値）
    df["entropy_kb_per_frame"] = df["entropy_bpe"] * df["num_elements"] / 8 / 1024
    # 図に使う送信量: パケットごとにエントロピー符号化した実際の送信量（ヘッダ込み）。
    #   coding 列の無い古い結果（固定長で送っていた版）は、上のエントロピーからの理想値を使う
    df["rate_kb_per_frame"] = df["bytes_per_frame"] / 1024 if "coding" in df else df["entropy_kb_per_frame"]
    df = with_loss_family(df)

    gop_path = run_dir / "gop_curve.csv"
    gop = None
    if gop_path.exists():
        gop = upgrade_legacy_loss_columns(pd.read_csv(gop_path))
        gop["scheme"] = gop["scheme"].map(lambda n: upgrade_legacy_rdc_name(n, legacy_rps=legacy_rps))  # results と同じ読み替え
        gop["bits"] = gop["bits"].astype("Int64")
        loss_map = df[["loss", "loss_model", "loss_p", "burst_len", "loss_family"]].drop_duplicates("loss")
        gop = gop.merge(loss_map, on="loss", how="left")
    # 同じモデルに分割点が複数ある（論文の 12 条件）ので、以降の図と表は「条件」（モデルと分割点の組）ごとにまとめる。
    #   model 列を条件の名前（論文の略称 RN-L2 など）に置き換え、論文の順に並べる
    df = label_conditions(df)
    if gop is not None:
        gop = label_conditions(gop)
    return df, gop


def upgrade_legacy_loss_columns(df: pd.DataFrame) -> pd.DataFrame:
    """loss / loss_model / loss_family 列の以前の名前 gilbert_elliott を gilbert にする（列が無ければ何もしない）。"""
    for col in ("loss", "loss_model", "loss_family"):
        if col in df:
            df[col] = df[col].map(upgrade_legacy_loss_name)
    return df


def condition_label(model: str, split_point: str) -> str:
    """条件（モデルと分割点の組）の表示名。論文の 12 条件は略称（Eff-S4, RN-L2 など）、それ以外は「モデル/分割点」。"""
    return LABEL.get((model, split_point), f"{model}/{split_point}")


def label_conditions(df: pd.DataFrame) -> pd.DataFrame:
    """model 列を条件の表示名に置き換え、論文の 12 条件の順（それ以外はその後ろ、出てきた順）に並べ替える。

    元のモデル名は model_name 列に残す。
    """
    order = {k: i for i, k in enumerate(KEYS)}
    keys = list(zip(df["model"], df["split_point"]))
    rank = [order.get(k, len(order)) for k in keys]
    df = df.assign(model_name=df["model"], model=[condition_label(*k) for k in keys], _rank=rank)
    df = df.sort_values("_rank", kind="stable").drop(columns="_rank").reset_index(drop=True)
    # 順序付きのカテゴリにして、pivot_table などの表でもアルファベット順ではなく論文の順に並ぶようにする
    df["model"] = pd.Categorical(df["model"], categories=list(dict.fromkeys(df["model"])), ordered=True)
    return df


def models_of(df: pd.DataFrame) -> list[str]:
    """条件の表示名（load で model 列に入れたもの。論文の順）。"""
    return list(dict.fromkeys(df["model"]))


# ---------------------------------------------------------------- 損失の系列（損失モデル × バースト長）
#
# 図と表は「損失の系列」ごとに分ける: Bernoulli・単純 Gilbert をバースト長 L ごと（gilbert(L=4) など）・frame。
# 同じ損失率 p で L の違う Gilbert を混ぜないため（混ぜると表が重複したり、別の L が平均されたりする）。

def with_loss_family(df: pd.DataFrame) -> pd.DataFrame:
    """burst_len 列（Gilbert 以外は NaN）と loss_family 列を付ける。既にあればそのまま返す。

    burst_len 列の無い結果は、loss 列の名前（gilbert(p=0.1,L=4) の L=4）から読む。
    """
    if "loss_family" in df:
        return df
    df = df.copy()
    from_name = [float(m.group(1)) if lm == "gilbert" and (m := re.search(r"L=([0-9.]+)", str(loss)))
                 else np.nan for lm, loss in zip(df["loss_model"], df["loss"])]
    # 古い結果（列なし）と新しい結果を merge_results でまとめると、列はあっても空欄の行ができるので、行ごとに補う
    burst = pd.to_numeric(df["burst_len"], errors="coerce") if "burst_len" in df else pd.Series(np.nan, index=df.index)
    df["burst_len"] = burst.fillna(pd.Series(from_name, index=df.index))
    df["loss_family"] = [f"gilbert(L={b:g})" if lm == "gilbert" and np.isfinite(b) else lm
                         for lm, b in zip(df["loss_model"], df["burst_len"])]
    return df


def _family_parts(f: str) -> tuple[str, float]:
    m = re.fullmatch(r"(\w+)\(L=([0-9.]+)\)", f)
    return (m.group(1), float(m.group(2))) if m else (f, 0.0)


def family_key(f: str) -> tuple[int, float]:
    """系列の並び順: Bernoulli → Gilbert（L の小さい順）→ frame → それ以外。"""
    model, burst = _family_parts(f)
    return (LOSS_MODELS.index(model) if model in LOSS_MODELS else len(LOSS_MODELS), burst)


def family_label(f: str) -> str:
    """図と表に出す系列の名前（例: Gilbert (L=4)）。"""
    model, burst = _family_parts(f)
    name = LOSS_MODEL_LABEL.get(model, model)
    return f"{name} (L={burst:g})" if burst else name


def family_slug(f: str) -> str:
    """ファイル名に使う系列の名前（例: gilbert_L4）。"""
    model, burst = _family_parts(f)
    return f"{model}_L{burst:g}" if burst else model


def loss_families(df: pd.DataFrame) -> list[str]:
    """ロスありの行にある系列（family_key の順）。"""
    df = with_loss_family(df)
    return sorted(set(df.loc[df.loss_p > 0, "loss_family"]), key=family_key)


def by_family(df: pd.DataFrame, f: str) -> pd.DataFrame:
    """系列 f の行と、基準になるロスなし（loss_p = 0）の行。系列どうしは混ぜない。"""
    return df[(df.loss_family == f) | (df.loss_p == 0)]


def short_loss(loss: str) -> str:
    """損失条件の短い表示（gilbert → Gil）。"""
    return loss.replace("gilbert", "Gil")


def scheme_legend(fig: plt.Figure) -> None:
    handles = [plt.Line2D([], [], **SCHEME_STYLE[s], label=s) for s in SCHEMES]
    fig.legend(handles=handles, loc="upper center", ncol=min(len(SCHEMES), 11), bbox_to_anchor=(0.5, 1.0))


def save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  {path}")


# ---------------------------------------------------------------- 図

def plot_agreement_vs_loss(df: pd.DataFrame, out_dir: Path) -> None:
    """損失の系列ごとに、行=モデル・列=ビット数のパネルで 損失率 → 一致率 を描く。"""
    models, bits_list = models_of(df), sorted(df.bits.dropna().unique())
    for f in loss_families(df):
        sub = by_family(df, f)
        fig, axes = plt.subplots(len(models), len(bits_list), figsize=(3.2 * len(bits_list), 2.4 * len(models)),
                                 sharex=True, sharey="row", squeeze=False)
        for i, model in enumerate(models):
            for j, bits in enumerate(bits_list):
                ax = axes[i, j]
                for s in SCHEMES:
                    g = sub[(sub.model == model) & (sub.bits == bits) & (sub.scheme == s)].sort_values("loss_p")
                    if g.empty:
                        continue
                    ax.plot(g.loss_p, g.agreement, **SCHEME_STYLE[s])
                    ax.fill_between(g.loss_p, g.agreement - g.agreement_ci95, g.agreement + g.agreement_ci95,
                                    color=SCHEME_STYLE[s]["color"], alpha=0.12, linewidth=0)
                if i == 0:
                    ax.set_title(f"{bits} bit")
                if j == 0:
                    ax.set_ylabel(f"{model}\nagreement")
                if i == len(models) - 1:
                    ax.set_xlabel("loss probability p")
        fig.suptitle(f"Top-1 agreement vs. packet loss — {family_label(f)} (band: 95% CI)", y=1.03)
        scheme_legend(fig)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        save(fig, out_dir / f"agreement_vs_loss_{family_slug(f)}.png")


def plot_drop_heatmap(df: pd.DataFrame, out_dir: Path) -> None:
    """方式 × 損失条件の agreement_drop（モデル平均）。ビット数ごとにパネルを分ける。"""
    lossy = df[df.loss_p > 0]
    order = loss_order(lossy)
    bits_list = sorted(df.bits.dropna().unique())
    tables = [lossy[lossy.bits == b].pivot_table(index="scheme", columns="loss", values="agreement_drop", observed=True)
              .reindex(index=SCHEMES, columns=order) for b in bits_list]
    vmax = max(np.nanmax(t.values) for t in tables)
    fig, axes = plt.subplots(len(bits_list), 1, figsize=(0.62 * len(order) + 2, 1.5 * len(bits_list) + 1.2),
                             squeeze=False)
    for ax, b, t in zip(axes[:, 0], bits_list, tables):
        im = ax.imshow(t.values, cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
        ax.grid(False)
        ax.set_yticks(range(len(SCHEMES)), SCHEMES)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([])

        ax.set_title(f"{b} bit")
        for (r, c), v in np.ndenumerate(t.values):
            if not np.isnan(v):
                ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if v > vmax * 0.6 else "#0b0b0b")
    axes[-1, 0].set_xticklabels([short_loss(o) for o in order],
                                rotation=45, ha="right")
    fig.colorbar(im, ax=axes[:, 0].tolist(), label="agreement drop vs. no loss (mean over models)", shrink=0.8)
    fig.suptitle("Agreement drop caused by packet loss")
    save(fig, out_dir / "agreement_drop_heatmap.png")


def dpcm_minus_fd(df: pd.DataFrame) -> pd.DataFrame:
    """(model, bits, loss_family, loss_p) ごとの agreement(D+DZ) - agreement(F+Sym)。"""
    rows = []
    for f in loss_families(df):
        sub = by_family(df, f)
        p = sub.pivot_table(index=["model", "bits", "loss_p"], columns="scheme", values="agreement", observed=True)
        if not {"D+DZ", "F+Sym"} <= set(p.columns):
            continue
        d = (p["D+DZ"] - p["F+Sym"]).rename("diff").reset_index()
        d["loss_family"] = f
        rows.append(d)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def crossover_table(diff: pd.DataFrame) -> pd.DataFrame:
    """D+DZ が F+Sym を下回る最小の loss_p（下回らなければ空欄）。"""
    def first_below(g: pd.DataFrame) -> float:
        below = g[g["diff"] < 0].loss_p
        return below.min() if not below.empty else np.nan

    t = diff.groupby(["model", "bits", "loss_family"], observed=True).apply(first_below, include_groups=False).unstack("loss_family")
    t = t.reindex(columns=sorted(t.columns, key=family_key))
    return t.rename(columns=family_label)


def plot_dpcm_vs_fd(diff: pd.DataFrame, models: list[str], out_dir: Path) -> None:
    """行=損失の系列、列=モデルで、D+DZ − F+Sym を損失率に対して描く（線=ビット数）。"""
    if diff.empty:
        return
    bits_list = sorted(diff.bits.dropna().unique())
    lms = sorted(diff.loss_family.unique(), key=family_key)
    fig, axes = plt.subplots(len(lms), len(models), figsize=(2.9 * len(models), 2.3 * len(lms)),
                             sharex=True, sharey=True, squeeze=False)
    for i, m in enumerate(lms):
        for j, model in enumerate(models):
            ax = axes[i, j]
            ax.axhline(0, color="#52514e", linewidth=0.8)
            for k, b in enumerate(bits_list):
                g = diff[(diff.loss_family == m) & (diff.model == model) & (diff.bits == b)].sort_values("loss_p")
                ax.plot(g.loss_p, g["diff"], marker="o", color=SERIES_COLORS[k % len(SERIES_COLORS)], label=f"{b} bit")
            if i == 0:
                ax.set_title(model)
            if j == 0:
                ax.set_ylabel(f"{family_label(m)}\nD+DZ − F+Sym")
            if i == len(lms) - 1:
                ax.set_xlabel("loss probability p")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(bits_list), bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Agreement advantage of DPCM (D+DZ) over FD (F+Sym); below 0 = FD wins", y=1.03)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, out_dir / "dpcm_vs_fd.png")


def plot_gop_curves(gop: pd.DataFrame, out_dir: Path, bits: int) -> None:
    """モデルごとに、GoP 内の位置 → 一致率・特徴 MSE を、代表的な損失条件ごとに描く。"""
    losses = [l for l in GOP_LOSSES if l in set(gop.loss)][:4]
    for model in models_of(gop):
        sub = gop[(gop.model == model) & (gop.bits == bits)]
        if sub.empty:
            continue
        fig, axes = plt.subplots(2, len(losses), figsize=(3.0 * len(losses), 4.6), sharex=True, sharey="row",
                                 squeeze=False)
        for j, loss in enumerate(losses):
            for s in SCHEMES:
                g = sub[(sub.loss == loss) & (sub.scheme == s)].sort_values("gop_position")
                if g.empty:
                    continue
                style = {**SCHEME_STYLE[s], "markersize": 3}
                axes[0, j].plot(g.gop_position, g.agreement, **style)
                axes[1, j].plot(g.gop_position, g.feature_mse, **style)
            axes[0, j].set_title(short_loss(loss).replace(",L=", ", L="))
            axes[1, j].set_xlabel("position in GoP (0 = I-frame)")
            axes[1, j].set_yscale("log")
        axes[0, 0].set_ylabel("agreement")
        axes[1, 0].set_ylabel("feature MSE (log)")
        fig.suptitle(f"Loss propagation within a GoP — {model}, {bits} bit", y=1.04)
        scheme_legend(fig)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        save(fig, out_dir / f"gop_curve_{model.replace('/', '_')}.png")  # 「モデル/分割点」の / はファイル名に使えない


def plot_rate_vs_agreement(df: pd.DataFrame, out_dir: Path, lossy: str = "bernoulli(p=0.05)") -> None:
    """送信量（rate_kb_per_frame）→ 一致率。ロスなしと lossy を並べる。点は設定のビット数。"""
    models = models_of(df)
    conds = [c for c in ["no_loss", lossy] if c in set(df.loss)]
    fig, axes = plt.subplots(len(conds), len(models), figsize=(2.9 * len(models), 2.5 * len(conds)),
                             sharey=True, squeeze=False)
    for i, cond in enumerate(conds):
        for j, model in enumerate(models):
            ax = axes[i, j]
            for s in SCHEMES:
                # 点を送信量の順に結ぶ（H264 は bits の代わりに QP なので、bits ではなく送信量で並べる）
                g = df[(df.model == model) & (df.loss == cond) & (df.scheme == s)].sort_values("rate_kb_per_frame")
                ax.plot(g.rate_kb_per_frame, g.agreement, **SCHEME_STYLE[s])
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(NullFormatter())
            if i == 0:
                ax.set_title(model)
            if j == 0:
                ax.set_ylabel(f"{cond}\nagreement")
            if i == len(conds) - 1:
                ax.set_xlabel("size [KB/frame]")
    fig.suptitle("Rate vs. agreement (points: bits, or QP for H264)", y=1.04)
    scheme_legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out_dir / "rate_vs_agreement.png")


def plot_clamp_rate(df: pd.DataFrame, out_dir: Path) -> None:
    """ロスなしで、ビット数 → P フレームの飽和率（インデックスが ±2^(b−1) の端になった要素の割合）。列=モデル。"""
    if "clamp_rate" not in df:
        return
    clean = df[df.loss_p == 0]
    models = models_of(clean)
    fig, axes = plt.subplots(1, len(models), figsize=(2.9 * len(models), 2.5), sharey=True, squeeze=False)
    for j, model in enumerate(models):
        ax = axes[0, j]
        for s in SCHEMES:
            g = clean[(clean.model == model) & (clean.scheme == s)].sort_values("bits")
            if g.empty or s == "F+Sym":  # F+Sym には P フレームが無い
                continue
            ax.plot(g.bits, g.clamp_rate * 100, **SCHEME_STYLE[s])
        ax.set_title(model)
        ax.set_xlabel("bits")
        ax.set_xticks(sorted(clean.bits.dropna().unique()))
        if j == 0:
            ax.set_ylabel("saturated P-frame indices [%]")
    fig.suptitle("Saturation of P-frame indices (no loss)", y=1.04)
    scheme_legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out_dir / "clamp_rate.png")


def plot_loss_rate_check(df: pd.DataFrame, out_dir: Path) -> None:
    """指定した loss_p と、実際に観測したパケット損失率 loss_rate。"""
    lossy = df[df.loss_p > 0]
    fig, ax = plt.subplots(figsize=(4, 3.6))
    lim = max(lossy.loss_p.max(), lossy.loss_rate.max()) * 1.08
    ax.plot([0, lim], [0, lim], color="#8a8984", linewidth=0.8, linestyle="--", label="y = x")
    rng = np.random.default_rng(0)
    for k, f in enumerate(loss_families(df)):
        g = lossy[lossy.loss_family == f]
        jitter = rng.uniform(-0.002, 0.002, len(g))  # 同じ loss_p の点が重ならないよう少しずらす
        ax.scatter(g.loss_p + jitter, g.loss_rate, s=14, color=SERIES_COLORS[k % len(SERIES_COLORS)], edgecolor="white",
                   linewidth=0.5, label=family_label(f))
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("configured loss probability p")
    ax.set_ylabel("observed packet loss rate")
    ax.set_title("Loss model sanity check")
    ax.legend()
    save(fig, out_dir / "loss_rate_check.png")


# ---------------------------------------------------------------- BD-rate / BD-agreement（Bjøntegaard Delta）
#
# 方式ごとの rate–agreement 曲線（点 = ビット数、H264 は QP）の差を 1 つの数値にまとめる。基準は ANCHOR（D+DZ）。
#   BD-rate [%]      : 同じ一致率を得るのに要る送信量が、基準より平均で何 % 増えるか（負 = 少なくて済む）
#   BD-agreement [pt]: 同じ送信量での一致率が、基準より平均で何ポイント高いか（正 = 良い）
# 補間は区分 3 次エルミート補間（PCHIP。JVET CTC の新しい BD 計算と同じ考え方）。3 次多項式の当てはめ（元の Bjøntegaard）と
# 違い、点が 2〜3 個でも使え、点の間で波打たない。scipy に依存しないよう numpy で書く。

ANCHOR = "D+DZ"
_BD_GRID = 1000  # 積分に使う格子の点数


def _pchip_slopes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """PCHIP の各節点での傾き（Fritsch–Carlson。scipy.interpolate.PchipInterpolator と同じ決め方）。x は狭義単調増加。"""
    h = np.diff(x)
    delta = np.diff(y) / h
    n = len(x)
    if n == 2:
        return np.array([delta[0], delta[0]])
    d = np.zeros(n)
    # 内部の節点: 両側の傾きの符号が同じなら重み付き調和平均、違えば 0（極値をつくらない＝単調性を保つ）
    w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
    same = (delta[:-1] * delta[1:]) > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        hm = (w1 + w2) / (w1 / delta[:-1] + w2 / delta[1:])
    d[1:-1] = np.where(same, hm, 0.0)

    # 端点: 片側 3 点の公式（形を保つように補正する）
    def edge(h0: float, h1: float, m0: float, m1: float) -> float:
        e = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
        if np.sign(e) != np.sign(m0):
            return 0.0
        if np.sign(m0) != np.sign(m1) and abs(e) > abs(3 * m0):
            return 3 * m0
        return e

    d[0] = edge(h[0], h[1], delta[0], delta[1])
    d[-1] = edge(h[-1], h[-2], delta[-1], delta[-2])
    return d


def _pchip(x: np.ndarray, y: np.ndarray, xq: np.ndarray) -> np.ndarray:
    """節点 (x, y) を通る PCHIP 補間を xq で評価する。x は狭義単調増加、xq は [x[0], x[-1]] の中。"""
    x, y, xq = (np.asarray(v, dtype=float) for v in (x, y, xq))
    d = _pchip_slopes(x, y)
    i = np.clip(np.searchsorted(x, xq, side="right") - 1, 0, len(x) - 2)
    h = x[i + 1] - x[i]
    t = (xq - x[i]) / h
    # 3 次エルミート基底
    h00, h10 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t
    h01, h11 = -2 * t**3 + 3 * t**2, t**3 - t**2
    return h00 * y[i] + h10 * h * d[i] + h01 * y[i + 1] + h11 * h * d[i + 1]


def _prepare(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """x の昇順に並べる。点が 2 個未満、または x が狭義単調増加にならない（同じ x の点がある）なら None。"""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 2:
        return None
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    if np.any(np.diff(x) <= 0):
        return None
    return x, y


def _mean_diff(x1, y1, x2, y2) -> float:
    """2 本の曲線 y1(x), y2(x) の、x が重なる区間での平均差 mean(y2 − y1)。計算できなければ NaN。"""
    c1, c2 = _prepare(x1, y1), _prepare(x2, y2)
    if c1 is None or c2 is None:
        return np.nan
    lo, hi = max(c1[0][0], c2[0][0]), min(c1[0][-1], c2[0][-1])
    if not hi > lo:
        return np.nan
    grid = np.linspace(lo, hi, _BD_GRID)
    diff = _pchip(*c2, grid) - _pchip(*c1, grid)
    trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy 2.0 で trapz から改名
    return float(trapezoid(diff, grid) / (hi - lo))


def _efficient(rate, acc) -> tuple[np.ndarray, np.ndarray]:
    """送信量の昇順に並べ、それより少ない送信量の点より一致率が上がらない点（Pareto で劣る点）を除く。

    ビット数を上げても一致率が頭打ち（6 bit と 8 bit で同じ、ノイズでわずかに下がるなど）になると、一致率を横軸にした
    BD-rate の補間ができない。余分に送っても得のない点は rate–agreement の比較に効かないので、除いてから補間する。
    """
    rate, acc = np.asarray(rate, dtype=float), np.asarray(acc, dtype=float)
    ok = np.isfinite(rate) & np.isfinite(acc)
    rate, acc = rate[ok], acc[ok]
    order = np.lexsort((-acc, rate))  # 送信量の昇順（同じ送信量なら一致率の高い方を先に）
    rate, acc = rate[order], acc[order]
    keep = np.r_[True, acc[1:] > np.maximum.accumulate(acc)[:-1]] if len(acc) else np.array([], dtype=bool)
    return rate[keep], acc[keep]


def bd_rate(rate1, acc1, rate2, acc2) -> float:
    """曲線 2 の曲線 1（基準）に対する BD-rate [%]。一致率が重なる区間で log(送信量) の平均差を取る。

    Pareto で劣る点（_efficient）を除いたうえで、点が 2 個未満・一致率の範囲が重ならないときは NaN。
    """
    r1, a1 = _efficient(rate1, acc1)
    r2, a2 = _efficient(rate2, acc2)
    d = _mean_diff(a1, np.log(r1), a2, np.log(r2))
    return float((np.exp(d) - 1) * 100) if np.isfinite(d) else np.nan


def bd_agreement(rate1, acc1, rate2, acc2) -> float:
    """曲線 2 の曲線 1（基準）に対する BD-agreement [pt]（一致率 × 100 の差）。送信量（対数）が重なる区間で平均する。"""
    d = _mean_diff(np.log(np.asarray(rate1, dtype=float)), acc1, np.log(np.asarray(rate2, dtype=float)), acc2)
    return d * 100 if np.isfinite(d) else np.nan


def agreement_side(rate1, acc1, rate2, acc2) -> str:
    """BD-rate の補間に使う点（_efficient の後）で、曲線 2 の一致率の範囲が曲線 1（基準）と重ならないときの向き。

    "above": 曲線 2 の最低の一致率が基準の最高以上（例: 損失ありで、D+DZ+RPS の 2 bit が D+DZ の 8 bit より良い）。
    "below": その逆。重なる（または点が足りない）ときは ""。
    損失ありの BD-rate が空欄になるのはほとんどこの場合で、空欄を除いて平均すると大勝ち・大負けの条件を捨てて偏るので、件数を別に数える。
    """
    _, a1 = _efficient(rate1, acc1)
    _, a2 = _efficient(rate2, acc2)
    if len(a1) < 2 or len(a2) < 2:
        return ""
    if a2.min() >= a1.max():
        return "above"
    if a2.max() <= a1.min():
        return "below"
    return ""


def bd_table(df: pd.DataFrame, anchor: str = ANCHOR) -> pd.DataFrame:
    """(条件, 損失条件, 方式) ごとに、同じ条件・損失条件の anchor に対する BD-rate / BD-agreement を求める。

    列: model, loss, loss_model, loss_p, burst_len, loss_family, scheme, num_points, bd_rate, bd_agreement, side。
    side は一致率の範囲が anchor と重ならないときの向き（agreement_side。"above" / "below" / ""）。
    anchor が結果に無ければ空。
    """
    if anchor not in set(df.scheme):
        return pd.DataFrame()
    df = with_loss_family(df)
    rows = []
    for (model, loss), g in df.groupby(["model", "loss"], observed=True, sort=False):
        base = g[g.scheme == anchor]
        if base.empty:
            continue
        for s in [s for s in SCHEMES if s != anchor]:
            c = g[g.scheme == s]
            if c.empty:
                continue
            args = (base.rate_kb_per_frame, base.agreement, c.rate_kb_per_frame, c.agreement)
            rows.append({"model": model, "loss": loss, "loss_model": g.loss_model.iloc[0], "loss_p": g.loss_p.iloc[0],
                         "burst_len": g.burst_len.iloc[0], "loss_family": g.loss_family.iloc[0], "scheme": s, "num_points": len(c), "bd_rate": bd_rate(*args), "bd_agreement": bd_agreement(*args),
                         "side": agreement_side(*args)})
    t = pd.DataFrame(rows)
    if not t.empty:
        t["model"] = pd.Categorical(t["model"], categories=df["model"].cat.categories, ordered=True)
    return t


# ---------------------------------------------------------------- 要約

def md_table(t: pd.DataFrame, digits: int = 3) -> str:
    """DataFrame（多重インデックス可）を Markdown の表にする。"""
    t = t.reset_index()
    cols = [str(c) for c in t.columns]

    def fmt(v: object) -> str:
        if isinstance(v, float):
            return "" if np.isnan(v) else f"{round(v, digits):g}"
        return str(v)

    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in t.itertuples(index=False)]
    return "\n".join(lines)


def bd_sections(bd: pd.DataFrame) -> list[str]:
    """summary.md の BD-rate / BD-agreement の節。損失の系列ごとに 1 表（行 = 条件 × 損失率、列 = 方式）、末尾に条件平均。"""
    if bd.empty:
        return []
    bd = with_loss_family(bd)
    cols = [s for s in SCHEMES if s in set(bd.scheme)]
    parts = []
    for value, title, unit, note in [
        ("bd_rate", "BD-rate", "%", "同じ一致率を得るのに要る送信量の、D+DZ に対する平均の増減。負なら D+DZ より少ない送信量で済む。"),
        ("bd_agreement", "BD-agreement", "pt", "同じ送信量での一致率の、D+DZ に対する平均の差（パーセントポイント）。正なら D+DZ より良い。"),
    ]:
        parts += [f"## {ANCHOR} を基準にした {title} [{unit}]", "", note,
                  "補間は PCHIP（区分 3 次エルミート）。2 曲線の範囲が重なる区間だけで平均する。"
                  + ("BD-rate は一致率を横軸に補間するので、送信量が少ない点より一致率が上がらない点（ビット数を上げても頭打ちの点）は"
                     "除いて計算する。" if value == "bd_rate" else "")
                  + "空欄は計算できない組（点が 2 個未満"
                  + ("（頭打ちの点を除いた後）" if value == "bd_rate" else "・同じ送信量の点がある")
                  + "・2 曲線の範囲が重ならない）。"
                  "「平均」の行は計算できた条件だけの単純平均で、列ごとに平均した条件が違う。その数は「件数」の行（計算できた数/条件数）。", ""]
        # ロスありの系列ごとに 1 表（ロスなしの行を基準として先頭に入れる）。ロスなしだけの結果なら 1 表だけ
        for m in loss_families(bd) or [None]:
            sub = by_family(bd, m) if m else bd[bd.loss_p == 0]
            label = family_label(m) if m else "ロスなし"
            # pivot_table は全方式が NaN の行を落とす（dropna=False だと存在しない組み合わせまで作る）ので、unstack で
            #   結果にある (条件, 損失率) の行をすべて残す
            t = (sub.set_index(["model", "loss_p", "scheme"])[value].unstack("scheme")
                 .sort_index().reindex(columns=cols))
            if t.isna().all().all():  # すべて計算できない（ビット数が 1 つだけの実験など）
                parts += [f"### {label}", "", "計算できる組がありません。", ""]
                continue
            g = sub.groupby(["loss_p", "scheme"])[value]
            mean = g.mean().unstack().reindex(columns=cols)
            count = (g.count().astype(str) + "/" + g.size().astype(str)).unstack().reindex(columns=cols)
            mean.index = pd.MultiIndex.from_product([["平均"], mean.index], names=["model", "loss_p"])
            count.index = pd.MultiIndex.from_product([["件数"], count.index], names=["model", "loss_p"])
            parts += [f"### {label}", "", md_table(pd.concat([t, mean, count]), digits=2), ""]
    return parts


def write_summary(df: pd.DataFrame, diff: pd.DataFrame, run_dir: Path, path: Path, bd: pd.DataFrame | None = None) -> None:
    clean = df[df.loss_p == 0]
    parts = [f"# packet loss 実験の要約: `{run_dir}`", ""]
    parts += ["## ロスなし（loss_p = 0）の一致率", "", "論文 Table 8 の FD（F+Sym）/ DPCM（D+Sym）と比べる（Table 8 は論文の式 (9) どおり P フレームの q を毎フレーム決め直す設定なので、p_step: intra の結果とは完全には一致しない）。", "",
              md_table(clean.pivot_table(index=["model", "bits"], columns="scheme", values="agreement", observed=True)
                       .reindex(columns=SCHEMES)), ""]
    parts += ["## ロスなしのエントロピー [bit/要素]", "",
              md_table(clean.pivot_table(index=["model", "bits"], columns="scheme", values="entropy_bpe", observed=True)
                       .reindex(columns=SCHEMES)), ""]
    parts += ["## ロスなしの送信量 [KB/frame]（パケットごとにエントロピー符号化、ヘッダ込み）", "",
              md_table((clean.pivot_table(index=["model", "bits"], columns="scheme", values="bytes_per_frame", observed=True) / 1024)
                       .reindex(columns=SCHEMES), digits=1), ""]
    if "clamp_rate" in clean:
        parts += ["## ロスなしの P フレームの飽和率（インデックスが ±2^(b−1) の端になった要素の割合）", "",
                  md_table(clean.pivot_table(index=["model", "bits"], columns="scheme", values="clamp_rate", observed=True)
                           .reindex(columns=[s for s in SCHEMES if s != "F+Sym"]), digits=4), ""]
    if not diff.empty:  # ロスなしだけの実験・F+Sym が無い実験では出さない
        parts += ["## D+DZ が F+Sym を下回り始める損失率", "",
                  "空欄は、評価した範囲では下回らなかったことを表す。", "",
                  md_table(crossover_table(diff)), ""]
    for f in loss_families(df):
        sub = by_family(df, f)
        parts += [f"## 一致率: {family_label(f)}", "",
                  md_table(sub.pivot_table(index=["model", "bits", "loss_p"], columns="scheme", values="agreement", observed=True)
                           .reindex(columns=SCHEMES)), ""]
    if bd is not None:
        parts += bd_sections(bd)
        parts += burst_sections(bd)
    path.write_text("\n".join(parts), encoding="utf-8")
    print(f"  {path}")


# ---------------------------------------------------------------- D+DZ+RPS の NACK ポリシーの比較

#: rdc_policies.png に並べる代表の損失条件（結果にあるものだけ）
RDC_LOSSES = ["no_loss", "bernoulli(p=0.01)", "bernoulli(p=0.02)", "bernoulli(p=0.05)", "bernoulli(p=0.1)",
              "gilbert(p=0.05,L=4)", "gilbert(p=0.1,L=4)"]


def rdc_schemes(df: pd.DataFrame) -> list[str]:
    """クラウドからのフィードバックを使う方式（rdc 列か sync 列が真。D+DZ+RPS 系と SDC）の名前。SCHEMES の順。"""
    names: set[str] = set()
    for col in ("rdc", "sync"):
        if col in df:
            names |= set(df.loc[df[col].astype(str).str.lower() == "true", "scheme"])
    return [s for s in SCHEMES if s in names]


def loss_order(df: pd.DataFrame) -> list[str]:
    """損失条件の並び（ロスなし → 損失の系列の順（family_key）→ 損失率の順）。"""
    t = with_loss_family(df)[["loss", "loss_family", "loss_p"]].drop_duplicates("loss")
    keys = {loss: (0, (0, 0.0), 0.0) if p == 0 else (1, family_key(f), p)
            for loss, f, p in zip(t.loss, t.loss_family, t.loss_p)}
    return sorted(keys, key=keys.get)


def _mean_cell(v: pd.Series, best: bool, digits: int = 1) -> str:
    """平均と件数（計算できた数/条件数）のセル。best なら太字。"""
    n, total = int(v.notna().sum()), len(v)
    if n == 0:
        return f"– (0/{total})"
    m = f"{v.mean():+.{digits}f}"
    return (f"**{m}**" if best else m) + f" ({n}/{total})"


def bd_overview(bd: pd.DataFrame, cols: list[str], losses: list[str], value: str, overall: bool = True) -> str:
    """行 = 損失条件、列 = 方式で、条件平均の BD 値（件数付き）を並べた Markdown の表。各行で最も良い値を太字にする。

    最後に「ロスあり全体」（ロスありの全ての (条件, 損失条件) の平均）の行を付ける。
    BD-rate は小さいほど、BD-agreement は大きいほど良い。
    """
    better = min if value == "bd_rate" else max
    rows = [(loss, bd[bd.loss == loss]) for loss in losses] + ([("ロスあり全体", bd[bd.loss_p > 0])] if overall else [])
    lines = ["| 損失条件 | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for label, sub in rows:
        if sub.empty:
            continue
        series = {c: sub.loc[sub.scheme == c, value] for c in cols}
        means = [series[c].mean() for c in cols if series[c].notna().any()]
        top = better(means) if means else None
        cells = [_mean_cell(series[c], top is not None and series[c].notna().any() and series[c].mean() == top) for c in cols]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def detail_table(df: pd.DataFrame, cols: list[str], losses: list[str], value: str, scale: float = 1.0) -> pd.DataFrame:
    """行 = (条件, 損失条件)、列 = 方式で value を並べる（1 つのビット数の行だけを渡す）。"""
    t = df[df.scheme.isin(cols)].assign(v=lambda x: x[value] * scale)
    t = t.set_index(["model", "loss", "scheme"])["v"].unstack("scheme").reindex(columns=cols)
    order = {l: i for i, l in enumerate(losses)}
    return t.sort_index(key=lambda idx: idx.map(order) if idx.name == "loss" else idx)


def write_rdc_policies(df: pd.DataFrame, path: Path, bits: int) -> bool:
    """フィードバックを使う方式（D+DZ+RPS の NACK ポリシー・SDC）を比べる要約（rdc_policies.md）。2 つ以上無ければ何もせず False を返す。"""
    rdcs = rdc_schemes(df)
    if len(rdcs) < 2:
        return False
    losses = loss_order(df)
    parts = ["# フィードバックを使う方式の比較（D+DZ+RPS の NACK ポリシー・SDC など）", "",
             f"方式: {', '.join(rdcs)}（rdc: true か sync: true の方式すべて。feedback_delay の違う D+DZ+RPS3 / SDC3 なども入る）。"
             "NACK ポリシーの定義は `src/splitcomp/temporal/nack.py`、"
             "設定は `configs/packet_loss_ucf101_nack.yaml`（D+DZ+RPS 系）・`configs/packet_loss_ucf101_sdc.yaml`（SDC）を参照。", "",
             "BD 値は条件（モデルと分割点）ごとに求めて平均したもの。括弧は（計算できた条件の数/条件の数）。"
             "各行で最も良い値を太字にする（BD-rate は小さいほど、BD-agreement は大きいほど良い）。"
             "BD-rate は計算できた条件が少ない行（損失率が高いとき）では偏るので、件数も見ること。", ""]
    for anchor in ["D+DZ", "D+DZ+RPS"]:
        if anchor not in set(df.scheme):
            continue
        cols = [s for s in ["D+DZ", *rdcs] if s != anchor]
        bd = bd_table(df, anchor)
        if bd.empty:
            continue
        what = "NACK なしの DPCM" if anchor == "D+DZ" else "既定の F5: そのフレームで欠けた要素が 5% を超えたら NACK"
        parts += [f"## {anchor}（{what}）を基準にした BD-rate [%]（負 = 少ない送信量で同じ一致率）", "",
                  bd_overview(bd, cols, losses, "bd_rate"), "",
                  f"## {anchor} を基準にした BD-agreement [pt]（正 = 同じ送信量で一致率が高い）", "",
                  bd_overview(bd, cols, losses, "bd_agreement"), ""]
    sub = df[df.bits == bits]
    if not sub.empty:
        cols = [s for s in ["D+DZ", *rdcs] if s in set(sub.scheme)]
        parts += [f"## {bits} bit での詳細", ""]
        for title, value, scale, cs, digits in [
            ("一致率", "agreement", 1.0, cols, 3),
            ("送信量 [KB/frame]", "rate_kb_per_frame", 1.0, cols, 1),
            ("P フレームの代わりに I フレームを送った割合（forced_intra_per_frame）", "forced_intra_per_frame", 1.0, rdcs, 3),
            ("NACK・ロス報告の数 / フレーム", "nacks_per_frame", 1.0, rdcs, 3),
            ("フィードバックのバイト数 / フレーム（D+DZ+RPS の NACK は 1 つ 4 バイト、SDC のロス報告はヘッダ 6 バイト + パケット数ビット）",
             "feedback_bytes_per_frame", 1.0, rdcs, 1),
        ]:
            if value not in sub:
                continue
            parts += [f"### {title}", "", md_table(detail_table(sub, cs, losses, value, scale), digits=digits), ""]
    path.write_text("\n".join(parts), encoding="utf-8")
    print(f"  {path}")
    return True


def plot_rdc_policies(df: pd.DataFrame, out_dir: Path) -> None:
    """D+DZ・D+DZ+RPS・NACK ポリシーだけの rate–agreement 図（行 = 代表の損失条件、列 = 条件）。"""
    rdcs = rdc_schemes(df)
    if len(rdcs) < 2:
        return
    shown = [s for s in ["D+DZ", *rdcs] if s in set(df.scheme)]
    conds = [c for c in RDC_LOSSES if c in set(df.loss)]
    models = models_of(df)
    fig, axes = plt.subplots(len(conds), len(models), figsize=(3.0 * len(models), 2.5 * len(conds)),
                             sharey="row", squeeze=False)
    for i, cond in enumerate(conds):
        for j, model in enumerate(models):
            ax = axes[i, j]
            for s in shown:
                g = df[(df.model == model) & (df.loss == cond) & (df.scheme == s)].sort_values("rate_kb_per_frame")
                ax.plot(g.rate_kb_per_frame, g.agreement, **SCHEME_STYLE.get(s, {}), label=s)
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(NullFormatter())
            if i == 0:
                ax.set_title(model)
            if j == 0:
                ax.set_ylabel(f"{short_loss(cond)}\nagreement")
            if i == len(conds) - 1:
                ax.set_xlabel("size [KB/frame]")
    handles = [plt.Line2D([], [], **SCHEME_STYLE.get(s, {}), label=s) for s in shown]
    fig.tight_layout()
    fig.legend(handles=handles, loc="lower center", ncol=min(len(shown), 7), bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Feedback-based schemes (D+DZ+RPS / SDC): rate vs. agreement (points: bits; upper left is better)",
                 y=1.0 + 0.045 * (1 + (len(shown) - 1) // 7) + 0.02, va="bottom")
    save(fig, out_dir / "rdc_policies.png")


# ---------------------------------------------------------------- バースト長の影響

def burst_losses(bd: pd.DataFrame) -> list[str]:
    """バースト長の比較に使う損失条件（損失率の順、同じ損失率ではバースト長の順。Bernoulli は先頭）。

    Gilbert にバースト長が 2 つ以上ある損失率だけを使う。無ければ空。
    """
    if bd.empty:
        return []
    bd = with_loss_family(bd)
    ge = bd[(bd.loss_model == "gilbert") & (bd.loss_p > 0) & bd.burst_len.notna()]
    ps = [p for p, g in ge.groupby("loss_p") if g.burst_len.nunique() >= 2]
    t = bd[bd.loss_p.isin(ps) & bd.loss_model.isin(["bernoulli", "gilbert"])]
    t = t.assign(bx=burst_axis(t))[["loss", "loss_p", "bx"]].drop_duplicates("loss")
    return t.sort_values(["loss_p", "bx"])["loss"].tolist()


def burst_axis(df: pd.DataFrame) -> pd.Series:
    """バースト長の軸の値。Gilbert は平均バースト長 L、Bernoulli（独立なロス）は 1（Gilbert の L=1 とは重なるので、L は 2 以上で使う）。"""
    return df.burst_len.where(df.loss_model == "gilbert", 1.0)


def burst_sections(bd: pd.DataFrame) -> list[str]:
    """summary.md の「バースト長ごとの BD-rate / BD-agreement」の節（行 = 損失条件、列 = 方式、条件平均）。"""
    losses = burst_losses(bd)
    if not losses:
        return []
    cols = [s for s in SCHEMES if s in set(bd.scheme)]
    return [f"## バースト長ごとの BD-rate / BD-agreement（{ANCHOR} を基準、条件平均）", "",
            "同じ損失率で、Bernoulli（独立なロス）と単純 Gilbert の平均バースト長 L を並べる。"
            "括弧は（計算できた条件の数/条件の数）。各行で最も良い値を太字にする。"
            "図は burst_length.png（同じ平均）。平均は計算できた条件だけで取るので、件数が行によって違うときは、"
            "平均した条件の組が違うことに注意（BD-rate は損失率が高いと件数が減りやすい）。", "",
            "### BD-rate [%]（負 = 少ない送信量で同じ一致率）", "",
            bd_overview(bd, cols, losses, "bd_rate", overall=False), "",
            "### BD-agreement [pt]（正 = 同じ送信量で一致率が高い）", "",
            bd_overview(bd, cols, losses, "bd_agreement", overall=False), ""]


def plot_burst_length(bd: pd.DataFrame, out_dir: Path) -> None:
    """横軸 = バースト長（左端は Bernoulli）、行 = BD-rate / BD-agreement（条件平均）、列 = 損失率、線 = 方式。"""
    losses = burst_losses(bd)
    if not losses:
        return
    sub = bd[bd.loss.isin(losses)]
    sub = sub.assign(bx=burst_axis(sub))
    ps = sorted(sub.loss_p.unique())
    xs = sorted(sub.bx.unique())
    shown = [s for s in SCHEMES if s in set(sub.scheme)]
    fig, axes = plt.subplots(2, len(ps), figsize=(3.2 * len(ps), 5.2), sharex=True, sharey="row", squeeze=False)
    for j, p in enumerate(ps):
        for i, (value, ylabel) in enumerate([("bd_rate", f"BD-rate vs. {ANCHOR} [%]"),
                                             ("bd_agreement", f"BD-agreement vs. {ANCHOR} [pt]")]):
            ax = axes[i, j]
            ax.axhline(0, color=SCHEME_STYLE[ANCHOR]["color"], linewidth=1.0, linestyle=":")  # 基準（D+DZ）
            for s in shown:
                g = sub[(sub.loss_p == p) & (sub.scheme == s)].groupby("bx")[value].mean().dropna()
                ax.plot(g.index, g.values, **SCHEME_STYLE.get(s, {}))
            ax.set_xscale("log", base=2)
            ax.set_xticks(xs, ["Bern." if x == 1 else f"{x:g}" for x in xs])
            ax.minorticks_off()
            if i == 0:
                ax.set_title(f"p = {p:g}")
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == 1:
                ax.set_xlabel("mean burst length L [packets]")
    handles = [plt.Line2D([], [], **SCHEME_STYLE.get(s, {}), label=s) for s in shown]
    handles.append(plt.Line2D([], [], color=SCHEME_STYLE[ANCHOR]["color"], linestyle=":", label=f"{ANCHOR} (= 0)"))
    fig.tight_layout()
    ncol = min(len(handles), 6)
    fig.legend(handles=handles, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Effect of burst length (mean over computable conditions, counts in summary.md; Bern. = independent loss)",
                 y=1.0 + 0.05 * (1 + (len(handles) - 1) // ncol) + 0.02, va="bottom")
    save(fig, out_dir / "burst_length.png")


# ---------------------------------------------------------------- 条件を平均したまとめ（卒論の本文用）
#
# 12 条件 × 損失条件 × 方式の図を全部並べると多すぎるので、条件（モデルと分割点）について平均した図と表を作る。
#   bd_summary.png               横軸 = 損失率、縦軸 = BD-agreement の条件平均（帯 = 条件間の 95% 信頼区間）、列 = 損失の系列
#   rate_vs_agreement_mean.png   要素あたりのビット数 → 一致率の条件平均（BD 値が何を要約しているかを見せる補助の図）
#   bd_summary.md                BD-agreement の平均 ± 標準偏差の表（損失あり）と、ロスなしの BD-rate の表
# 損失ありの主な指標は BD-agreement。BD-rate は損失ありだと、方式の一致率の範囲が D+DZ（ロスの伝搬で頭打ち）と重ならず
# 計算できない組が多く、空欄を除いた平均は偏るので、ロスなし（圧縮効率）だけに使う。

#: rate_vs_agreement_mean.png に並べる代表の損失条件（結果にある最初の 3 つ）
MEAN_CURVE_LOSSES = ["no_loss", "bernoulli(p=0.05)", "gilbert(p=0.05,L=3)", "gilbert(p=0.05,L=4)", "gilbert(p=0.05,L=2)"]

# t 分布の 97.5% 点（自由度 1〜30）。scipy に依存しないよう表で持つ。31 以上は正規分布の 1.96 で近似する
_T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
         2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def ci95(v: pd.Series) -> float:
    """平均の 95% 信頼区間の半幅（t 分布）。値が 2 個未満なら NaN。"""
    v = pd.Series(v).dropna()
    n = len(v)
    if n < 2:
        return np.nan
    t = _T975[n - 2] if n - 1 <= len(_T975) else 1.96
    return float(t * v.std(ddof=1) / math.sqrt(n))


def plot_bd_summary(bd: pd.DataFrame, out_dir: Path) -> None:
    """横軸 = 損失率、縦軸 = D+DZ 基準の BD-agreement（条件平均、帯 = 95% 信頼区間）、列 = 損失の系列、線 = 方式。"""
    fams = loss_families(bd)
    if not fams:
        return
    shown = [s for s in SCHEMES if s in set(bd.scheme)]
    fig, axes = plt.subplots(1, len(fams), figsize=(3.0 * len(fams), 3.0), sharey=True, squeeze=False)
    for j, f in enumerate(fams):
        ax = axes[0, j]
        sub = by_family(bd, f)
        ax.axhline(0, color=SCHEME_STYLE[ANCHOR]["color"], linewidth=1.0, linestyle=":")  # 基準（D+DZ）
        # 損失率は 0, 0.01, 0.05, 0.1 のように偏って並ぶので、目盛りが重ならないよう等間隔に置く（横軸は順序だけを表す）
        ps = sorted(sub.loss_p.unique())
        pos = {p: i for i, p in enumerate(ps)}
        for s in shown:
            g = sub[sub.scheme == s].groupby("loss_p")["bd_agreement"]
            mean, half = g.mean(), g.apply(ci95)
            x = [pos[p] for p in mean.index]
            style = SCHEME_STYLE.get(s, {})
            ax.plot(x, mean.values, **style)
            ax.fill_between(x, mean - half, mean + half, color=style.get("color"), alpha=0.10, linewidth=0)
        ax.set_xticks(range(len(ps)), [f"{p:g}" for p in ps])
        ax.set_title(family_label(f))
        ax.set_xlabel("loss probability p")
        if j == 0:
            ax.set_ylabel(f"BD-agreement vs. {ANCHOR} [pt]")
    handles = [plt.Line2D([], [], **SCHEME_STYLE.get(s, {}), label=s) for s in shown]
    handles.append(plt.Line2D([], [], color=SCHEME_STYLE[ANCHOR]["color"], linestyle=":", label=f"{ANCHOR} (= 0)"))
    fig.tight_layout()
    ncol = min(len(handles), 5)
    fig.legend(handles=handles, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, 1.0))
    n = bd.model.nunique()
    fig.suptitle(f"BD-agreement vs. {ANCHOR}: mean over {n} conditions (band: 95% CI across conditions)",
                 y=1.0 + 0.07 * (1 + (len(handles) - 1) // ncol) + 0.02, va="bottom")
    save(fig, out_dir / "bd_summary.png")


def plot_rate_vs_agreement_mean(df: pd.DataFrame, out_dir: Path) -> None:
    """要素あたりのビット数 → 一致率を、条件について平均した曲線（点 = ビット数）。パネル = 代表の損失条件。

    送信量は条件（特徴の大きさ）で何十倍も違うので、1 要素あたりのビット数（送信量 × 8 / 特徴の要素数）にそろえてから平均する。
    全ての条件がそろっている (方式, ビット数) の点だけを使う（欠けた条件があると平均する条件が点ごとに変わるため）。
    H264（点が QP）は除く。
    """
    t = df[df.bits.notna()]
    losses = [l for l in MEAN_CURVE_LOSSES if l in set(t.loss)][:3]
    if not losses:
        return
    t = t.assign(bpe=t.rate_kb_per_frame * 1024 * 8 / t.num_elements)
    shown = [s for s in SCHEMES if s in set(t.scheme)]
    fig, axes = plt.subplots(1, len(losses), figsize=(3.4 * len(losses), 3.0), sharey=True, squeeze=False)
    for j, loss in enumerate(losses):
        ax = axes[0, j]
        n_all = t.loc[t.loss == loss, "model"].nunique()  # この損失条件にある条件の数（損失条件ごとに数える）
        g = (t[t.loss == loss].groupby(["scheme", "bits"], observed=True)
             .agg(bpe=("bpe", "mean"), agreement=("agreement", "mean"), n=("model", "nunique")).reset_index())
        g = g[g.n == n_all]
        for s in shown:
            c = g[g.scheme == s].sort_values("bits")
            if not c.empty:
                ax.plot(c.bpe, c.agreement, **SCHEME_STYLE.get(s, {}))
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_title(f"{short_loss(loss)} ({n_all} conditions)")
        ax.set_xlabel("rate [bit / element]")
        if j == 0:
            ax.set_ylabel("agreement (mean)")
    handles = [plt.Line2D([], [], **SCHEME_STYLE.get(s, {}), label=s) for s in shown]
    fig.tight_layout()
    ncol = min(len(handles), 7)
    fig.legend(handles=handles, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Rate vs. agreement, mean over conditions (points: bits; only points present in every condition)",
                 y=1.0 + 0.07 * (1 + (len(handles) - 1) // ncol) + 0.02, va="bottom")
    save(fig, out_dir / "rate_vs_agreement_mean.png")


def _spread_cell(v: pd.Series, best: bool, digits: int = 1) -> str:
    """平均 ± 標準偏差のセル（計算できない条件があれば件数も付ける）。best なら平均を太字。"""
    n, total = int(v.notna().sum()), len(v)
    if n == 0:
        return f"– (0/{total})"
    m = f"{v.mean():+.{digits}f}"
    cell = (f"**{m}**" if best else m) + (f" ± {v.std(ddof=1):.{digits}f}" if n >= 2 else "")
    return cell + ("" if n == total else f" ({n}/{total})")


def bd_summary_table(bd: pd.DataFrame, value: str, losses: list[str]) -> str:
    """行 = 損失条件、列 = 方式で、条件平均 ± 標準偏差を並べた Markdown の表。

    各行で最も良い平均を太字にする。太字の候補は全ての条件で計算できた方式だけ（一部の条件だけの平均とは比べない）。
    """
    cols = [s for s in SCHEMES if s in set(bd.scheme)]
    better = min if value == "bd_rate" else max
    lines = ["| 損失条件 | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for loss in losses:
        sub = bd[bd.loss == loss]
        if sub.empty:
            continue
        series = {c: sub.loc[sub.scheme == c, value] for c in cols}
        full = [c for c in cols if len(series[c]) and series[c].notna().all()]
        top = better(series[c].mean() for c in full) if full else None
        cells = [_spread_cell(series[c], c in full and series[c].mean() == top) for c in cols]
        lines.append(f"| {short_loss(loss)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def side_count_table(bd: pd.DataFrame, losses: list[str]) -> str:
    """損失ありの BD-rate の参考表: 平均（計算できた条件だけ）と、一致率の範囲が D+DZ と重ならなかった条件の数。

    セル = 「平均 (計算できた数/条件数)」に、D+DZ を全域で上回った条件数 ↑k・下回った条件数 ↓k を付ける。
    """
    cols = [s for s in SCHEMES if s in set(bd.scheme)]
    side = bd["side"] if "side" in bd else pd.Series("", index=bd.index)
    lines = ["| 損失条件 | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for loss in losses:
        sub = bd[bd.loss == loss]
        if sub.empty:
            continue
        cells = []
        for c in cols:
            m = sub.scheme == c
            v = sub.loc[m, "bd_rate"]
            n, total = int(v.notna().sum()), int(m.sum())
            cell = (f"{v.mean():+.0f}" if n else "–") + f" ({n}/{total})"
            up, down = int((side[sub.index][m] == "above").sum()), int((side[sub.index][m] == "below").sum())
            cell += (f" ↑{up}" if up else "") + (f" ↓{down}" if down else "")
            cells.append(cell)
        lines.append(f"| {short_loss(loss)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_bd_summary(bd: pd.DataFrame, path: Path) -> None:
    """卒論の本文用の表（bd_summary.md）: 損失ありの BD-agreement、ロスなしの BD-rate、損失ありの BD-rate（参考）。"""
    if bd.empty:
        return
    losses = loss_order(bd)
    lossy = [l for l in losses if bd.loc[bd.loss == l, "loss_p"].iloc[0] > 0]
    n = bd.model.nunique()
    parts = ["# BD-agreement / BD-rate のまとめ（条件について平均）", "",
             f"基準は {ANCHOR}。値は {n} 条件（モデルと分割点）ごとに求めた BD 値の平均 ± 標準偏差（条件間のばらつき）。"
             "各行で最も良い平均を太字にする（全条件で計算できた方式だけ）。図は bd_summary.png（帯は平均の 95% 信頼区間）。条件ごとの値は summary.md と "
             f"bd_vs_{ANCHOR}.csv。", ""]
    if lossy:
        parts += ["## BD-agreement [pt]（損失あり。正 = 同じ送信量で D+DZ より一致率が高い）", "",
                  "送信量（対数）が D+DZ と重なる区間で平均した一致率の差。送信量の範囲が重なればよいので、ほぼ全ての組で計算できる。"
                  "重なる区間は方式によって違う（F+Sym は送信量が多いので、D+DZ の範囲の高い側だけで比べることになる）。", "",
                  bd_summary_table(bd, "bd_agreement", lossy), ""]
    if "no_loss" in losses:
        parts += ["## BD-rate [%]（ロスなし。負 = 同じ一致率を D+DZ より少ない送信量で得る）", "",
                  "ロスなしでの圧縮効率（差分を取らない F+Sym、dead-zone を使わない D+Sym、FEC のパリティや短い GoP の送信量のコスト）。", "",
                  bd_summary_table(bd, "bd_rate", ["no_loss"]), ""]
    if lossy:
        parts += ["## 参考: 損失ありの BD-rate [%]", "",
                  "損失ありでは BD-rate を主な指標にしない。D+DZ はロスの伝搬で一致率が頭打ちになり、"
                  "ほかの方式の一致率の範囲と重ならない組（BD-rate を計算できない組）が多いため。"
                  "その多くは「その方式の最も少ないビット数でも D+DZ の最も多いビット数より一致率が高い」場合なので、"
                  "計算できた条件だけの平均は、大きく勝った条件を捨てた偏った値になる。"
                  "セルは「平均（計算できた数/条件数）」、↑k は D+DZ を一致率の全域で上回った条件の数、↓k は下回った条件の数（↑↓ 以外の欠けは、頭打ちの点を除いた後に点が 2 個未満になった組）。", "",
                  side_count_table(bd, lossy), ""]
    path.write_text("\n".join(parts), encoding="utf-8")
    print(f"  {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="results.csv のある実行フォルダ（merge_results.py の出力など）")
    parser.add_argument("-o", "--out", type=Path, help="出力フォルダ（既定: <run_dir>/figures）")
    parser.add_argument("--bits", type=int, default=4, help="GoP 曲線と rdc_policies.md の詳細で使うビット数（既定: 4）")
    args = parser.parse_args()

    out_dir = args.out or args.run_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    df, gop = load(args.run_dir)
    print(f"{len(df)} 行（モデル: {', '.join(models_of(df))}）を読みました。出力先: {out_dir}")
    SCHEMES[:] = [s for s in SCHEMES if s in set(df.scheme)]  # 結果に無い方式は凡例・表に出さない

    # ロスありの行が無い（ロスなしだけの実験）ときは、損失率を軸にする図を飛ばす
    has_loss = bool((df.loss_p > 0).any())
    if has_loss:
        plot_agreement_vs_loss(df, out_dir)
        plot_drop_heatmap(df, out_dir)
    else:
        print("  ロスありの結果が無いので、損失率に対する図（agreement_vs_loss / drop_heatmap / dpcm_vs_fd / loss_rate_check）"
              "と summary.md の損失率の節は出しません")
    # D+DZ − F+Sym の損失率に対する差。ロスなしだけのときは、p=0 の点 1 つだけの意味の無い図・表になるので作らない
    diff = dpcm_minus_fd(df) if has_loss else pd.DataFrame()
    plot_dpcm_vs_fd(diff, models_of(df), out_dir)
    if gop is not None:
        plot_gop_curves(gop, out_dir, args.bits)
    plot_rate_vs_agreement(df, out_dir)
    plot_rate_vs_agreement_mean(df, out_dir)
    if has_loss:
        plot_loss_rate_check(df, out_dir)
    plot_clamp_rate(df, out_dir)
    bd = bd_table(df)
    if not bd.empty:
        bd.to_csv(out_dir / f"bd_vs_{ANCHOR}.csv", index=False)
        print(f"  {out_dir / f'bd_vs_{ANCHOR}.csv'}")
        plot_burst_length(bd, out_dir)
        plot_bd_summary(bd, out_dir)
        write_bd_summary(bd, out_dir / "bd_summary.md")
    else:
        print(f"  {ANCHOR} の結果が無いので、BD-rate / BD-agreement は出しません")
    write_summary(df, diff, args.run_dir, out_dir / "summary.md", bd)
    # D+DZ+RPS の方式が 2 つ以上ある（NACK ポリシーの比較など）ときは、それらだけを比べる表と図
    if write_rdc_policies(df, out_dir / "rdc_policies.md", args.bits):
        plot_rdc_policies(df, out_dir)


if __name__ == "__main__":
    main()
