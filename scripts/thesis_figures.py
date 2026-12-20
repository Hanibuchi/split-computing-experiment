"""卒論の「実験結果」の章に載せる図（PDF）と表（LaTeX）を、packet_loss_sweep の結果から作る。

packet_loss_plot.py の図は実験の確認用（PNG・条件ごとに細かい）で、こちらは本文に載せる少数の図にしぼる。
論文の決まり（図の文字は英語、フォントは Helvetica 系、数式は STIX）に合わせ、本文の幅（約 6.2 インチ）で作る。
packet_loss_plot.py を先に実行して <run_dir>/figures/bd_vs_D+DZ.csv を作っておくこと（BD 値はそれを読む）。

出力（既定は <run_dir>/thesis/）:
    res_agreement_vs_loss.pdf   Bernoulli 損失のロス率と一致率（12 条件の平均。パネル = ビット数）
    res_burst_length.pdf        平均バースト長と BD-agreement（D+DZ を基準。左端は Bernoulli。パネル = ロス率）
    res_gop_curve.pdf           GoP 内の位置ごとの一致率（4 ビット、12 条件の平均。パネル = 損失条件）
    res_rate_vs_agreement.pdf   1 要素あたりのビット数と一致率（12 条件の平均。パネル = 損失条件）
    res_packets.pdf             1 フレームのパケット数と、SDC と D+DZ+RPS の BD-agreement の差・送信量の比（条件ごと）
    res_tables.tex              BD 値の表（方式 × 損失条件、条件ごとの BD-agreement）

例:
    python scripts/thesis_figures.py runs/packet_loss_ucf101_thesis_22283
    python scripts/thesis_figures.py runs/packet_loss_ucf101_thesis_22283 -o ../thesis/figures
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from packet_loss_plot import SCHEME_STYLE, condition_label  # noqa: E402

# 本文の比較手法（04_setup の表と同じ順）
SCHEMES = ["F+Sym", "D+Sym", "D+DZ", "D+DZ+FEC10", "D+DZ+FEC25", "D+DZ+G10", "D+DZ+G5",
           "D+DZ+RPS", "D+DZ+RPS3", "SDC", "SDC3"]
BITS = [2, 4, 6, 8]
PS = [0.01, 0.05, 0.1]
TEXT_WIDTH = 6.2  # インチ。ltjsbook（a4j, 12pt）の本文の幅

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#8a8984",
    "axes.grid": True,
    "grid.color": "#e4e3df",
    "grid.linewidth": 0.5,
    "lines.linewidth": 1.2,
    "lines.markersize": 3.5,
    "legend.frameon": False,
})


def style(s: str) -> dict:
    return SCHEME_STYLE.get(s, {})


def legend_below(fig: plt.Figure, schemes: list[str], ncol: int = 6) -> None:
    """方式の凡例を図の上にまとめて置く（全パネルで共通）。"""
    handles = [plt.Line2D([], [], **style(s), label=s) for s in schemes]
    fig.legend(handles=handles, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, 1.0))


def save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def load(run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(run_dir / "results.csv")
    df["cond"] = [condition_label(m, s) for m, s in zip(df.model, df.split_point)]
    df["num_elements"] = df.feature_shape.map(lambda s: math.prod(int(v) for v in str(s).split("x")))
    df["bpe"] = df.bytes_per_frame * 8 / df.num_elements
    gop = pd.read_csv(run_dir / "gop_curve.csv")
    bd = pd.read_csv(run_dir / "figures" / "bd_vs_D+DZ.csv")
    return df, gop, bd


def bern(p: float) -> str:
    return "no_loss" if p == 0 else f"bernoulli(p={p:g})"


def gil(p: float, L: int) -> str:
    return f"gilbert(p={p:g},L={L})"


# ---------------------------------------------------------------- 図

def plot_agreement_vs_loss(df: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 4.4), sharex=True)
    ps = [0.0] + PS
    for ax, b in zip(axes.flat, BITS):
        t = df[(df.bits == b) & df.loss.isin([bern(p) for p in ps])]
        m = t.groupby(["scheme", "loss"]).agreement.mean()
        for s in SCHEMES:
            ax.plot(ps, [m[(s, bern(p))] for p in ps], **style(s))
        ax.set_title(f"{b} bits")
        ax.set_xticks(ps)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    for ax in axes[1]:
        ax.set_xlabel("Packet loss rate $p$ (Bernoulli)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Agreement (mean of 12 settings)")
    fig.tight_layout()
    legend_below(fig, SCHEMES)
    save(fig, out / "res_agreement_vs_loss.pdf")


def plot_burst_length(bd: pd.DataFrame, out: Path) -> None:
    shown = [s for s in SCHEMES if s not in ("D+DZ",)]
    fig, axes = plt.subplots(1, len(PS), figsize=(TEXT_WIDTH, 2.4), sharey=True)
    Ls = [1, 2, 3, 4]
    for ax, p in zip(axes, PS):
        for s in shown:
            ys = []
            for L in Ls:
                loss = bern(p) if L == 1 else gil(p, L)
                ys.append(bd[(bd.loss == loss) & (bd.scheme == s)].bd_agreement.mean())
            ax.plot(Ls, ys, **style(s))
        ax.axhline(0, color="#8a8984", linewidth=0.8)
        ax.set_title(f"$p = {p:g}$")
        ax.set_xticks(Ls)
        ax.set_xticklabels(["1\n(Bern.)", "2", "3", "4"])
        ax.set_xlabel("Mean burst length $L$ [packets]")
    axes[0].set_ylabel("BD-agreement vs. D+DZ [pt]")
    fig.tight_layout()
    legend_below(fig, shown, ncol=5)
    save(fig, out / "res_burst_length.pdf")


def plot_gop_curve(gop: pd.DataFrame, out: Path, bits: int = 4) -> None:
    shown = ["F+Sym", "D+DZ", "D+DZ+FEC25", "D+DZ+G5", "D+DZ+RPS", "D+DZ+RPS3", "SDC", "SDC3"]
    losses = [("bernoulli(p=0.1)", "Bernoulli, $p = 0.1$"), (gil(0.1, 4), "Gilbert, $p = 0.1$, $L = 4$")]
    t = gop[gop.bits == bits]
    ref = t[(t.loss == "no_loss") & (t.scheme == "D+DZ")].groupby("gop_position").agreement.mean()
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.5), sharey=True)
    for ax, (loss, title) in zip(axes, losses):
        m = t[t.loss == loss].groupby(["scheme", "gop_position"]).agreement.mean()
        ax.plot(ref.index, ref.values, color="#8a8984", linewidth=0.9, linestyle=":")
        for s in shown:
            c = m[s]
            ax.plot(c.index, c.values, **{**style(s), "marker": None})
        ax.set_title(f"{title}, {bits} bits")
        ax.set_xlabel("Position in GoP [frame]")
        ax.set_xlim(0, 29)
    axes[0].set_ylabel("Agreement (mean of 12 settings)")
    fig.tight_layout()
    handles = [plt.Line2D([], [], **{**style(s), "marker": None}, label=s) for s in shown]
    handles.append(plt.Line2D([], [], color="#8a8984", linewidth=0.9, linestyle=":", label="D+DZ (no loss)"))
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 1.0))
    save(fig, out / "res_gop_curve.pdf")


def plot_rate_vs_agreement(df: pd.DataFrame, out: Path) -> None:
    losses = [("no_loss", "No loss"), (bern(0.05), "Bernoulli, $p = 0.05$"), (bern(0.1), "Bernoulli, $p = 0.1$")]
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 2.5), sharey=True)
    for ax, (loss, title) in zip(axes, losses):
        g = df[df.loss == loss].groupby(["scheme", "bits"]).agg(bpe=("bpe", "mean"), agreement=("agreement", "mean"))
        for s in SCHEMES:
            c = g.loc[s].sort_index()
            ax.plot(c.bpe, c.agreement, **style(s))
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_title(title)
        ax.set_xlabel("Data size [bit / element]")
    axes[0].set_ylabel("Agreement (mean of 12 settings)")
    fig.tight_layout()
    legend_below(fig, SCHEMES)
    save(fig, out / "res_rate_vs_agreement.pdf")


def plot_packets(df: pd.DataFrame, bd: pd.DataFrame, out: Path, bits: int = 4) -> None:
    """横軸 = D+DZ の 1 フレームあたりのパケット数（ロスなし、bits ビット）。"""
    ppf = df[(df.scheme == "D+DZ") & (df.loss == "no_loss") & (df.bits == bits)].set_index("cond").packets_per_frame
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.5))
    ax = axes[0]
    for p, mk, col in [(0.05, "o", "#eda100"), (0.1, "s", "#b71c1c")]:
        t = bd[bd.loss == bern(p)].pivot_table(index="model", columns="scheme", values="bd_agreement")
        diff = (t["SDC"] - t["D+DZ+RPS"]).reindex(ppf.index)
        ax.scatter(ppf, diff, marker=mk, s=14, color=col, label=f"$p = {p:g}$", zorder=3)
    ax.axhline(0, color="#8a8984", linewidth=0.8)
    ax.set_ylabel("BD-agreement: SDC $-$ D+DZ+RPS [pt]")
    ax.legend(loc="upper left")
    ax = axes[1]
    t = df[(df.loss == bern(0.1)) & (df.bits == bits)].pivot_table(index="cond", columns="scheme",
                                                                     values="bytes_per_frame")
    for s in ["D+DZ+RPS", "D+DZ+RPS3", "SDC"]:
        ax.scatter(ppf, (t[s] / t["D+DZ"]).reindex(ppf.index), marker=style(s)["marker"], s=16,
                   color=style(s)["color"], label=s, zorder=3)
    ax.axhline(1, color="#8a8984", linewidth=0.8)
    ax.set_ylabel(f"Data size / D+DZ ($p = 0.1$, {bits} bits)")
    ax.legend(loc="upper left")
    for ax in axes:
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(f"Packets per frame of D+DZ ({bits} bits)")
    fig.tight_layout()
    save(fig, out / "res_packets.pdf")


# ---------------------------------------------------------------- 表

def num(v: float) -> str:
    """符号付きの数（負号は LaTeX の数式のマイナスにする）。"""
    return f"{v:+.1f}".replace("-", "$-$")


def table_bd(bd: pd.DataFrame) -> str:
    """行 = 方式、列 = ロスなしの BD-rate と Bernoulli の BD-agreement（12 条件の平均 ± 標準偏差）。"""
    rows = [s for s in SCHEMES if s != "D+DZ"]
    cols = [("no_loss", "bd_rate")] + [(bern(p), "bd_agreement") for p in PS]
    best = {}
    for loss, v in cols[1:]:
        m = bd[bd.loss == loss].groupby("scheme")[v].mean().reindex(rows)
        best[loss] = m.idxmax()
    lines = [r"\begin{tabular}{lrrrr}", r"\Hline",
             r" & BD-rate [\%] & \multicolumn{3}{c}{BD-agreement [pt]} \\",
             r"Method & No loss & $p = 0.01$ & $p = 0.05$ & $p = 0.1$ \\", r"\hline"]
    for s in rows:
        cells = []
        for loss, v in cols:
            x = bd[(bd.loss == loss) & (bd.scheme == s)][v]
            n = int(x.notna().sum())
            c = num(x.mean()) if n else "--"
            if best.get(loss) == s:
                c = rf"\textbf{{{c}}}"
            c += f" $\\pm$ {x.std(ddof=1):.1f}"
            if n < len(x):
                c += f" ({n}/{len(x)})"
            cells.append(c)
        lines.append(f"{s} & " + " & ".join(cells) + r" \\")
    lines += [r"\Hline", r"\end{tabular}"]
    return "\n".join(lines)


def table_bd_per_setting(bd: pd.DataFrame, p: float = 0.1) -> str:
    """行 = 条件、列 = 方式の BD-agreement（Bernoulli、ロス率 p）。各行の最大を太字にする。"""
    shown = ["F+Sym", "D+DZ+FEC25", "D+DZ+G5", "D+DZ+RPS", "D+DZ+RPS3", "SDC", "SDC3"]
    t = bd[bd.loss == bern(p)].pivot_table(index="model", columns="scheme", values="bd_agreement")[shown]
    order = list(dict.fromkeys(bd.model))  # bd_vs_D+DZ.csv は論文の表の順に並んでいる
    lines = [r"\begin{tabular}{l" + "r" * len(shown) + "}", r"\Hline",
             "Setting & " + " & ".join(shown) + r" \\", r"\hline"]
    for m in order:
        r = t.loc[m]
        cells = [rf"\textbf{{{num(v)}}}" if v == r.max() else num(v) for v in r]
        lines.append(f"{m} & " + " & ".join(cells) + r" \\")
    lines += [r"\Hline", r"\end{tabular}"]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=None, help="出力先（既定は <run_dir>/thesis）")
    args = ap.parse_args()
    out = args.out or args.run_dir / "thesis"
    out.mkdir(parents=True, exist_ok=True)
    df, gop, bd = load(args.run_dir)
    plot_agreement_vs_loss(df, out)
    plot_burst_length(bd, out)
    plot_gop_curve(gop, out)
    plot_rate_vs_agreement(df, out)
    plot_packets(df, bd, out)
    tex = ("% thesis_figures.py が作る表（手で直さない）\n"
           "% BD 値の表（方式 x 損失条件）\n" + table_bd(bd) + "\n\n"
           "% 条件ごとの BD-agreement（Bernoulli, p = 0.1）\n" + table_bd_per_setting(bd) + "\n")
    (out / "res_tables.tex").write_text(tex)
    print(f"wrote {out / 'res_tables.tex'}")


if __name__ == "__main__":
    main()
