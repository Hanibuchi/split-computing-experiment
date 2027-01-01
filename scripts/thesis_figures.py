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
    app_tables.tex              付録の表（ロスなしの条件ごとの BD-rate，各損失条件の条件ごとの BD-agreement）
    per_setting.md              全ての損失条件・方式の条件ごとの BD-rate / BD-agreement（GitHub で読む用）

例:
    python scripts/thesis_figures.py results/packet_loss_ucf101_thesis          # 公開している結果から作る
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

# 本文の比較手法（04_setup の表と同じ順）。D+Sym（dead-zone 量子化の効果を見る対照）は卒論の比較に要らないので外した
SCHEMES = ["F+Sym", "D+DZ", "D+DZ+FEC10", "D+DZ+FEC25", "D+DZ+G10", "D+DZ+G5",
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


# 本文の図の方式ごとの見た目。全ての図で同じものを使う。
# 同じ系統の方式は同じ色にし，2 つ目の変種（パリティや GoP，d = 3）は破線で分ける。
# 実験の確認用の SCHEME_STYLE（packet_loss_plot.py）とは別に持つ。
THESIS_STYLE = {
    "F+Sym": {"color": "#2a78d6", "marker": "o"},
    "D+DZ": {"color": "#eda100", "marker": "D"},
    "D+DZ+FEC10": {"color": "#546e7a", "marker": "h", "linestyle": "--"},
    "D+DZ+FEC25": {"color": "#546e7a", "marker": "p"},
    "D+DZ+G10": {"color": "#8d6e63", "marker": "<", "linestyle": "--"},
    "D+DZ+G5": {"color": "#8d6e63", "marker": ">"},
    "D+DZ+RPS": {"color": "#5c6bc0", "marker": "X"},
    "D+DZ+RPS3": {"color": "#5c6bc0", "marker": "*", "linestyle": "--"},
    "SDC": {"color": "#b71c1c", "marker": "P"},
    "SDC3": {"color": "#b71c1c", "marker": "*", "linestyle": "--"},
}
LEGEND_NCOL = 6  # 凡例の列数。全ての図で同じにする

# 卒論の条件の略称（04_setup の表と同じ）。モデル名の略と分割点の名前（features.n は Fn，layern は Ln）を組み合わせる。
# 実験の確認用の略称（芝らの表記。S は split point）とは違うので，ここで読み替える
THESIS_LABEL = {
    "Eff-S3": "Eff-F3", "Eff-S4": "Eff-F4", "Eff-S6": "Eff-F6",
    "VGG-9": "VGG-F9", "VGG-16": "VGG-F16", "VGG-23": "VGG-F23",
    "MN-S4": "MN-F4", "MN-S14": "MN-F14", "MN-S17": "MN-F17",
}


def style(s: str) -> dict:
    return {"linestyle": "-", **THESIS_STYLE.get(s, SCHEME_STYLE.get(s, {}))}


def legend_top(fig: plt.Figure, handles: list) -> None:
    """凡例を図の上に置く。SCHEMES の順に左から右へ（行ごとに）読めるように並べる。

    matplotlib の凡例は列ごとに埋まるので，行ごとに読める順に並べ替えて渡す。
    """
    n, ncol = len(handles), min(LEGEND_NCOL, len(handles))
    nrow = -(-n // ncol)
    blank = plt.Line2D([], [], linestyle="none", label=" ")  # 最後の行の空き
    ordered = [handles[r * ncol + c] if r * ncol + c < n else blank for c in range(ncol) for r in range(nrow)]
    fig.legend(handles=ordered, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, 1.0))


def legend_below(fig: plt.Figure, schemes: list[str]) -> None:
    """方式の凡例を図の上にまとめて置く（全パネルで共通）。"""
    legend_top(fig, [plt.Line2D([], [], **style(s), label=s) for s in schemes])


def save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def load(run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(run_dir / "results.csv")
    df["cond"] = [condition_label(m, s) for m, s in zip(df.model, df.split_point)]
    df["num_elements"] = df.feature_shape.map(lambda s: math.prod(int(v) for v in str(s).split("x")))
    df["bpe"] = df.bytes_per_frame * 8 / df.num_elements
    gop_path = run_dir / "gop_curve.csv"
    if not gop_path.exists():  # results/ に置いた公開用の結果では、大きいので圧縮してある
        gop_path = run_dir / "gop_curve.csv.gz"
    gop = pd.read_csv(gop_path)
    bd = pd.read_csv(run_dir / "figures" / "bd_vs_D+DZ.csv")
    return df, gop, bd


def bern(p: float) -> str:
    return "no_loss" if p == 0 else f"bernoulli(p={p:g})"


def gil(p: float, L: int) -> str:
    return f"gilbert(p={p:g},L={L})"


# ---------------------------------------------------------------- 図

def plot_agreement_vs_loss(df: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 3.4), sharex=True)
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
        ax.set_ylabel("Agreement\n(mean of 12 settings)")
    fig.tight_layout()
    legend_below(fig, SCHEMES)
    save(fig, out / "res_agreement_vs_loss.pdf")


def plot_burst_length(bd: pd.DataFrame, out: Path) -> None:
    shown = [s for s in SCHEMES if s not in ("D+DZ",)]
    fig, axes = plt.subplots(1, len(PS), figsize=(TEXT_WIDTH, 2.0), sharey=True)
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
    legend_below(fig, shown)
    save(fig, out / "res_burst_length.pdf")


def plot_gop_curve(gop: pd.DataFrame, out: Path, bits: int = 4) -> None:
    shown = ["F+Sym", "D+DZ", "D+DZ+FEC25", "D+DZ+G5", "D+DZ+RPS", "D+DZ+RPS3", "SDC", "SDC3"]
    losses = [("bernoulli(p=0.1)", "Bernoulli, $p = 0.1$"), (gil(0.1, 4), "Gilbert, $p = 0.1$, $L = 4$")]
    t = gop[gop.bits == bits]
    ref = t[(t.loss == "no_loss") & (t.scheme == "D+DZ")].groupby("gop_position").agreement.mean()
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.1), sharey=True)
    for ax, (loss, title) in zip(axes, losses):
        m = t[t.loss == loss].groupby(["scheme", "gop_position"]).agreement.mean()
        ax.plot(ref.index, ref.values, color="#8a8984", linewidth=0.9, linestyle=":")
        for s in shown:
            c = m[s]
            ax.plot(c.index, c.values, **style(s), markevery=(SCHEMES.index(s) % 5, 5))
        ax.set_title(f"{title}, {bits} bits")
        ax.set_xlabel("Position in GoP [frame]")
        ax.set_xlim(0, 29)
    axes[0].set_ylabel("Agreement\n(mean of 12 settings)")
    fig.tight_layout()
    handles = [plt.Line2D([], [], **style(s), label=s) for s in shown]
    handles.append(plt.Line2D([], [], color="#8a8984", linewidth=0.9, linestyle=":", label="D+DZ (no loss)"))
    legend_top(fig, handles)
    save(fig, out / "res_gop_curve.pdf")


# 送信量と一致率の図に描く方式。全て描くと線が重なって読めないので，
# 比較手法は各系統から 1 つずつ（FEC と GoP の短縮は効果の大きい方，D+DZ+RPS は d = 1）にしぼる。
# 提案手法は d = 1 の SDC と d = 3 の SDC3 の両方を描く。全方式の値は BD 値の表に載せる
RATE_SCHEMES = ["F+Sym", "D+DZ", "D+DZ+FEC25", "D+DZ+G5", "D+DZ+RPS", "SDC", "SDC3"]


def plot_rate_vs_agreement(df: pd.DataFrame, out: Path) -> None:
    losses = [("no_loss", "No loss"), (bern(0.05), "Bernoulli, $p = 0.05$"), (bern(0.1), "Bernoulli, $p = 0.1$")]
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 2.3), sharey=True)
    for ax, (loss, title) in zip(axes, losses):
        g = df[df.loss == loss].groupby(["scheme", "bits"]).agg(bpe=("bpe", "mean"), agreement=("agreement", "mean"))
        for s in RATE_SCHEMES:
            c = g.loc[s].sort_index()
            ax.plot(c.bpe, c.agreement, **style(s))
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_title(title)
        ax.set_xlabel("Data size [bit / element]")
    axes[0].set_ylabel("Agreement\n(mean of 12 settings)")
    fig.tight_layout()
    legend_below(fig, RATE_SCHEMES)
    save(fig, out / "res_rate_vs_agreement.pdf")


def plot_packets(df: pd.DataFrame, bd: pd.DataFrame, out: Path, bits: int = 4) -> None:
    """横軸 = D+DZ の 1 フレームあたりのパケット数（ロスなし、bits ビット）。"""
    ppf = df[(df.scheme == "D+DZ") & (df.loss == "no_loss") & (df.bits == bits)].set_index("cond").packets_per_frame
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.2))
    ax = axes[0]
    # ロス率は方式の色と紛れないよう，黒と灰の白抜き・塗りつぶしで分ける
    for p, mk, col in [(0.05, "o", "#8a8984"), (0.1, "s", "#222222")]:
        t = bd[bd.loss == bern(p)].pivot_table(index="model", columns="scheme", values="bd_agreement")
        diff = (t["SDC"] - t["D+DZ+RPS"]).reindex(ppf.index)
        ax.scatter(ppf, diff, marker=mk, s=14, color=col, label=f"$p = {p:g}$", zorder=3)
    ax.axhline(0, color="#8a8984", linewidth=0.8)
    ax.set_ylabel("BD-agreement [pt]\nSDC $-$ D+DZ+RPS")
    ax.legend(loc="upper left", frameon=False)
    ax = axes[1]
    t = df[(df.loss == bern(0.1)) & (df.bits == bits)].pivot_table(index="cond", columns="scheme",
                                                                     values="bytes_per_frame")
    for s in ["D+DZ+RPS", "D+DZ+RPS3", "SDC", "SDC3"]:  # SCHEMES の順
        ax.scatter(ppf, (t[s] / t["D+DZ"]).reindex(ppf.index), marker=style(s)["marker"], s=16,
                   color=style(s)["color"], label=s, zorder=3)
    ax.axhline(1, color="#8a8984", linewidth=0.8)
    ax.set_ylabel(f"Data size / D+DZ\n($p = 0.1$, {bits} bits)")
    ax.legend(loc="upper left")
    for ax in axes:
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(f"Packets per frame of D+DZ ({bits} bits)")
    fig.tight_layout(w_pad=2.5)
    save(fig, out / "res_packets.pdf")


# ---------------------------------------------------------------- 表

def num(v: float) -> str:
    """符号付きの数（負号は LaTeX の数式のマイナスにする）。丸めて 0 になる負の数は +0.0 と書く。"""
    if round(v, 1) == 0:
        v = 0.0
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


def header2(name: str) -> str:
    """表の列見出し。"D+DZ+" で始まる名前は 2 行に分け，1 行の見出しと上下の中央をそろえる。"""
    if name.startswith("D+DZ+"):
        return r"\begin{tabular}[c]{@{}c@{}}D+DZ+\\" + name[len("D+DZ+"):] + r"\end{tabular}"
    return name


PER_SETTING_SCHEMES = ["F+Sym", "D+DZ+FEC25", "D+DZ+G5", "D+DZ+RPS", "D+DZ+RPS3", "SDC", "SDC3"]
# ロスがないとき，D+DZ+RPS と SDC は D+DZ と同じ（BD-rate = 0）なので，BD-rate の表には載せない
RATE_SETTING_SCHEMES = ["F+Sym", "D+DZ+FEC10", "D+DZ+FEC25", "D+DZ+G10", "D+DZ+G5"]


def table_bd_per_setting(bd: pd.DataFrame, loss: str = "bernoulli(p=0.1)", value: str = "bd_agreement",
                         shown: list[str] | None = None, raw_kb: dict | None = None) -> str:
    """行 = 条件、列 = 方式の BD 値（損失条件 loss）。各行の最も良い値（BD-agreement は最大、BD-rate は最小）を太字にする。
    求められなかった値（一致率の範囲が重ならない）は -- と書く。
    raw_kb（条件 → 量子化前の 1 フレームの中間特徴量の大きさ [KB]）を渡すと，条件名の次の列に入れる。"""
    shown = shown or PER_SETTING_SCHEMES
    t = bd[bd.loss == loss].pivot_table(index="model", columns="scheme", values=value, dropna=False)
    t = t.reindex(columns=shown)
    order = list(dict.fromkeys(bd.model))  # bd_vs_D+DZ.csv は論文の表の順に並んでいる
    raw_head = r"\begin{tabular}[c]{@{}c@{}}Raw size\\{}[KB]\end{tabular} & " if raw_kb else ""
    lines = [r"\begin{tabular}{l" + "r" * (len(shown) + bool(raw_kb)) + "}", r"\Hline",
             # 列見出しは 2 行に分けて表を本文の幅に収める（例：D+DZ+ / FEC25）。1 行の見出しと上下の中央をそろえる
             "Setting & " + raw_head + " & ".join(header2(c) for c in shown) + r" \\", r"\hline"]
    for m in order:
        r = t.loc[m]
        best = r.max() if value == "bd_agreement" else r.min()
        # 表に書く桁（小数 1 桁）で同じ値なら，どちらも太字にする
        cells = ["--" if pd.isna(v) else rf"\textbf{{{num(v)}}}" if round(v, 1) == round(best, 1) else num(v)
                 for v in r]
        raw = f"{raw_kb[m]:,.1f} & " if raw_kb else ""
        lines.append(f"{THESIS_LABEL.get(m, m)} & {raw}" + " & ".join(cells) + r" \\")
    lines += [r"\Hline", r"\end{tabular}"]
    return "\n".join(lines)


def appendix_tables(bd: pd.DataFrame) -> str:
    """付録の表：ロスなしの条件ごとの BD-rate と，Bernoulli（p = 0.01, 0.05, 0.1）・単純 Gilbert（L = 4）の条件ごとの BD-agreement。"""
    parts = ["% ロスなしの条件ごとの BD-rate [%]",
             table_bd_per_setting(bd, "no_loss", "bd_rate", RATE_SETTING_SCHEMES)]
    for p in PS:
        parts += [f"% 条件ごとの BD-agreement（Bernoulli, p = {p:g}）", table_bd_per_setting(bd, bern(p))]
    for p in PS:
        parts += [f"% 条件ごとの BD-agreement（単純 Gilbert, p = {p:g}, L = 4）", table_bd_per_setting(bd, gil(p, 4))]
    return "% thesis_figures.py が作る付録の表（手で直さない）\n" + "\n\n".join(parts) + "\n"


def per_setting_md(bd: pd.DataFrame) -> str:
    """全ての損失条件について、条件ごとの BD-rate と BD-agreement を Markdown の表にする（行 = 条件、列 = 方式）。"""
    shown = [s for s in SCHEMES if s != "D+DZ"]
    order = list(dict.fromkeys(bd.model))
    losses = [("ロスなし", "no_loss")]
    losses += [(f"Bernoulli 損失, p = {p:g}", bern(p)) for p in PS]
    losses += [(f"単純 Gilbert 損失, p = {p:g}, L = {L}", gil(p, L)) for p in PS for L in (2, 3, 4)]
    lines = ["# 条件ごとの BD-rate と BD-agreement", "",
             "`scripts/thesis_figures.py` が作る表（手で直さない）。どの値も同じ条件・損失条件の D+DZ を基準とする。",
             "BD-rate [%] は負なら送信量が少なく、BD-agreement [pt] は正なら一致率が高い。",
             "「--」は、一致率の範囲が D+DZ と重ならないなどの理由で BD-rate を求められなかったことを表す。",
             "「平均」は求められた条件だけの平均で、12 条件に満たないときは条件の数を添える。"]
    for value, title in [("bd_agreement", "BD-agreement [pt]"), ("bd_rate", "BD-rate [%]")]:
        lines += ["", f"## {title}"]
        for label, loss in losses:
            t = bd[bd.loss == loss].set_index(["model", "scheme"])[value].unstack("scheme").reindex(index=order, columns=shown)
            lines += ["", f"### {label}", "", "| 条件 | " + " | ".join(shown) + " |", "|---|" + "---:|" * len(shown)]
            for m in order:
                cells = ["--" if pd.isna(v) else f"{v:+.1f}" for v in t.loc[m]]
                lines.append(f"| {THESIS_LABEL.get(m, m)} | " + " | ".join(cells) + " |")
            cells = []
            for s in shown:
                n = int(t[s].notna().sum())
                cells.append("--" if n == 0 else f"{t[s].mean():+.1f}" + (f" ({n}/{len(t)})" if n < len(t) else ""))
            lines.append("| **平均** | " + " | ".join(cells) + " |")
    return "\n".join(lines).replace("-0.0 ", "+0.0 ") + "\n"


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
    # 量子化前の中間特徴量は float32（1 要素 4 バイト）。1 KB = 1000 バイト
    raw_kb = (df.groupby("cond").num_elements.first() * 4 / 1000).to_dict()
    tex = ("% thesis_figures.py が作る表（手で直さない）\n"
           "% BD 値の表（方式 x 損失条件）\n" + table_bd(bd) + "\n\n"
           "% 条件ごとの BD-agreement（Bernoulli, p = 0.1）\n" + table_bd_per_setting(bd, raw_kb=raw_kb) + "\n")
    (out / "res_tables.tex").write_text(tex)
    print(f"wrote {out / 'res_tables.tex'}")
    (out / "app_tables.tex").write_text(appendix_tables(bd))
    print(f"wrote {out / 'app_tables.tex'}")
    (out / "per_setting.md").write_text(per_setting_md(bd), encoding="utf-8")
    print(f"wrote {out / 'per_setting.md'}")


if __name__ == "__main__":
    main()
