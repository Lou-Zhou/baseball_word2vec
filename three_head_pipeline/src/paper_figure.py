"""Architecture figure for an academic paper: compact, serif, vector output, no title.

    python src/paper_figure.py                                    # sizes from runs/sequential_no_side/2025
    python src/paper_figure.py --run models/sequential/2025 --width 3.4   # single-column width

Layer sizes, loss weights and the pitch-input count are read from the run, so the figure
matches the trained model. Writes a PDF (for LaTeX), plus PNG and SVG, and prints a
suggested caption. The figure has no title: the caption carries it.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from model import load_checkpoint
from paths import ROOT, run_config

INK, MUTED, EDGE = "#111111", "#555555", "#333333"
EMB_FACE, EMB_EDGE = "#dce7f5", "#1f4e8c"     # the learned embeddings: the one shaded element
HEAD_FACE = "#f2f2f2"
plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 8,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})


def box(ax, x, y, w, h, title, sub=None, face="white", edge=EDGE, lw=0.8, color=INK, size=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                facecolor=face, edgecolor=edge, linewidth=lw, zorder=2))
    if sub:
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=size, color=color, zorder=3)
        ax.text(x + w / 2, y + h * 0.29, sub, ha="center", va="center", fontsize=6.8, color=MUTED,
                linespacing=1.15, zorder=3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=size, color=color, zorder=3)


def arrow(ax, start, end, color=EDGE, lw=0.8):
    ax.annotate("", xy=end, xytext=start, zorder=1.5,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=7))


def chain(width, hidden, out):
    return r"$\rightarrow$".join(str(s) for s in [width, *hidden, out])


def draw(config, pitch_inputs, width_in):
    d = config["embedding_dim"]
    P = len(pitch_inputs)
    W = 2 * d + 12 + P
    lc, lv = config["contact_weight"], config["value_weight"]
    value_hidden = config["value_hidden"]
    value_desc = ("linear, " if not value_hidden else "MLP, ") + chain(2 * d, value_hidden, 1)
    target = "PA wOBA" if config.get("value_target") == "woba" else "PA xwOBA"
    hand = "pitcher hand" if "batter_bats_right" not in pitch_inputs else "handedness"

    fig = plt.figure(figsize=(7.0, 3.15))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 14), ax.set_ylim(0, 6.3), ax.axis("off")

    rows = {"b": 4.35, "p": 3.25, "c": 2.15, "x": 1.05}   # bottom of each input row
    h = 0.8

    # learned parameters region
    ax.add_patch(FancyBboxPatch((2.55, 3.1), 2.9, 2.2, boxstyle="round,pad=0,rounding_size=0.1",
                                facecolor="none", edgecolor=EMB_EDGE, linewidth=0.7, linestyle=(0, (3, 2)),
                                zorder=0.5))
    ax.text(4.0, 5.42, "learned embedding tables", ha="center", va="bottom", fontsize=7, color=EMB_EDGE,
            style="italic")

    # inputs and encodings
    inputs = [("b", "Batter ID $b$", None), ("p", "Pitcher ID $p$", None),
              ("c", "Count $c$", "balls, strikes"),
              ("x", r"Pitch $\mathbf{x}$", f"speed, spin, movement,\nlocation, {hand}")]
    for key, title, sub in inputs:
        box(ax, 0.1, rows[key], 2.0, h, title, sub)
    box(ax, 2.7, rows["b"], 2.6, h, r"$\mathbf{e}_b = E_B[b] \in \mathbb{R}^{%d}$" % d,
        face=EMB_FACE, edge=EMB_EDGE, lw=1.1)
    box(ax, 2.7, rows["p"], 2.6, h, r"$\mathbf{e}_p = E_P[p] \in \mathbb{R}^{%d}$" % d,
        face=EMB_FACE, edge=EMB_EDGE, lw=1.1)
    box(ax, 2.7, rows["c"], 2.6, h, r"one-hot $\in \{0,1\}^{12}$")
    box(ax, 2.7, rows["x"], 2.6, h, r"standardized $\tilde{\mathbf{x}} \in \mathbb{R}^{%d}$" % P)
    for key in rows:
        y = rows[key] + h / 2
        arrow(ax, (2.1, y), (2.7, y))

    # concatenation
    ax.add_patch(FancyBboxPatch((6.05, rows["x"]), 0.42, rows["b"] + h - rows["x"],
                                boxstyle="round,pad=0,rounding_size=0.06", facecolor=HEAD_FACE,
                                edgecolor=EDGE, linewidth=0.8, zorder=2))
    ax.text(6.26, (rows["x"] + rows["b"] + h) / 2,
            r"concatenate  $\mathbf{z} = [\mathbf{e}_b;\, \mathbf{e}_p;\, \mathbf{c};\, \tilde{\mathbf{x}}] \in \mathbb{R}^{%d}$" % W,
            rotation=90, ha="center", va="center", fontsize=7.5, zorder=3)
    for key in rows:
        y = rows[key] + h / 2
        arrow(ax, (5.3, y), (6.05, y))

    # value head taps the two embeddings only
    tap_x, top_y = 5.65, 5.85
    yb, yp = rows["b"] + h / 2, rows["p"] + h / 2
    ax.plot([tap_x, tap_x], [yp, top_y], color=EMB_EDGE, lw=0.9, zorder=1.6)
    ax.plot([tap_x], [yb], "o", ms=2.6, color=EMB_EDGE, zorder=3)
    ax.plot([tap_x], [yp], "o", ms=2.6, color=EMB_EDGE, zorder=3)
    arrow(ax, (tap_x, top_y), (7.05, top_y), color=EMB_EDGE, lw=0.9)
    ax.text(6.35, top_y + 0.08, r"$[\mathbf{e}_b;\, \mathbf{e}_p]$", ha="center", va="bottom", fontsize=7.5,
            color=EMB_EDGE)

    # heads and objectives
    heads = [
        (5.45, "Value head $g$", value_desc,
         r"$\hat{v}$: " + target, r"MSE, PA-ending pitches", r"$\mathcal{L}_{\mathrm{val}}$"),
        (3.25, "Outcome head $f$", f"MLP, {chain(W, config['hidden'], 10)}",
         r"$\hat{\mathbf{p}} \in \Delta^{9}$: 10 pitch outcomes", "cross-entropy, all pitches",
         r"$\mathcal{L}_{\mathrm{out}}$"),
        (1.75, "Contact head $h$", f"MLP, {chain(W, config['contact_hidden'], 2)}",
         "exit velocity, launch angle", "MSE, balls in play", r"$\mathcal{L}_{\mathrm{con}}$"),
    ]
    for y, title, sub, out, loss_desc, loss_sym in heads:
        y0 = y - h / 2
        box(ax, 7.05, y0, 3.0, h, title, sub, face=HEAD_FACE)
        box(ax, 10.65, y0, 3.25, h, out, f"{loss_desc}  " + loss_sym, size=8)
        arrow(ax, (10.05, y), (10.65, y))
    for y in (3.25, 1.75):
        arrow(ax, (6.47, y), (7.05, y))

    # total loss
    ax.add_patch(FancyBboxPatch((0.1, 0.12), 13.8, 0.55, boxstyle="round,pad=0,rounding_size=0.06",
                                facecolor="white", edgecolor=EDGE, linewidth=0.8, zorder=2))
    ax.text(7.0, 0.395,
            r"$\mathcal{L} = \mathcal{L}_{\mathrm{out}} + \lambda_c\,\mathcal{L}_{\mathrm{con}}"
            r" + \lambda_v\,\mathcal{L}_{\mathrm{val}}$,   "
            rf"$\lambda_c = {lc:.2f}$,  $\lambda_v = {lv:.2f}$;   "
            r"gradients update the heads and $E_B$, $E_P$ jointly",
            ha="center", va="center", fontsize=8.5, zorder=3)

    if width_in != 7.0:
        fig.set_size_inches(width_in, width_in * 3.15 / 7.0)
    return fig, d, P, W, lc, lv, target


def main(argv=None):
    default_run = ROOT / "runs/sequential_no_side/2025"
    if not (default_run / "model.pt").exists():
        default_run = ROOT / "models/sequential/2025"
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, default=default_run, help="Run whose config and checkpoint to draw")
    parser.add_argument("--output", type=Path, default=ROOT / "figures/architecture_paper.pdf")
    parser.add_argument("--width", type=float, default=7.0, help="Figure width in inches (7 = two-column page)")
    parser.add_argument("--dpi", type=int, default=600, help="Resolution of the PNG copy")
    args = parser.parse_args(argv)

    _, preprocessor, _, _ = load_checkpoint(args.run / "model.pt")
    fig, d, P, W, lc, lv, target = draw(run_config(args.run), preprocessor.pitch_inputs, args.width)
    out = args.output.with_suffix(".pdf")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    fig.savefig(out.with_suffix(".png"), dpi=args.dpi, facecolor="white")
    fig.savefig(out.with_suffix(".svg"), facecolor="white")
    plt.close(fig)
    print(f"Wrote {out}, {out.with_suffix('.png')} and {out.with_suffix('.svg')}\n")
    print("Suggested caption:\n"
          f"Three-head network. Batter and pitcher IDs index learned embedding tables E_B and E_P "
          f"(d = {d}, shaded). The outcome and contact heads read the concatenation of both embeddings, "
          f"a one-hot count and {P} standardized pitch features ({W} inputs); the value head reads only "
          f"[e_b; e_p], so a batter's run value must be carried by his embedding. The heads are trained "
          f"jointly on one season of pitches with L = L_out + {lc:.2f} L_con + {lv:.2f} L_val.")


if __name__ == "__main__":
    main()
