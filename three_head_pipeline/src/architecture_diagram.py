"""Slide-ready diagram of the three-head network, with the learned embeddings highlighted.

    python src/architecture_diagram.py                                  # sizes from models/sequential/2025
    python src/architecture_diagram.py --run runs/2024_tuned --output figures/arch_2024.png

Layer sizes and loss weights are read from the run's config.json, so the picture matches
the trained model. Writes a 16:9 PNG (default 300 dpi, sized for a full Google Slides
slide) and an SVG next to it.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

from model import load_checkpoint
from paths import ROOT, run_config

INK, MUTED, LINE = "#1d1d1b", "#6b6a66", "#c9c6bf"
NEUTRAL_FACE, HEAD_FACE, HEAD_EDGE = "#f3f2ee", "#eaf1fa", "#2a78d6"
ACCENT, ACCENT_FACE, ACCENT_BAND = "#e0602a", "#fdeee6", "#fff6f0"
plt.rcParams["font.family"] = ["Segoe UI", "Arial", "DejaVu Sans"]


def box(ax, x, y, w, h, title, sub=None, face=NEUTRAL_FACE, edge=LINE, lw=1.2, title_color=INK, size=13):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                facecolor=face, edgecolor=edge, linewidth=lw, zorder=2))
    if sub:
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=size, fontweight="bold",
                color=title_color, zorder=3)
        ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", fontsize=9.5, color=MUTED,
                linespacing=1.25, zorder=3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=size, fontweight="bold",
                color=title_color, zorder=3)


def arrow(ax, start, end, color=MUTED, lw=1.4, rad=0.0):
    ax.annotate("", xy=end, xytext=start, zorder=1.5,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=0, shrinkB=0,
                                mutation_scale=13, connectionstyle=f"arc3,rad={rad}"))


def vector_cells(ax, x, y, w, n, seed):
    """A row of n small cells standing for the learned numbers."""
    values = np.random.default_rng(seed).uniform(0.15, 1.0, n)
    cell = w / n
    for i, v in enumerate(values):
        ax.add_patch(Rectangle((x + i * cell, y), cell * 0.86, 0.2, facecolor=ACCENT, alpha=v,
                               edgecolor="none", zorder=3))


def layers_text(width, hidden, out):
    return " → ".join(str(s) for s in [width, *hidden, out])


def draw(config, output, pitch_inputs):
    E = config["embedding_dim"]
    P = len(pitch_inputs)
    hands = "handedness" if "batter_bats_right" in pitch_inputs else "pitcher's hand"
    width = 2 * E + 12 + P
    hidden, contact_hidden, value_hidden = config["hidden"], config["contact_hidden"], config["value_hidden"]
    cw, vw = config["contact_weight"], config["value_weight"]
    value_layers = ("linear, " if not value_hidden else "") + layers_text(2 * E, value_hidden, 1)
    value_label = "PA wOBA" if config.get("value_target") == "woba" else "PA expected wOBA"

    fig = plt.figure(figsize=(13.333, 7.5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 16), ax.set_ylim(0, 9), ax.axis("off")

    ax.text(0.4, 8.5, "How the batter embeddings are learned", fontsize=24, fontweight="bold", color=INK, va="center")
    ax.text(0.4, 8.0, "One network predicts every pitch of a season through three heads. Every head's error flows back "
            "into the shared player vectors; after training, the batter table is the product.",
            fontsize=12, color=MUTED, va="center")

    # ---- learned-embedding band ----
    ax.add_patch(FancyBboxPatch((3.05, 3.6), 3.5, 3.45, boxstyle="round,pad=0,rounding_size=0.18",
                                facecolor=ACCENT_BAND, edgecolor=ACCENT, linewidth=1.6, linestyle=(0, (5, 3)),
                                zorder=0.5))
    ax.text(3.25, 6.78, "LEARNED EMBEDDINGS", fontsize=11, fontweight="bold", color=ACCENT, va="center")

    # ---- inputs (column 1) and their encodings (column 2) ----
    rows = [(5.15, "Batter", "player ID"), (3.85, "Pitcher", "player ID"),
            (2.5, "Count", "balls and strikes"), (1.2, "Pitch", f"velocity, spin, movement,\nlocation, {hands}")]
    for y, title, sub in rows:
        box(ax, 0.4, y, 2.3, 1.0, title, sub)
    for y, who, seed in ((5.15, "Batter", 1), (3.85, "Pitcher", 2)):
        ax.add_patch(FancyBboxPatch((3.25, y), 3.1, 1.0, boxstyle="round,pad=0,rounding_size=0.12",
                                    facecolor=ACCENT_FACE, edgecolor=ACCENT, linewidth=2, zorder=2))
        ax.text(4.8, y + 0.7, f"{who} embedding", ha="center", va="center", fontsize=13, fontweight="bold",
                color=ACCENT, zorder=3)
        ax.text(4.8, y + 0.47, f"{E} learned numbers per {who.lower()}", ha="center", va="center", fontsize=9.5,
                color=INK, zorder=3)
        vector_cells(ax, 3.45, y + 0.12, 2.7, E, seed)
        arrow(ax, (2.7, y + 0.5), (3.25, y + 0.5), color=ACCENT, lw=1.8)
    box(ax, 3.25, 2.5, 3.1, 1.0, "One-hot", "12 counts")
    box(ax, 3.25, 1.2, 3.1, 1.0, "Standardized", f"{P} pitch features")
    for y in (3.0, 1.7):
        arrow(ax, (2.7, y), (3.25, y))

    # ---- concatenation ----
    ax.add_patch(FancyBboxPatch((7.0, 1.2), 0.6, 4.95, boxstyle="round,pad=0,rounding_size=0.1",
                                facecolor="#5d5b56", edgecolor="none", zorder=2))
    ax.text(7.3, 3.675, f"Concatenate · {width} inputs", rotation=90, ha="center", va="center", fontsize=11.5,
            color="white", fontweight="bold", zorder=3)
    for y, color in ((5.65, ACCENT), (4.35, ACCENT), (3.0, MUTED), (1.7, MUTED)):
        arrow(ax, (6.35, y), (7.0, y), color=color, lw=1.8 if color == ACCENT else 1.4)

    # ---- heads and their targets ----
    heads = [
        (6.85, 0.95, "Value head", f"batter + pitcher vectors only · {value_layers}",
         value_label, f"MSE × {vw:.2f} · pitches that end\na plate appearance"),
        (4.15, 1.4, "Outcome head", f"{layers_text(width, hidden, 10)} · ReLU, dropout",
         "10 pitch outcomes", "ball, called strike, whiff, foul, HBP,\nout, 1B, 2B, 3B, HR\ncross-entropy · every pitch"),
        (1.9, 1.1, "Contact head", f"{layers_text(width, contact_hidden, 2)} · ReLU, dropout",
         "Exit velocity, launch angle", f"MSE × {cw:.2f} · balls in play"),
    ]
    for y, h, title, sub, out_title, out_sub in heads:
        box(ax, 8.4, y, 3.7, h, title, sub, face=HEAD_FACE, edge=HEAD_EDGE, lw=1.5, title_color=HEAD_EDGE)
        box(ax, 12.65, y, 2.95, h, out_title, out_sub, face="white", edge=LINE, size=12)
        arrow(ax, (12.1, y + h / 2), (12.65, y + h / 2))
    arrow(ax, (7.6, 4.85), (8.4, 4.85))
    arrow(ax, (7.6, 2.45), (8.4, 2.45))
    # the value head reads the two embeddings directly, skipping the pitch inputs
    arrow(ax, (6.35, 5.95), (8.4, 7.45), color=ACCENT, lw=1.8, rad=-0.18)
    arrow(ax, (6.35, 4.75), (8.4, 7.15), color=ACCENT, lw=1.8, rad=-0.22)
    ax.text(10.25, 6.45, "sees nothing but the two vectors, so production\nhas to live in the batter embedding",
            ha="center", va="center", fontsize=9, color=ACCENT, style="italic")

    # ---- loss ----
    ax.add_patch(FancyBboxPatch((0.4, 0.25), 15.2, 0.62, boxstyle="round,pad=0,rounding_size=0.12",
                                facecolor=NEUTRAL_FACE, edgecolor=LINE, linewidth=1.2, zorder=2))
    ax.text(8.0, 0.56, f"Training loss = outcome cross-entropy + {cw:.2f} × contact MSE + {vw:.2f} × value MSE"
            "   →   backpropagation updates the heads and the embeddings together",
            ha="center", va="center", fontsize=11.5, color=INK, zorder=3)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=args_dpi, facecolor="white")
    fig.savefig(output.with_suffix(".svg"), facecolor="white")
    plt.close(fig)


args_dpi = 300


def main(argv=None):
    global args_dpi
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, default=ROOT / "models/sequential/2025", help="Run whose config to draw")
    parser.add_argument("--output", type=Path, default=ROOT / "figures/architecture.png")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args(argv)
    args_dpi = args.dpi
    _, preprocessor, _, _ = load_checkpoint(args.run / "model.pt")
    draw(run_config(args.run), args.output, preprocessor.pitch_inputs)
    print(f"Wrote {args.output} and {args.output.with_suffix('.svg')}")


if __name__ == "__main__":
    main()
