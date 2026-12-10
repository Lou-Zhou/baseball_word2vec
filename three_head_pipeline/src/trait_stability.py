"""Year-to-year stability of the trait directions (HR%, K%, BB%, bats left) in the shared sequential space.

    python src/trait_stability.py                          # runs/sequential, every season folder
    python src/trait_stability.py --runs models/sequential

For every season the HR%, K%, BB% and handedness directions are fit exactly as in
trait_explorer.py (ridge regression and group difference, on batters with at least
--min-pitches training pitches). Then, for each pair of consecutive seasons:

  Direction stability     cosine between the direction fit in year t and in year t+1.
                          The seasons share one space, so a stable concept keeps pointing
                          the same way. Two random 32-d directions give about 0 +- 0.18.
  Transfer                year t's direction applied to year t+1's vectors: correlation
                          with year t+1's stat (compare: year t+1's own direction, held out).
  Batter stability        batters with at least --min-pitches in both years:
                            stat         r(stat in t, stat in t+1)
                            embedding    r(position along year t's direction in t, in t+1)
                            emb -> next  r(position in t, stat in t+1)
                          "emb -> next" vs "stat" asks whether the vector predicts next
                          year's stat better than the stat itself does.

Writes <runs>/trait_stability/: report.md, pairs.csv, cosines.csv, stability.png.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from batter_neighbors import batter_profiles
from paths import ROOT, run_data_paths
from trait_explorer import TRAITS, direction, held_out_r, ridge_penalty

METHODS = ("ridge", "group")
SHORT = {"hr_pct": "HR%", "k_pct": "K%", "bb_pct": "BB%", "lefty": "Bats left"}
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK_2, GRID = "#1d1d1b", "#5f5e5a", "#e4e2dc"


def season_table(run_dir):
    """(batter table with trait stats, centered vectors) for one season folder."""
    paths = run_data_paths(run_dir)
    raw = pd.concat([pd.read_parquet(p, columns=["batter", "stand", "events"]) for p in paths], ignore_index=True)
    emb = pd.read_csv(run_dir / "batter_embeddings.csv")
    dims = [c for c in emb.columns if c.startswith("dim_")]
    right = raw.groupby("batter").stand.apply(lambda s: s.eq("R").mean()).rename("right_share")
    hr = raw.loc[raw.events.notna()].groupby("batter").events.apply(lambda e: e.eq("home_run").mean()).rename("hr_pct")
    table = (emb.set_index("mlbam_id")
                .join(batter_profiles(paths).set_index("mlbam_id")[["k_pct", "bb_pct"]])
                .join(hr).join(right))
    table["lefty"] = np.where(table.right_share < 0.05, 1.0, np.where(table.right_share > 0.95, 0.0, np.nan))
    X = table[dims].to_numpy(dtype=np.float64)
    Xc = X - np.average(X, axis=0, weights=table.train_pitches)
    return table, pd.DataFrame(Xc, index=table.index)


def fit_directions(table, Xc, min_pitches, folds, seed):
    out = {}
    for trait in TRAITS:
        ok = (table.train_pitches >= min_pitches) & table[trait].notna()
        X, y = Xc.loc[ok].to_numpy(), table.loc[ok, trait].to_numpy()
        binary = trait == "lefty"
        penalty = ridge_penalty(X, (y - y.mean()) / y.std(), folds, seed)
        for method in METHODS:
            u, _ = direction(X, y, method, binary, penalty)
            out[trait, method] = {"u": u, "held_out_r": held_out_r(X, y, method, binary, penalty, folds, seed)}
    return out


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def plot(pairs, cosines, path):
    plt.rcParams["font.family"] = ["Segoe UI", "Arial", "DejaVu Sans"]
    labels = [f"{a % 100:02d}→{b % 100:02d}" for a, b in zip(pairs.season.unique(), pairs.next_season.unique())]
    fig, axes = plt.subplots(2, 4, figsize=(13.333, 7.5), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.83, bottom=0.08, hspace=0.62, wspace=0.12)
    x = np.arange(len(labels))
    rows = [
        ("Does the direction keep pointing the same way?  Cosine between consecutive seasons' directions",
         lambda t: [(cosines.query("trait == @t and method == 'ridge'").cosine.to_numpy(), BLUE, "Ridge direction"),
                    (cosines.query("trait == @t and method == 'group'").cosine.to_numpy(), AQUA, "Group-difference direction")]),
        ("Do batters keep their place?  Year-to-year correlation for the same batters",
         lambda t: [(pairs.query("trait == @t and method == 'ridge'").r_embedding.to_numpy(), BLUE,
                     "Position along the ridge direction"),
                    (pairs.query("trait == @t and method == 'ridge'").r_stat.to_numpy(), ORANGE, "The actual stat")]),
    ]
    for row, (title, series_for) in enumerate(rows):
        fig.text(0.07, 0.905 if row == 0 else 0.445, title, fontsize=12.5, fontweight="bold", color=INK)
        for col, trait in enumerate(TRAITS):
            ax = axes[row, col]
            for values, color, name in series_for(trait):
                ax.plot(x, values, color=color, lw=2, marker="o", ms=6.5, mec="white", mew=1.5, label=name, zorder=3)
            ax.set_title(SHORT[trait], fontsize=11.5, color=INK, loc="left")
            ax.set_xticks(x, labels, fontsize=9.5, color=INK_2)
            ax.set_ylim(0, 1.02), ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
            ax.tick_params(axis="y", labelsize=9.5, colors=INK_2, length=0)
            ax.tick_params(axis="x", length=0)
            ax.grid(axis="y", color=GRID, lw=0.8), ax.set_axisbelow(True)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color(GRID)
        axes[row, 0].legend(loc="lower left", fontsize=9.5, frameon=False, handlelength=1.6)
        axes[row, 0].set_ylabel("cosine" if row == 0 else "correlation (r)", fontsize=10, color=INK_2)
    fig.text(0.07, 0.955, "How stable are the trait directions from season to season?", fontsize=17,
             fontweight="bold", color=INK)
    fig.text(0.07, 0.022, "Sequential 2022–2026 model (one shared embedding space). Batters with 1,000+ training "
             "pitches; bottom row uses batters who qualify in both seasons. Two random directions have cosine ≈ 0.",
             fontsize=9, color=INK_2)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs/sequential", help="Folder of season folders")
    parser.add_argument("--min-pitches", type=int, default=1000)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    seasons = sorted(int(p.name) for p in args.runs.iterdir() if p.name.isdigit() and (p / "model.pt").exists())
    data, dirs = {}, {}
    for season in seasons:
        table, Xc = season_table(args.runs / str(season))
        data[season] = (table, Xc)
        dirs[season] = fit_directions(table, Xc, args.min_pitches, args.folds, args.seed)
        print(f"{season}: {int((table.train_pitches >= args.min_pitches).sum())} batters with {args.min_pitches}+ pitches")

    pair_rows, cos_rows = [], []
    for season, nxt in zip(seasons, seasons[1:]):
        (t0, X0), (t1, X1) = data[season], data[nxt]
        both = (t0.index[t0.train_pitches >= args.min_pitches]
                .intersection(t1.index[t1.train_pitches >= args.min_pitches]))
        for trait in TRAITS:
            for method in METHODS:
                u0, u1 = dirs[season][trait, method]["u"], dirs[nxt][trait, method]["u"]
                cos_rows.append({"trait": trait, "method": method, "season": season, "next_season": nxt,
                                 "cosine": float(u0 @ u1), "cosine_vs_first": float(dirs[seasons[0]][trait, method]["u"] @ u1)})
                ok1 = (t1.train_pitches >= args.min_pitches) & t1[trait].notna()
                ids = both[t0.loc[both, trait].notna().to_numpy() & t1.loc[both, trait].notna().to_numpy()]
                p0, p1 = X0.loc[ids].to_numpy() @ u0, X1.loc[ids].to_numpy() @ u0
                s0, s1 = t0.loc[ids, trait].to_numpy(), t1.loc[ids, trait].to_numpy()
                pair_rows.append({
                    "trait": trait, "method": method, "season": season, "next_season": nxt, "batters": len(ids),
                    "transfer_r": corr(X1.loc[ok1].to_numpy() @ u0, t1.loc[ok1, trait]),
                    "own_held_out_r": dirs[nxt][trait, method]["held_out_r"],
                    "r_stat": corr(s0, s1), "r_embedding": corr(p0, p1), "r_embedding_to_next_stat": corr(p0, s1),
                })
    pairs, cosines = pd.DataFrame(pair_rows), pd.DataFrame(cos_rows)

    out = args.runs / "trait_stability"
    out.mkdir(exist_ok=True)
    pairs.to_csv(out / "pairs.csv", index=False)
    cosines.to_csv(out / "cosines.csv", index=False)
    plot(pairs, cosines, out / "stability.png")

    fmt = lambda v: f"{v:.2f}"
    summary = (pairs.merge(cosines, on=["trait", "method", "season", "next_season"])
                    .groupby(["trait", "method"], sort=False)
                    [["cosine", "transfer_r", "own_held_out_r", "r_stat", "r_embedding", "r_embedding_to_next_stat"]]
                    .mean().reset_index())
    summary["trait"] = summary.trait.map(SHORT)
    report = [
        "# Year-to-year stability of the trait directions", "",
        f"Seasons {seasons[0]}–{seasons[-1]} from `{args.runs.as_posix()}`; batters with {args.min_pitches}+ training "
        "pitches. Averages over consecutive season pairs (per-pair values in pairs.csv and cosines.csv).", "",
        "| Trait | Method | Direction cosine t→t+1 | Transfer r | Own held-out r | Stat r t→t+1 | "
        "Embedding position r t→t+1 | Embedding t → stat t+1 |",
        "|---|---|---|---|---|---|---|---|",
        *[f"| {r.trait} | {r.method} | {fmt(r.cosine)} | {fmt(r.transfer_r)} | {fmt(r.own_held_out_r)} | "
          f"{fmt(r.r_stat)} | {fmt(r.r_embedding)} | {fmt(r.r_embedding_to_next_stat)} |" for r in summary.itertuples()],
        "", "![stability](stability.png)", "",
    ]
    (out / "report.md").write_text("\n".join(report), encoding="utf-8")
    print("\n" + summary.to_string(index=False, float_format=fmt))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
