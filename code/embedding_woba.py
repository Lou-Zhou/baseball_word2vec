"""How well do batter embeddings encode season wOBA and xwOBA?

Pulls each batter's season wOBA and xwOBA from the Baseball Savant leaderboard
(pybaseball statcast_batter_expected_stats) and fits a small PyTorch MLP
(WobaMLP below; edit it to change the architecture) from each run's embedding
dimensions to them, scoring every prediction out of fold (repeated k-fold
cross-validation over batters).

Pass several runs to compare embeddings side by side on the same batters, for
example a date-split run against a full-season run (train.py --split full-season).

Example (from the repository root):
    python code/embedding_woba.py --runs runs/20261116_221622 runs/<full_season_run>

Rows, for target wOBA:
  mean                  average wOBA of the other batters
  xwoba                 the batter's own season xwOBA, used as the prediction
  embedding:<run>       MLP on that run's embedding
  embedding+xwoba:<run> MLP on that run's embedding plus xwOBA (does it add anything?)
Rows, for target xwOBA:
  mean, embedding:<run> (does the embedding capture contact quality?)

Outputs go to --output-dir (default: <run>/woba for one run,
runs/woba_comparison_<timestamp> for several): report.md, metrics.csv,
predictions.csv and woba_scatter.png.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "savant"

ACTIVATIONS = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh, "silu": nn.SiLU}


# --------------------------------------------------------------------------
# Network: edit this class to customize the architecture.
# --------------------------------------------------------------------------

class WobaMLP(nn.Module):
    """Embedding (+ optional extra inputs) -> hidden layers -> one number (standardized wOBA)."""

    def __init__(self, in_features, hidden=(32,), dropout=0.0, activation="relu"):
        super().__init__()
        layers, width = [], in_features
        for size in hidden:
            layers += [nn.Linear(width, size), ACTIVATIONS[activation]()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            width = size
        layers.append(nn.Linear(width, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x).squeeze(-1)


def fit_predict(x_train, y_train, x_test, settings, seed):
    """Train a WobaMLP on one fold and predict the held-out batters.

    Inputs and target are standardized with training-fold statistics. A random
    share of the training fold (settings.inner_valid) is held out for early
    stopping; the best epoch's weights are used for the prediction.
    """
    generator = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    x_mean, x_std = x_train.mean(axis=0), x_train.std(axis=0) + 1e-8
    y_mean, y_std = y_train.mean(), y_train.std() + 1e-8
    x = torch.tensor((x_train - x_mean) / x_std, dtype=torch.float32)
    y = torch.tensor((y_train - y_mean) / y_std, dtype=torch.float32)
    x_out = torch.tensor((x_test - x_mean) / x_std, dtype=torch.float32)

    order = torch.randperm(len(y), generator=generator)
    n_valid = max(1, int(len(y) * settings.inner_valid))
    valid, train = order[:n_valid], order[n_valid:]

    model = WobaMLP(x.shape[1], settings.hidden, settings.dropout, settings.activation)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.lr, weight_decay=settings.weight_decay)
    best_loss, best_state, stale = float("inf"), None, 0
    for _ in range(settings.max_epochs):
        model.train()
        for batch in torch.randperm(len(train), generator=generator).split(settings.batch_size):
            index = train[batch]
            loss = nn.functional.mse_loss(model(x[index]), y[index])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            valid_loss = nn.functional.mse_loss(model(x[valid]), y[valid]).item()
        if valid_loss < best_loss - 1e-5:
            best_loss, stale = valid_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= settings.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return model(x_out).numpy() * y_std + y_mean


def resolve_data_path(path, run_dir):
    """Find a data file listed in a run's config, whatever folder the script runs from."""
    path = Path(path)
    candidates = [path, ROOT / path, run_dir.resolve().parents[1] / path]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not find {path}; tried {[str(c) for c in candidates]}")


def run_seasons(run_dir):
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    paths = [resolve_data_path(p, run_dir) for p in config["data"]]
    dates = pd.concat([pd.read_parquet(p, columns=["game_date"]) for p in paths]).game_date
    return set(int(year) for year in pd.to_datetime(dates).dt.year.unique())


def savant_woba(season):
    """Season PA, wOBA and xwOBA per batter from Baseball Savant, cached as CSV."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"expected_stats_{season}.csv"
    if path.exists():
        table = pd.read_csv(path)
    else:
        from pybaseball import statcast_batter_expected_stats
        table = statcast_batter_expected_stats(season, minPA=1)
        table.to_csv(path, index=False)
    table = table.rename(columns={"player_id": "mlbam_id", "est_woba": "xwoba"})
    return table.set_index("mlbam_id").loc[:, ["pa", "woba", "xwoba"]]


def cross_validated(x, y, settings):
    """Out-of-fold WobaMLP predictions for each repeat (repeats x rows)."""
    out = np.zeros((settings.repeats, len(y)))
    for repeat in range(settings.repeats):
        folds = KFold(settings.folds, shuffle=True, random_state=settings.seed + repeat).split(x)
        for fold, (train, test) in enumerate(folds):
            out[repeat, test] = fit_predict(x[train], y[train], x[test], settings,
                                            seed=settings.seed + 1000 * repeat + fold)
    return out


def errors(predictions, actual, pa):
    """Error metrics averaged over repeats; predictions is (repeats x rows)."""
    rows = []
    for p in np.atleast_2d(predictions):
        miss = p - actual
        rows.append({
            "rmse": np.sqrt((miss ** 2).mean()),
            "rmse_pa_weighted": np.sqrt(np.average(miss ** 2, weights=pa)),
            "mae": np.abs(miss).mean(),
            "bias": miss.mean(),
            "pearson_r": np.corrcoef(p, actual)[0, 1] if p.std() > 0 else 0.0,
        })
    frame = pd.DataFrame(rows)
    return {**frame.mean().astype(float).to_dict(), "rmse_sd": float(frame.rmse.std(ddof=0))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="train.py output folder(s)")
    parser.add_argument("--seasons", type=int, nargs="+", default=None,
                        help="Seasons to score (default: seasons in every run's data)")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--min-pa", type=int, default=300, help="Minimum plate appearances in the season")
    network = parser.add_argument_group("network (WobaMLP)")
    network.add_argument("--hidden", type=int, nargs="*", default=[32],
                         help="Hidden layer sizes; pass no values for a linear model")
    network.add_argument("--activation", choices=sorted(ACTIVATIONS), default="relu")
    # Defaults chosen on 2024 (~290 batters): weaker regularization overfits.
    network.add_argument("--dropout", type=float, default=0.3)
    network.add_argument("--weight-decay", type=float, default=1.0, help="AdamW weight decay")
    network.add_argument("--lr", type=float, default=1e-3)
    network.add_argument("--batch-size", type=int, default=32)
    network.add_argument("--max-epochs", type=int, default=500)
    network.add_argument("--patience", type=int, default=30, help="Epochs without improvement before stopping")
    network.add_argument("--inner-valid", type=float, default=0.2,
                         help="Share of each training fold held out for early stopping")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    runs = {run.resolve().name: run for run in args.runs}
    if len(runs) != len(args.runs):
        parser.error("Run folder names must be different")
    output_dir = args.output_dir or (
        args.runs[0] / "woba" if len(runs) == 1
        else ROOT / "runs" / f"woba_comparison_{time.strftime('%Y%m%d_%H%M%S')}")
    output_dir.mkdir(parents=True, exist_ok=True)
    seasons = args.seasons or sorted(set.intersection(*(run_seasons(r) for r in runs.values())))

    embeddings = {}
    for name, run in runs.items():
        table = pd.read_csv(run / "batter_embeddings.csv").set_index("mlbam_id")
        embeddings[name] = table.loc[:, [c for c in table.columns if c.startswith("dim_")]]

    args.hidden = tuple(args.hidden)
    torch.set_num_threads(1)  # tiny networks: threading overhead outweighs the work

    def cv(x, y):
        return cross_validated(x, y, args)

    metrics, predictions = [], []
    for season in seasons:
        batters = savant_woba(season)
        batters = batters.loc[(batters.pa >= args.min_pa) & batters.xwoba.notna()]
        for table in embeddings.values():
            batters = batters.loc[batters.index.isin(table.index)]
        if len(batters) < 4 * args.folds:
            print(f"Skipping {season}: only {len(batters)} batters")
            continue
        pa, xwoba = batters.pa.to_numpy(), batters.xwoba.to_numpy()
        print(f"{season}: {len(batters)} batters with >= {args.min_pa} PA and an embedding in every run")

        for target in ("woba", "xwoba"):
            y = batters[target].to_numpy()
            mean = np.zeros(len(y))
            for train, test in KFold(args.folds, shuffle=True, random_state=args.seed).split(y):
                mean[test] = y[train].mean()
            predicted = {"mean": mean[None, :]}
            if target == "woba":
                predicted["xwoba"] = xwoba[None, :]
            for name, table in embeddings.items():
                dims = table.reindex(batters.index).to_numpy()
                predicted[f"embedding:{name}"] = cv(dims, y)
                if target == "woba":
                    predicted[f"embedding+xwoba:{name}"] = cv(np.column_stack([dims, xwoba]), y)
            for model, values in predicted.items():
                metrics.append({"season": season, "target": target, "model": model,
                                "batters": len(y), **errors(values, y, pa)})
                predictions.append(pd.DataFrame({
                    "season": season, "target": target, "model": model, "mlbam_id": batters.index,
                    "pa": pa, "actual": y, "predicted": values.mean(axis=0)}))

    metrics = pd.DataFrame(metrics).sort_values(["season", "target", "rmse"])
    predictions = pd.concat(predictions, ignore_index=True)
    metrics.to_csv(output_dir / "metrics.csv", index=False)
    predictions.to_csv(output_dir / "predictions.csv", index=False)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        panels = (predictions.loc[predictions.model != "mean", ["season", "target", "model"]]
                  .drop_duplicates().itertuples(index=False))
        panels = list(panels)
        columns = min(4, len(panels))
        rows = int(np.ceil(len(panels) / columns))
        fig, axes = plt.subplots(rows, columns, figsize=(3.8 * columns, 3.8 * rows), squeeze=False)
        indexed = metrics.set_index(["season", "target", "model"])
        for ax, (season, target, model) in zip(axes.flat, panels):
            part = predictions.loc[(predictions.season == season) & (predictions.target == target)
                                   & (predictions.model == model)]
            ax.scatter(part.predicted, part.actual, s=6, alpha=0.5)
            lo, hi = part.actual.min(), part.actual.max()
            ax.plot([lo, hi], [lo, hi], color="black", lw=0.8)
            ax.set_title(f"{season} {target} <- {model}\nRMSE {indexed.loc[(season, target, model), 'rmse']:.4f}",
                         fontsize=8)
            ax.set_xlabel("predicted", fontsize=8), ax.set_ylabel(f"actual {target}", fontsize=8)
        for ax in list(axes.flat)[len(panels):]:
            ax.axis("off")
        fig.tight_layout(), fig.savefig(output_dir / "woba_scatter.png", dpi=110), plt.close(fig)
    except ImportError:
        print("matplotlib not installed; skipping plot")

    shown = metrics.loc[:, ["season", "target", "model", "batters", "rmse", "rmse_sd",
                            "rmse_pa_weighted", "mae", "bias", "pearson_r"]].copy()
    for column in ("rmse", "rmse_sd", "rmse_pa_weighted", "mae", "bias"):
        shown[column] = shown[column].map(lambda v: f"{v:.4f}")
    shown["pearson_r"] = shown.pearson_r.map(lambda v: f"{v:.3f}")
    header = "| " + " | ".join(shown.columns) + " |"
    rule = "|" + "|".join("---" for _ in shown.columns) + "|"
    body = ["| " + " | ".join(map(str, row)) + " |" for row in shown.itertuples(index=False)]
    report = [
        "# Batter embeddings vs season wOBA and xwOBA", "",
        "Runs: " + ", ".join(f"{name} ({run})" for name, run in runs.items()) + ".",
        f"Targets: Baseball Savant season wOBA and xwOBA, batters with >= {args.min_pa} PA and an "
        "embedding in every run (all rows use the same batters).",
        f"WobaMLP (PyTorch): hidden {args.hidden}, {args.activation}, dropout {args.dropout}, "
        f"weight decay {args.weight_decay}, lr {args.lr}, early stopping on {args.inner_valid:.0%} of each "
        f"training fold (patience {args.patience}). Predictions are out of fold "
        f"({args.folds}-fold CV, {args.repeats} repeats; rmse_sd is the spread across repeats).", "",
        "## How to read this", "",
        "- **rmse** is the typical miss (0.030 = 30 points of wOBA); lower is better.",
        "- **woba <- xwoba** is how far a batter's own xwOBA is from his wOBA: the gap left by "
        "batted-ball luck, speed and sprays that xwOBA ignores. An embedding near that RMSE encodes "
        "about as much as xwOBA does.",
        "- **embedding+xwoba** below **xwoba** means the embedding knows something xwOBA does not.",
        "- **xwoba <- embedding** shows whether the embedding captures contact quality, without "
        "the batted-ball luck that is in wOBA.", "",
        "\n".join([header, rule, *body]), "",
        "Files: metrics.csv, predictions.csv, woba_scatter.png.",
    ]
    (output_dir / "report.md").write_text("\n".join(report), encoding="utf-8")
    print("\n" + metrics.loc[:, ["season", "target", "model", "batters", "rmse", "rmse_sd", "bias", "pearson_r"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nReport: {output_dir / 'report.md'}")


if __name__ == "__main__":
    main()
