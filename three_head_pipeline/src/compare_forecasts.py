"""Run hierarchical multioutput embedding regression and evaluate next-year forecasts.

    python src/compare_forecasts.py

Uses only the input player-season embedding CSV.
No downloads. Run from any directory. Playground.ipynb contains the complete
implementation inline and does not import this standalone script.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from embedding_forecast import HierarchicalMultioutput, dimensions, validate_embeddings


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EMBEDDINGS = ROOT / "models/sequential/batter_embeddings_by_season.csv"
DEFAULT_OUTPUT = ROOT / "runs/embedding_projections"


def fit_forecasts(history, max_iter=2000, ridge=100.0):
    """This function never receives the held-out year's rows or actuals."""
    cutoff = int(history.season.max())
    current = history.loc[history.season == cutoff]
    start = time.perf_counter()
    fitted = HierarchicalMultioutput(ridge=ridge).fit(history, max_iter=max_iter)
    prediction = fitted.predict()
    diagnostics = {**fitted.diagnostics, "seconds": time.perf_counter() - start}
    print(f"  multioutput: {diagnostics['seconds']:.1f}s, "
          f"{fitted.diagnostics['iterations']} iterations", flush=True)
    if set(prediction.mlbam_id) != set(current.mlbam_id):
        raise AssertionError("Forecast must cover the latest-season roster")
    if not np.isfinite(prediction[dimensions(history)].to_numpy()).all():
        raise FloatingPointError("Nonfinite forecast")
    return {"multioutput": prediction}, {"multioutput": diagnostics}


def score_forecasts(history, actual_embeddings, forecasts, min_pitches):
    dims = dimensions(history)
    cutoff = int(history.season.max())
    year = cutoff + 1
    current = history.loc[history.season == cutoff].set_index("mlbam_id")
    target = actual_embeddings.set_index("mlbam_id")
    scale = history[dims].to_numpy().std(0).clip(1e-6)
    embedding_metrics, predictions = [], []
    for name, forecast in forecasts.items():
        # The future roster is used only here to define the evaluation cohort.
        f = forecast.set_index("mlbam_id")
        ids = f.index.intersection(target.index).sort_values()
        f = f.loc[ids].copy()
        predicted = f[dims].to_numpy()
        actual = target.loc[ids, dims].to_numpy()
        error = predicted - actual
        cosine = np.sum(predicted * actual, axis=1) / np.maximum(
            np.linalg.norm(predicted, axis=1) * np.linalg.norm(actual, axis=1), 1e-12)
        f["model"] = name
        f["source_train_pitches"] = current.loc[ids, "train_pitches"]
        f["target_train_pitches"] = target.loc[ids, "train_pitches"]
        f["embedding_mse"] = np.mean(error ** 2, axis=1)
        f["standardized_embedding_mse"] = np.mean((error / scale) ** 2, axis=1)
        f["cosine"] = cosine
        reliable = (f.source_train_pitches >= min_pitches) & (f.target_train_pitches >= min_pitches)
        for cohort, mask in [("all_returning", np.ones(len(f), dtype=bool)), ("reliable", reliable)]:
            rows = f.loc[mask]
            embedding_metrics.append({
                "season": year, "model": name, "cohort": cohort, "n": len(rows),
                "rmse": float(np.sqrt(rows.embedding_mse.mean())),
                "standardized_rmse": float(np.sqrt(rows.standardized_embedding_mse.mean())),
                "mean_cosine": float(rows.cosine.mean()),
            })
        predictions.append(f.reset_index())
    return pd.DataFrame(embedding_metrics), pd.concat(predictions)


def make_figure(embedding_metrics, output):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig = Figure(figsize=(9, 3.8))
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)
    years = sorted(embedding_metrics.season.unique())
    for ax, column, title in zip(axes, ["rmse", "standardized_rmse"],
                                 ["Embedding RMSE", "Standardized embedding RMSE"]):
        for j, cohort in enumerate(["all_returning", "reliable"]):
            values = embedding_metrics.loc[embedding_metrics.cohort == cohort].set_index("season").reindex(years)[column]
            ax.bar(np.arange(len(years)) + (j - 0.5) * 0.32, values,
                   width=0.30, label=cohort, color=["#8b929a", "#a34d1c"][j])
        ax.set_xticks(np.arange(len(years)), years)
        ax.set_title(title + " (lower is better)", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.15)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Multioutput embedding forecasts", fontsize=12)
    fig.tight_layout()
    fig.savefig(output, dpi=160, bbox_inches="tight")


def markdown_table(frame):
    def fmt(value):
        return f"{value:.4f}" if isinstance(value, (float, np.floating)) else str(value)
    rows = ["| " + " | ".join(frame.columns) + " |", "| " + " | ".join(["---"] * len(frame.columns)) + " |"]
    rows.extend("| " + " | ".join(map(fmt, row)) + " |" for row in frame.itertuples(index=False, name=None))
    return "\n".join(rows)


def write_report(output, embedding_metrics, years, future, ridge, min_pitches):
    embed = embedding_metrics.loc[embedding_metrics.cohort == "all_returning",
                                  ["season", "n", "rmse", "standardized_rmse", "mean_cosine"]]
    report = f"""# Hierarchical multioutput embedding regression

Forecast years: {', '.join(map(str, years))}. Each fit uses all available seasons strictly before its forecast year.
{future} is a projection, not a scored test. Only the multioutput regression is fitted and scored.
Hyperparameters are fixed in advance; held-out outcomes do not select the ridge penalty.

## Model

Next vector = alpha + B current vector + player random intercept + annual innovation.
B mixes embedding dimensions, with Gaussian shrinkage on off-diagonal coefficients (penalty {ridge:g}).
Player effects have diagonal covariance and are conditioned on the player's first observed embedding
through a learned diagonal coefficient G. The exact joint conditional trajectory likelihood integrates
player effects and missing annual outcomes out. The first vector is a conditioning observation,
not a next-year target. Standardization is fitted inside each training window only.
Fitting uses empirical Bayes (marginal ML/MAP); learned season embeddings are treated as observed outcomes.

## Embedding accuracy: all returning batters

RMSE is across coordinates and players. Standardized RMSE divides coordinate errors by their
training-window standard deviations. Mean cosine is secondary. Reliable-cohort results
(at least {min_pitches} training pitches in both years) are in embedding_metrics.csv.
Future roster membership and pitch counts define scoring cohorts only.

{markdown_table(embed)}

## Limits

Only two held-out years and a returning-player cohort are evaluated. Learned target embeddings
contain noise and coordinate drift. The pretrained embedding configuration was selected using
2024 performance, so evaluation starts in 2025. This model does not predict playing time or
include age and injury predictors. See fit_diagnostics.json for convergence checks and fitted parameters.

## Artifacts

backtest_predictions.csv contains player forecasts and errors. projected_{future}_multioutput.csv
contains only mlbam_id, season, and dim_* projected coordinates for the latest-season roster. performance.png
visualizes the held-out errors. Re-run from playground.ipynb or src/compare_forecasts.py.
"""
    (output / "report.md").write_text(report, encoding="utf-8")


def run_forecasts(embeddings_path=DEFAULT_EMBEDDINGS, *, output_dir=DEFAULT_OUTPUT,
                   test_years=(2025, 2026), max_iter=2000, ridge=100.0, min_pitches=1000,
                   project_next=True, make_plot=True):
    torch.set_num_threads(1)  # Small covariance matrices are faster without BLAS thread overhead.
    embeddings_path, output = Path(embeddings_path), Path(output_dir)
    embeddings = pd.read_csv(embeddings_path)
    validate_embeddings(embeddings)
    years = sorted(set(map(int, test_years)))
    if not years or any(year not in set(embeddings.season) for year in years):
        raise ValueError("Every requested test year must exist in the embedding file")
    if any(embeddings.loc[embeddings.season < year, "season"].nunique() < 3 for year in years):
        raise ValueError("Use at least three training seasons before every held-out year")
    output.mkdir(parents=True, exist_ok=True)
    embedding_rows, prediction_rows, diagnostics = [], [], {}
    for year in years:
        history = embeddings.loc[embeddings.season < year].copy()
        if int(history.season.max()) != year - 1:
            raise ValueError("Forecast-origin season must immediately precede the test year")
        print(f"Forecasting {year}; fit through {year - 1} ({len(history)} player-seasons)", flush=True)
        forecasts, fitted = fit_forecasts(history, max_iter=max_iter, ridge=ridge)
        em, rows = score_forecasts(
            history, embeddings.loc[embeddings.season == year], forecasts, min_pitches)
        diagnostics[str(year)] = {"training_max_season": year - 1, "models": fitted}
        embedding_rows.append(em)
        prediction_rows.append(rows)
    embedding_metrics = pd.concat(embedding_rows, ignore_index=True)
    backtest = pd.concat(prediction_rows, ignore_index=True)
    projections = {}
    future = int(embeddings.season.max()) + 1
    if project_next:
        print(f"Projecting {future}; fit through {future - 1}", flush=True)
        projections, fitted = fit_forecasts(embeddings, max_iter=max_iter, ridge=ridge)
        diagnostics[str(future)] = {"training_max_season": future - 1, "models": fitted}
        for name, table in projections.items():
            table.to_csv(output / f"projected_{future}_{name}.csv", index=False)
    for name, table in [("embedding_metrics", embedding_metrics),
                        ("backtest_predictions", backtest)]:
        table.to_csv(output / f"{name}.csv", index=False)
    (output / "fit_diagnostics.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    config = {"embeddings": str(embeddings_path.resolve()), "test_years": years, "max_iter": max_iter,
              "ridge": ridge, "min_pitches": min_pitches,
              "torch_version": torch.__version__, "numpy_version": np.__version__,
              "pandas_version": pd.__version__, "project_next": project_next, "model": "multioutput"}
    (output / "experiment_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    if make_plot:
        make_figure(embedding_metrics, output / "performance.png")
    write_report(output, embedding_metrics, years, future, ridge, min_pitches)
    print(f"Results written to {output}", flush=True)
    return {"embedding_metrics": embedding_metrics,
            "backtest_predictions": backtest,
            "projections": projections, "diagnostics": diagnostics, "output_dir": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embeddings", type=Path, default=DEFAULT_EMBEDDINGS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--test-years", type=int, nargs="+", default=[2025, 2026])
    parser.add_argument("--max-iter", type=int, default=2000)
    parser.add_argument("--ridge", type=float, default=100.0)
    parser.add_argument("--min-pitches", type=int, default=1000)
    parser.add_argument("--no-projection", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    result = run_forecasts(args.embeddings, output_dir=args.output_dir, test_years=args.test_years,
                           max_iter=args.max_iter, ridge=args.ridge, min_pitches=args.min_pitches,
                           project_next=not args.no_projection, make_plot=not args.no_plot)
    print(result["embedding_metrics"].to_string(index=False))


if __name__ == "__main__":
    main()
