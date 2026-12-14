"""Check exact Gaussian conditioning and calendar gaps against hand calculations."""

from pathlib import Path
import contextlib
import io
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from embedding_forecast import DynamicRandomIntercept, HierarchicalMultioutput, tensor, validate_embeddings


def table(years, values, pid=1, pitches=1000):
    return pd.DataFrame({"mlbam_id": pid, "season": years, "train_pitches": pitches, "dim_0": values})


def regression(history):
    model = HierarchicalMultioutput()
    model.prepare(history)
    # Identity standardization allows the expected values below to be calculated by hand.
    model.mean = np.zeros(1)
    model.scale = np.ones(1)
    model.standardized = model.history[["dim_0"]].to_numpy()
    model.B = tensor([[0.6]])
    model.alpha = tensor([0.1])
    model.g = tensor([0.2])
    model.log_variances = tensor(np.log([[0.3 - 1e-6, 0.2 - 1e-6]]))
    return model


class ForecastMathTests(unittest.TestCase):
    def test_multioutput_covariance_integrates_shared_player_effect(self):
        model = regression(table([2022, 2023], [1.0, 0.9]))
        powers, sums, cov = model.components(2)
        self.assertAlmostEqual(float(cov[1, 1]), 0.5)
        self.assertAlmostEqual(float(cov[2, 1]), 0.6)
        self.assertAlmostEqual(float(cov[2, 2]), 1.04)
        expected_mean = 0.6 ** 2 * 1.0 + 1.6 * (0.1 + 0.2 * 1.0)
        self.assertAlmostEqual(float(model.trajectory_mean(tensor([[1.0]]), [2], powers, sums)), expected_mean)

    def test_multioutput_prediction_conditions_on_past_outcomes(self):
        model = regression(table([2022, 2023], [1.0, 1.4]))
        # E[z_2024 | z_2022=1,z_2023=1.4] = mean2 + Cov(2,1)/Var(1)*(1.4-mean1).
        expected = 0.84 + 0.6 / (0.5 + 1e-7) * (1.4 - 0.9)
        self.assertAlmostEqual(model.predict().dim_0.iloc[0], expected)

    def test_cross_dimension_transition_covariance(self):
        history = table([2022, 2023], [1.0, 0.9])
        history["dim_1"] = [-0.4, 0.3]
        model = HierarchicalMultioutput()
        model.prepare(history)
        B = np.array([[0.5, 0.2], [-0.1, 0.6]])
        T, Q = np.diag([0.3, 0.4]), np.diag([0.2, 0.1])
        model.B = tensor(B)
        model.log_variances = tensor(np.log(np.array([[0.3, 0.2], [0.4, 0.1]]) - 1e-6))
        _, _, cov = model.components(2)
        np.testing.assert_allclose(cov[2, 1], (np.eye(2) + B) @ T + B @ Q)
        np.testing.assert_allclose(cov[2, 2], (np.eye(2) + B) @ T @ (np.eye(2) + B).T + B @ Q @ B.T + Q)

    def test_multioutput_gap_uses_two_annual_transitions(self):
        model = regression(table([2022, 2024], [1.0, 1.4]))
        # For k=3,l=2, Cov = S3*S2*tau + (B^2*B + B)*q.
        cross = 1.96 * 1.6 * 0.3 + (0.6 ** 3 + 0.6) * 0.2
        expected = 0.6 ** 3 + 1.96 * 0.3 + cross / (1.04 + 1e-7) * (1.4 - 0.84)
        self.assertAlmostEqual(model.predict().dim_0.iloc[0], expected)

    def test_multioutput_first_year_uses_conditional_effect_prior(self):
        model = regression(table([2024], [1.0]))
        self.assertAlmostEqual(model.predict().dim_0.iloc[0], 0.6 + 0.1 + 0.2)

    def test_players_with_same_relative_history_but_different_start_years(self):
        history = pd.concat([table([2022, 2023], [1.0, 0.9], pid=1),
                             table([2023, 2024], [1.0, 0.9], pid=2)], ignore_index=True)
        model = regression(history)
        result = model.predict()
        self.assertEqual(result.mlbam_id.tolist(), [2])
        self.assertEqual(result.season.tolist(), [2025])

    def test_state_space_posterior_with_unequal_pitch_counts_and_gap(self):
        history = table([2022, 2024], [1.0, 1.4], pitches=[500, 2000])
        model = DynamicRandomIntercept()
        model.prepare(history)
        model.mean, model.scale = np.zeros(1), np.ones(1)
        model.standardized = model.history[["dim_0"]].to_numpy()
        model.mu = tensor([0.1])
        model.log_variances = tensor(np.log([[0.4 - 1e-6, 0.3 - 1e-6, 0.2 - 1e-6]]))
        model.raw_rho = tensor(np.log(0.5 / (0.98 - 0.5)))
        covariance = np.array([[0.4 + 0.3 + 0.2 * 2, 0.4 + 0.3 * 0.5 ** 2],
                               [0.4 + 0.3 * 0.5 ** 2, 0.4 + 0.3 + 0.2 / 2]]) + np.eye(2) * 1e-7
        cross = np.array([0.4 + 0.3 * 0.5 ** 3, 0.4 + 0.3 * 0.5])
        expected = 0.1 + cross @ np.linalg.solve(covariance, np.array([1.0, 1.4]) - 0.1)
        self.assertAlmostEqual(model.predict().dim_0.iloc[0], expected)

    def test_duplicate_player_seasons_are_rejected(self):
        with self.assertRaises(ValueError):
            validate_embeddings(table([2022, 2022], [1.0, 2.0]))

    def test_forecasts_cannot_target_a_training_year(self):
        model = regression(table([2022, 2023], [1.0, 0.9]))
        with self.assertRaises(ValueError):
            model.predict(2023)

    def test_both_optimizers_fit_finite_multidimensional_trajectories(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(435)
        rows = []
        for pid in range(30):
            baseline = rng.normal(size=2) * 0.5
            for year in range(2022, 2025):
                z = baseline + rng.normal(size=2) * 0.3
                rows.append([pid, year, 1000, *z])
        history = pd.DataFrame(rows, columns=["mlbam_id", "season", "train_pitches", "dim_0", "dim_1"])
        for model in [DynamicRandomIntercept(), HierarchicalMultioutput()]:
            model.fit(history, max_iter=40)
            self.assertLess(model.diagnostics["final_objective"], model.diagnostics["initial_objective"])
            result = model.predict()
            self.assertEqual(set(result.mlbam_id), set(range(30)))
            self.assertTrue(np.isfinite(result[["dim_0", "dim_1"]]).all().all())

    def test_embedding_only_workflow_needs_only_csv_and_respects_cutoffs(self):
        from compare_forecasts import run_forecasts
        rows = [[pid, year, 1200, 0.1 * pid + 0.01 * year] for pid in range(5)
                for year in range(2022, 2027)]
        data = pd.DataFrame(rows, columns=["mlbam_id", "season", "train_pitches", "dim_0"])
        fit_cutoffs = []

        def fit_stub(history, **kwargs):
            cutoff = int(history.season.max())
            fit_cutoffs.append((cutoff, sorted(history.season.unique())))
            forecast = history.loc[history.season == cutoff, ["mlbam_id", "season", "dim_0"]].copy()
            forecast["season"] = cutoff + 1
            return {"multioutput": forecast.copy()}, {}

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "embeddings.csv"
            data.to_csv(path, index=False)
            with patch("compare_forecasts.fit_forecasts", side_effect=fit_stub), \
                 contextlib.redirect_stdout(io.StringIO()):
                result = run_forecasts(path, output_dir=Path(tmp) / "results",
                                        make_plot=False)
                projected = pd.read_csv(Path(tmp) / "results/projected_2027_multioutput.csv")
        self.assertEqual(fit_cutoffs, [(2024, [2022, 2023, 2024]), (2025, [2022, 2023, 2024, 2025]),
                                      (2026, [2022, 2023, 2024, 2025, 2026])])
        self.assertEqual(projected.columns.tolist(), ["mlbam_id", "season", "dim_0"])
        self.assertEqual(set(projected.season), {2027})
        self.assertEqual(set(result["backtest_predictions"].season), {2025, 2026})
        self.assertEqual(set(result["backtest_predictions"].model), {"multioutput"})


if __name__ == "__main__":
    unittest.main()
