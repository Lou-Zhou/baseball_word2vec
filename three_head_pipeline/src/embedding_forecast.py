"""Empirical-Bayes next-season embedding models, fit using past seasons only.

DynamicRandomIntercept is a linear Gaussian state-space model, evaluated through
its equivalent marginal covariance (random intercept + stationary AR(1) kernel).
HierarchicalMultioutput is a vector autoregression with a player random intercept.
It conditions that intercept on the player's first observed vector and integrates
both the intercept and missing annual outcomes out of the trajectory likelihood.
Neither model estimates a separate, unregularized coefficient matrix per player.
"""

from collections import defaultdict
import math

import numpy as np
import pandas as pd
import torch


DTYPE = torch.float64


def dimensions(table):
    return sorted((c for c in table if c.startswith("dim_")), key=lambda c: int(c[4:]))


def validate_embeddings(table):
    dims = dimensions(table)
    if not dims or not {"mlbam_id", "season", "train_pitches"}.issubset(table):
        raise ValueError("Need mlbam_id, season, train_pitches, and dim_* columns")
    if table.empty or table.duplicated(["mlbam_id", "season"]).any():
        raise ValueError("Need a nonempty table with unique player-season rows")
    if not np.isfinite(table[[*dims, "train_pitches", "season"]].to_numpy()).all():
        raise ValueError("Embeddings, years, and pitch counts must be finite")
    if (table.train_pitches <= 0).any() or (table.season % 1 != 0).any():
        raise ValueError("Pitch counts must be positive and seasons must be integers")
    return dims


def tensor(x):
    return torch.as_tensor(np.asarray(x), dtype=DTYPE)


def optimize(parameters, objective, max_iter):
    """Deterministic marginal MAP/ML optimization with numerical diagnostics."""
    optimizer = torch.optim.LBFGS(
        parameters, max_iter=max_iter, line_search_fn="strong_wolfe",
        tolerance_grad=1e-5, tolerance_change=1e-8,
    )
    initial = float(objective().detach())

    def closure():
        optimizer.zero_grad()
        loss = objective()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite marginal likelihood")
        loss.backward()
        return loss

    optimizer.step(closure)
    final = float(closure().detach())
    state = optimizer.state[parameters[0]]
    return {
        "initial_objective": initial, "final_objective": final,
        "iterations": state["n_iter"], "function_evaluations": state["func_evals"],
        "max_abs_gradient": max(float(p.grad.abs().max()) for p in parameters),
        "reached_iteration_limit": state["n_iter"] >= max_iter,
    }


class EmbeddingForecast:
    def prepare(self, history):
        self.dims = validate_embeddings(history)
        self.history = history.sort_values(["mlbam_id", "season"]).copy()
        values = self.history[self.dims].to_numpy()
        self.mean = values.mean(0)
        self.scale = values.std(0).clip(1e-6)
        self.cutoff = int(history.season.max())
        self.standardized = (values - self.mean) / self.scale
        self.by_player = {
            int(pid): rows.index.to_numpy()
            for pid, rows in self.history.reset_index(drop=True).groupby("mlbam_id", sort=False)
        }
        self.history = self.history.reset_index(drop=True)

    def patterns(self):
        grouped = defaultdict(list)
        for pid, idx in self.by_player.items():
            years = self.history.loc[idx, "season"].to_numpy(dtype=int)
            grouped[tuple(years - years[0])].append((pid, idx))
        return grouped

    def prediction_table(self, ids, values, target_season):
        out = pd.DataFrame(values * self.scale + self.mean, columns=self.dims)
        out.insert(0, "season", target_season)
        out.insert(0, "mlbam_id", ids)
        return out


class DynamicRandomIntercept(EmbeddingForecast):
    """z_it = mu + b_i + s_it + noise, with stationary AR(1) s_it.

    Shared rho; dimension-specific random-intercept, state, and noise variances.
    Observation variance is noise_variance * 1000 / train_pitches. This is an
    estimated reliability approximation, not a known embedding standard error.
    """

    name = "state_space"

    def fit(self, history, max_iter=180):
        self.prepare(history)
        groups = []
        for offsets, players in self.patterns().items():
            idx = np.array([idx for _, idx in players])
            values = tensor(self.standardized[idx]).transpose(1, 2)  # players, dims, years
            reliability = tensor(1000.0 / self.history.train_pitches.to_numpy()[idx])
            distance = tensor(np.abs(np.subtract.outer(offsets, offsets)))
            groups.append((values, reliability, distance))
        d = len(self.dims)
        candidates = []
        for initial_rho in (0.25, 0.75):
            self.mu = torch.nn.Parameter(torch.zeros(d, dtype=DTYPE))
            self.log_variances = torch.nn.Parameter(tensor(np.log(np.tile([0.35, 0.25, 0.25], (d, 1)))))
            self.raw_rho = torch.nn.Parameter(tensor(math.log(initial_rho / (0.98 - initial_rho))))

            def objective():
                tau, state, noise = self.variances().unbind(-1)
                loss = torch.zeros((), dtype=DTYPE)
                for values, reliability, distance in groups:
                    length = values.shape[-1]
                    kernel = self.rho() ** distance
                    covariance = tau[None, :, None, None] + state[None, :, None, None] * kernel
                    diagonal = noise[None, :, None] * reliability[:, None, :] + 1e-7
                    covariance = covariance + torch.diag_embed(diagonal)
                    chol = torch.linalg.cholesky(covariance)
                    residual = (values - self.mu[None, :, None]).unsqueeze(-1)
                    white = torch.linalg.solve_triangular(chol, residual, upper=False)
                    loss = loss + 0.5 * (
                        white.square().sum() + 2 * chol.diagonal(dim1=-2, dim2=-1).log().sum()
                        + values.numel() * math.log(2 * math.pi)
                    )
                # Very weak, fixed regularization prevents variance estimates escaping to infinity.
                return loss + 1e-3 * self.log_variances.square().sum()

            diagnostics = optimize([self.mu, self.log_variances, self.raw_rho], objective, max_iter)
            candidates.append((diagnostics, [p.detach().clone() for p in (self.mu, self.log_variances, self.raw_rho)]))
        diagnostics, parameters = min(candidates, key=lambda x: x[0]["final_objective"])
        self.mu, self.log_variances, self.raw_rho = parameters
        self.diagnostics = {
            **diagnostics, "rho": float(self.rho()),
            "variances_standardized": self.variances().tolist(),
            "variance_columns": ["player", "state", "observation_at_1000_pitches"],
            "starts": [c[0] for c in candidates],
        }
        return self

    def rho(self):
        return 0.98 * self.raw_rho.sigmoid()

    def variances(self):
        return self.log_variances.exp() + 1e-6

    @torch.no_grad()
    def predict(self, target_season=None):
        target = self.cutoff + 1 if target_season is None else target_season
        if target <= self.cutoff:
            raise ValueError("Forecast season must follow the training cutoff")
        ids, predictions = [], []
        tau, state, noise = self.variances().unbind(-1)
        for pid, idx in self.by_player.items():
            years = self.history.loc[idx, "season"].to_numpy(dtype=int)
            if years[-1] != self.cutoff:
                continue  # same latest-season roster for every model and baseline
            distance = tensor(np.abs(years[:, None] - years))
            reliability = tensor(1000.0 / self.history.loc[idx, "train_pitches"].to_numpy())
            covariance = tau[:, None, None] + state[:, None, None] * self.rho() ** distance
            covariance = covariance + torch.diag_embed(noise[:, None] * reliability + 1e-7)
            residual = tensor(self.standardized[idx]).T - self.mu[:, None]
            weights = torch.linalg.solve(covariance, residual.unsqueeze(-1)).squeeze(-1)
            cross = tau[:, None] + state[:, None] * self.rho() ** tensor(target - years)
            prediction = self.mu + (cross * weights).sum(-1)
            ids.append(pid)
            predictions.append(prediction.numpy())
        return self.prediction_table(ids, np.array(predictions), target)


class HierarchicalMultioutput(EmbeddingForecast):
    """z_(t+1) = alpha + B z_t + b_i + epsilon; conditional initial effects.

    b_i | z_i0 ~ N(diag(g) z_i0, diag(tau)). The likelihood conditions on the
    first observed embedding, integrates b_i out, and propagates B through gaps.
    Variances of b_i and epsilon are diagonal, but B can mix all dimensions.
    Ridge penalties are fixed before backtesting; they are Gaussian MAP priors.
    """

    name = "multioutput"

    def __init__(self, ridge=100.0):
        self.ridge = ridge

    def components(self, max_offset):
        """Conditional means and covariances at annual offsets from z_i0."""
        d = len(self.dims)
        identity = torch.eye(d, dtype=DTYPE)
        powers, sums = [identity], [torch.zeros_like(identity)]
        for k in range(1, max_offset + 1):
            powers.append(powers[-1] @ self.B)
            sums.append(sums[-1] + powers[k - 1])
        tau, innovation = (self.log_variances.exp() + 1e-6).unbind(-1)
        covariance = {}
        for k in range(1, max_offset + 1):
            for l in range(1, k + 1):
                value = (sums[k] * tau) @ sums[l].T
                for r in range(1, min(k, l) + 1):
                    value = value + (powers[k - r] * innovation) @ powers[l - r].T
                covariance[k, l] = value
                covariance[l, k] = value.T
        return powers, sums, covariance

    def trajectory_mean(self, x0, offsets, powers, sums):
        effect_mean = self.alpha + x0 * self.g
        return torch.cat([x0 @ powers[k].T + effect_mean @ sums[k].T for k in offsets], dim=-1)

    @staticmethod
    def trajectory_covariance(left, right, covariance):
        return torch.cat([torch.cat([covariance[k, l] for l in right], dim=-1) for k in left], dim=-2)

    def fit(self, history, max_iter=180):
        self.prepare(history)
        d = len(self.dims)
        groups = []
        max_offset = 0
        for offsets, players in self.patterns().items():
            if len(offsets) < 2:
                continue
            idx = np.array([idx for _, idx in players])
            x0 = tensor(self.standardized[idx[:, 0]])
            y = tensor(self.standardized[idx[:, 1:]]).flatten(start_dim=1)
            groups.append((offsets[1:], x0, y))
            max_offset = max(max_offset, offsets[-1])
        if not groups:
            raise ValueError("Regression needs players observed in at least two seasons")
        self.B = torch.nn.Parameter(torch.eye(d, dtype=DTYPE) * 0.5)
        self.alpha = torch.nn.Parameter(torch.zeros(d, dtype=DTYPE))
        self.g = torch.nn.Parameter(torch.zeros(d, dtype=DTYPE))
        self.log_variances = torch.nn.Parameter(tensor(np.log(np.tile([0.15, 0.5], (d, 1)))))
        mask = 1 - torch.eye(d, dtype=DTYPE)

        def objective():
            powers, sums, covariance = self.components(max_offset)
            loss = torch.zeros((), dtype=DTYPE)
            for offsets, x0, y in groups:
                mean = self.trajectory_mean(x0, offsets, powers, sums)
                cov = self.trajectory_covariance(offsets, offsets, covariance)
                cov = cov + torch.eye(cov.shape[0], dtype=DTYPE) * 1e-7
                chol = torch.linalg.cholesky(cov)
                white = torch.linalg.solve_triangular(chol, (y - mean).T, upper=False)
                loss = loss + 0.5 * (
                    white.square().sum() + len(y) * 2 * chol.diagonal().log().sum()
                    + y.numel() * math.log(2 * math.pi)
                )
            penalty = (
                0.5 * self.ridge * (self.B * mask).square().sum()
                + 0.5 * (self.B.diagonal() - 0.5).square().sum()
                + 5.0 * self.g.square().sum() + 0.5 * self.alpha.square().sum()
                + 1e-3 * self.log_variances.square().sum()
            )
            return loss + penalty

        parameters = [self.B, self.alpha, self.g, self.log_variances]
        self.diagnostics = optimize(parameters, objective, max_iter)
        self.diagnostics.update({
            "ridge_off_diagonal": self.ridge, "B": self.B.detach().tolist(),
            "initial_effect_coefficient": self.g.detach().tolist(),
            "variances_standardized": (self.log_variances.detach().exp() + 1e-6).tolist(),
            "variance_columns": ["player_conditional_on_first_embedding", "annual_innovation"],
            "spectral_radius_B": float(torch.linalg.eigvals(self.B.detach()).abs().max()),
        })
        return self

    @torch.no_grad()
    def predict(self, target_season=None):
        target = self.cutoff + 1 if target_season is None else target_season
        if target <= self.cutoff:
            raise ValueError("Forecast season must follow the training cutoff")
        maximum = target - int(self.history.season.min())
        powers, sums, covariance = self.components(maximum)
        ids, predictions = [], []
        for offsets, players in self.patterns().items():
            # Grouping by offsets alone can combine different starting years.
            by_target_offset = defaultdict(list)
            for pid, idx in players:
                years = self.history.loc[idx, "season"].to_numpy(dtype=int)
                if years[-1] == self.cutoff:
                    by_target_offset[target - years[0]].append((pid, idx))
            for future, selected in by_target_offset.items():
                idx = np.array([idx for _, idx in selected])
                x0 = tensor(self.standardized[idx[:, 0]])
                prediction = self.trajectory_mean(x0, [future], powers, sums)
                observed = offsets[1:]
                if observed:
                    y = tensor(self.standardized[idx[:, 1:]]).flatten(start_dim=1)
                    mean = self.trajectory_mean(x0, observed, powers, sums)
                    cov = self.trajectory_covariance(observed, observed, covariance)
                    cov = cov + torch.eye(cov.shape[0], dtype=DTYPE) * 1e-7
                    cross = self.trajectory_covariance([future], observed, covariance)
                    prediction = prediction + (cross @ torch.linalg.solve(cov, (y - mean).T)).T
                ids.extend(pid for pid, _ in selected)
                predictions.extend(prediction.numpy())
        return self.prediction_table(ids, np.array(predictions), target)
