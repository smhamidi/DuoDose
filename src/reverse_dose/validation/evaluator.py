"""One evaluator for every split: paired errors, grid hits and target deviation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def regression_metrics(true: np.ndarray, predicted: np.ndarray) -> dict:
    with np.errstate(over="raise", invalid="raise"):
        difference = predicted - true
        mse = float(np.square(difference).sum(axis=1).mean())
    denominator = np.square(true - true.mean(axis=0)).sum(axis=0)
    numerator = np.square(difference).sum(axis=0)
    # A constant coordinate has undefined R2; never silently substitute a perfect score.
    r2 = (
        None
        if (denominator == 0).any() or len(true) < 2
        else float(np.mean(1 - numerator / denominator))
    )
    return {
        "mae": float(np.abs(difference).sum(axis=1).mean()),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": r2,
    }


def _canonical(rows: pd.DataFrame) -> pd.DataFrame:
    rows = rows.copy()
    swap = rows.drug_a.to_numpy() > rows.drug_b.to_numpy()
    for a, b in (("drug_a", "drug_b"), ("dose_a_um", "dose_b_um")):
        rows.loc[swap, [a, b]] = rows.loc[swap, [b, a]].to_numpy()
    return rows


class Evaluator:
    """Nearest measured pair in original µM, using only observed experimental points.

    Grids are keyed by matrix/replicate AND canonical triplet, so responses from
    different experiments are never averaged together. Replicated observations
    at an identical point within one matrix are averaged, with counts recorded.
    Full experimental response grids are used only here, after prediction.
    """

    def __init__(
        self,
        grid: pd.DataFrame,
        tolerance: float = 0.05,
        tolerances: list[float] | None = None,
        grid_scale: str = "original",
    ):
        self.tolerance = tolerance
        self.tolerances = np.asarray(
            tolerances if tolerances is not None else np.arange(1, 11) * 0.01
        )
        if (
            tolerance < 0
            or len(self.tolerances) != 10
            or not np.isfinite(self.tolerances).all()
            or (self.tolerances < 0).any()
            or (np.diff(self.tolerances) <= 0).any()
        ):
            raise ValueError("Require ten strictly increasing nonnegative tolerance thresholds")
        if grid_scale not in {"original", "log2"}:
            raise ValueError("grid_scale must be original or log2")
        self.grid_scale = grid_scale
        self.keys = ["matrix_id", "cell_id", "drug_a", "drug_b"]
        canonical = _canonical(grid)
        if not np.isfinite(canonical[["dose_a_um", "dose_b_um", "inhibition"]]).all().all():
            raise ValueError("Grid must contain finite observed responses and doses")
        if (canonical[["dose_a_um", "dose_b_um"]] < 0).any().any():
            raise ValueError("Negative experimental dose")
        if grid_scale == "log2":
            canonical = canonical.loc[(canonical.dose_a_um > 0) & (canonical.dose_b_um > 0)]
        self.grid = (
            canonical.groupby(self.keys + ["dose_a_um", "dose_b_um"], sort=True)
            .inhibition.agg(["mean", "count"])
            .reset_index()
        )
        self._groups = self.grid.groupby(self.keys, sort=False).indices
        self._cache: dict = {}

    def evaluate(
        self, rows: pd.DataFrame, true_log2: np.ndarray, predicted_log2: np.ndarray
    ) -> tuple[dict, pd.DataFrame]:
        true, predicted = np.asarray(true_log2, dtype=float), np.asarray(
            predicted_log2, dtype=float
        )
        if (
            true.shape != (len(rows), 2)
            or predicted.shape != true.shape
            or not len(rows)
            or not np.isfinite(true).all()
            or not np.isfinite(predicted).all()
        ):
            raise ValueError("Finite nonempty [N,2] true and predicted log2 doses required")
        with np.errstate(over="raise", invalid="raise"):
            true_um, predicted_um = np.exp2(true), np.exp2(predicted)
        if not np.isfinite(predicted_um).all() or not np.isfinite(true_um).all():
            raise FloatingPointError("Original-scale dose overflow")
        metrics = {
            f"{name}_{domain}": value
            for domain, actual, estimate in (
                ("log2", true, predicted),
                ("original", true_um, predicted_um),
            )
            for name, value in regression_metrics(actual, estimate).items()
        }
        canonical_rows = _canonical(rows).reset_index(drop=True)
        query = predicted_um.copy() if self.grid_scale == "original" else predicted.copy()
        swap = rows.drug_a.to_numpy() > rows.drug_b.to_numpy()
        query[swap] = query[swap, ::-1]
        mapped = np.empty((len(rows), 2))
        observed = np.empty(len(rows))
        multiplicity = np.empty(len(rows), dtype=int)
        for key, indices in canonical_rows.groupby(self.keys, sort=False).indices.items():
            if key not in self._cache:
                g = self.grid.iloc[self._groups.get(key, [])]
                if not len(g):
                    raise ValueError(f"No measured experimental grid for {key}")
                coordinates = g[["dose_a_um", "dose_b_um"]].to_numpy()
                search = np.log2(coordinates) if self.grid_scale == "log2" else coordinates
                self._cache[key] = (
                    cKDTree(search),
                    coordinates,
                    g["mean"].to_numpy(),
                    g["count"].to_numpy(),
                )
            tree, coordinates, responses, counts = self._cache[key]
            _, nearest = tree.query(query[indices], k=1, workers=1)
            mapped[indices], observed[indices], multiplicity[indices] = (
                coordinates[nearest],
                responses[nearest],
                counts[nearest],
            )
        mapped[swap] = mapped[swap, ::-1]
        deviation = np.abs(observed - rows.inhibition.to_numpy())
        metrics.update(
            n=len(rows),
            accuracy_pct=float(100 * np.mean(deviation <= self.tolerance + 1e-12)),
            dev_x=float(deviation.mean()),
            dev_50=(
                float(np.abs(observed - 0.5).mean())
                if rows.inhibition.between(0.45 - 1e-12, 0.55 + 1e-12).all()
                else None
            ),
            tolerances=self.tolerances.tolist(),
            tpr=[float(np.mean(deviation <= t + 1e-12)) for t in self.tolerances],
        )
        frame = rows.reset_index(drop=True).copy()
        for j, coordinate in enumerate(("a", "b")):
            frame[f"true_{coordinate}_log2"] = true[:, j]
            frame[f"predicted_{coordinate}_log2"] = predicted[:, j]
            frame[f"predicted_{coordinate}_um"] = predicted_um[:, j]
            frame[f"mapped_{coordinate}_um"] = mapped[:, j]
        frame["mapped_inhibition"], frame["deviation"], frame["grid_replicates"] = (
            observed,
            deviation,
            multiplicity,
        )
        return metrics, frame
