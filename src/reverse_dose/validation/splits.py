"""Auditable inhibition-stratified warm splits and identity-exclusive cold splits."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold


@dataclass
class Split:
    benchmark: str
    repetition: int
    fold: int
    train: np.ndarray
    test: np.ndarray
    variant: str = "original"
    held_out: str | tuple[str, str] | None = None
    metadata: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return f"{self.benchmark}/repeat_{self.repetition:03}/fold_{self.fold:04}/{self.variant}"


def inhibition_bins(values: np.ndarray, width: float = 0.05) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if width <= 0 or not np.isfinite(width) or not np.isfinite(values).all():
        raise ValueError("Finite inhibition and positive bin width required")
    # Includes QC-accepted responses outside [0,1]; never clips or drops tails.
    return np.floor(np.round(values / width, 10)).astype(np.int64)


def pairs(rows: pd.DataFrame) -> np.ndarray:
    return np.asarray(["\x1f".join(sorted((a, b))) for a, b in zip(rows.drug_a, rows.drug_b)])


def stratified_folds(labels: np.ndarray, folds: int, seed: int):
    _, counts = np.unique(labels, return_counts=True)
    if len(counts) == 0 or counts.min() < folds:
        raise ValueError(
            f"Each inhibition bin needs >= {folds} records (minimum={counts.min() if len(counts) else 0}); "
            "configure a wider inhibition_bin_width explicitly. No unstratified fallback."
        )
    return StratifiedKFold(folds, shuffle=True, random_state=seed).split(labels, labels)


def audit_split(rows: pd.DataFrame, split: Split, width: float) -> dict:
    train, test = np.asarray(split.train), np.asarray(split.test)
    assert len(train) and len(test), "Empty train or test split"
    assert len(np.unique(train)) == len(train) and len(np.unique(test)) == len(test)
    assert train.min() >= 0 and test.min() >= 0
    assert train.max() < len(rows) and test.max() < len(rows)
    assert not np.intersect1d(train, test).size, "Train/test overlap"
    assert len(train) + len(test) == len(rows), "Outer split must cover B"
    tr, te = rows.iloc[train], rows.iloc[test]
    if split.benchmark == "cold_drug":
        assert not tr.drug_a.eq(split.held_out).any() and not tr.drug_b.eq(split.held_out).any()
        assert (te.drug_a.eq(split.held_out) | te.drug_b.eq(split.held_out)).all()
    if split.benchmark == "cold_cell":
        assert not tr.cell_id.eq(split.held_out).any()
        assert te.cell_id.eq(split.held_out).all()
    if split.benchmark == "cold_pair":
        assert not set(pairs(tr)) & set(pairs(te)), "Unordered pair crossed split"
        assert (set(te.drug_a) | set(te.drug_b)) <= (set(tr.drug_a) | set(tr.drug_b)), (
            "Cold-pair test requires both individual drugs to occur in training; "
            "graph cannot support this partition. Change pair_split_seed or pair_folds."
        )
    bins = inhibition_bins(rows.inhibition.to_numpy(), width)
    all_bins = np.unique(bins)
    counts = {
        name: {str(b): int(np.sum(bins[indices] == b)) for b in all_bins}
        for name, indices in (("full", np.arange(len(rows))), ("train", train), ("test", test))
    }
    delta = max(
        abs(counts["train"][str(b)] / len(train) - counts["test"][str(b)] / len(test))
        for b in all_bins
    )
    return {"counts": counts, "max_train_test_bin_fraction_difference": delta}


def benchmark_splits(
    rows: pd.DataFrame, settings: dict, fold_map: pd.DataFrame | None = None
) -> Iterator[Split]:
    n = len(rows)
    all_indices = np.arange(n)
    bins = inhibition_bins(rows.inhibition.to_numpy(), settings["inhibition_bin_width"])
    seed = settings["seed"]
    selected = settings["benchmarks"]
    if "warm_ic50" in selected:
        subset = all_indices[rows.inhibition.between(0.45 - 1e-12, 0.55 + 1e-12)]
        if fold_map is not None:
            if (
                set(fold_map.columns) != {"observation_id", "fold"}
                or fold_map.observation_id.duplicated().any()
            ):
                raise ValueError("Baseline folds require unique observation_id,fold columns")
            if set(fold_map.observation_id) != set(rows.iloc[subset].observation_id):
                raise ValueError(
                    "Baseline fold map must cover exactly the positive-dose IC50 cohort"
                )
            mapping = fold_map.set_index("observation_id").fold
            assigned = rows.iloc[subset].observation_id.map(mapping).to_numpy()
            if set(assigned) != set(range(5)):
                raise ValueError("Baseline fold labels must be 0..4")
            tests = [subset[assigned == k] for k in range(5)]
        else:
            tests = [subset[t] for _, t in stratified_folds(bins[subset], 5, seed)]
        for k, test in enumerate(tests):
            yield Split(
                "warm_ic50",
                0,
                k,
                np.setdiff1d(all_indices, test),
                test,
                metadata={"baseline_folds_matched": fold_map is not None},
            )
    for benchmark in ("warm_full", "permutation"):
        if benchmark not in selected:
            continue
        repetitions = settings["repetitions"] if benchmark == "warm_full" else 1
        for r in range(repetitions):
            for k, (train, test) in enumerate(stratified_folds(bins, 5, seed + r)):
                yield Split(benchmark, r, k, train, test)
                if benchmark == "permutation":
                    yield Split(benchmark, r, k, train, test, variant="modified")
    if "cold_drug" in selected:
        for k, drug in enumerate(sorted(set(rows.drug_a) | set(rows.drug_b))):
            mask = (rows.drug_a.eq(drug) | rows.drug_b.eq(drug)).to_numpy()
            yield Split("cold_drug", 0, k, all_indices[~mask], all_indices[mask], held_out=drug)
    if "cold_cell" in selected:
        for k, cell in enumerate(sorted(set(rows.cell_id))):
            mask = rows.cell_id.eq(cell).to_numpy()
            yield Split("cold_cell", 0, k, all_indices[~mask], all_indices[mask], held_out=cell)
    if "cold_pair" in selected:
        groups = pairs(rows)
        count = settings["pair_folds"]
        if len(np.unique(groups)) < count:
            raise ValueError("Fewer unordered drug pairs than pair_folds")
        splitter = StratifiedGroupKFold(
            count, shuffle=True, random_state=settings["pair_split_seed"]
        )
        for k, (train, test) in enumerate(splitter.split(all_indices, bins, groups)):
            yield Split("cold_pair", 0, k, train, test)
