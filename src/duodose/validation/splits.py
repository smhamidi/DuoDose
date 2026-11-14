"""Auditable inhibition-stratified warm splits and identity-exclusive cold splits."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedGroupKFold, StratifiedKFold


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
    if "unordered_pair" in rows:
        return rows.unordered_pair.to_numpy()
    return np.asarray(["\x1f".join(sorted((a, b))) for a, b in zip(rows.drug_a, rows.drug_b)])


def stratification_labels(labels: np.ndarray, folds: int, policy: str = "merge_adjacent"):
    """Merge adjacent sparse intervals deterministically; never discard rare responses."""
    unique, counts = np.unique(labels, return_counts=True)
    if counts.sum() < folds:
        raise ValueError(f"Need at least {folds} records")
    groups = [[int(label)] for label in unique]
    counts = counts.tolist()
    if policy not in {"merge_adjacent", "error"}:
        raise ValueError("sparse_bins must be merge_adjacent or error")
    if policy == "error" and min(counts) < folds:
        raise ValueError(
            "Inhibition bin too sparse for stratification; widen bins or use merge_adjacent"
        )
    while min(counts) < folds:
        i = min(range(len(counts)), key=lambda k: (counts[k], groups[k][0]))
        neighbors = [j for j in (i - 1, i + 1) if 0 <= j < len(groups)]
        j = min(neighbors, key=lambda k: (abs(groups[k][0] - groups[i][0]), groups[k][0]))
        lo, hi = sorted((i, j))
        groups[lo] += groups[hi]
        counts[lo] += counts[hi]
        del groups[hi], counts[hi]
    mapping = {v: min(g) for g in groups for v in g}
    # A vectorized lookup avoids a Python loop over millions of response rows.
    mapped = np.asarray([mapping[int(v)] for v in unique])[np.searchsorted(unique, labels)]
    return mapped, {str(k): v for k, v in mapping.items()}


def stratified_folds(labels: np.ndarray, folds: int, seed: int, policy: str = "merge_adjacent"):
    labels, _ = stratification_labels(labels, folds, policy)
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
    membership = np.zeros(len(rows), dtype=bool)
    membership[train] = True
    assert not membership[test].any(), "Train/test overlap"
    assert len(train) + len(test) == len(rows), "Outer split must cover B"
    if split.benchmark.startswith("cold_"):
        columns = ["cell_id", "drug_a", "drug_b"] + (
            ["unordered_pair"] if "unordered_pair" in rows else []
        )
        tr, te = rows[columns].iloc[train], rows[columns].iloc[test]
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
    counts = {}
    minimum = bins.min()
    for name, indices in (("full", np.arange(len(rows))), ("train", train), ("test", test)):
        histogram = np.bincount(bins[indices] - minimum, minlength=int(bins.max() - minimum + 1))
        counts[name] = {str(b): int(histogram[b - minimum]) for b in all_bins}
    delta = max(
        abs(counts["train"][str(b)] / len(train) - counts["test"][str(b)] / len(test))
        for b in all_bins
    )
    return {"counts": counts, "max_train_test_bin_fraction_difference": delta}


def _held_out_entities(entities, limit: int | None, seed: int):
    """Sample identities before training, preserving their full-suite fold numbers."""
    entities = sorted(entities)
    if limit is None:
        return list(enumerate(entities))
    if type(limit) is not int or not 1 <= limit <= len(entities):
        raise ValueError(
            f"Cold benchmark limit must be between 1 and {len(entities)} available identities"
        )
    chosen = np.sort(np.random.default_rng(seed).choice(len(entities), limit, replace=False))
    return [(int(k), entities[k]) for k in chosen]


def benchmark_splits(rows: pd.DataFrame, settings: dict) -> Iterator[Split]:
    n = len(rows)
    all_indices = np.arange(n)
    bins = inhibition_bins(rows.inhibition.to_numpy(), settings["inhibition_bin_width"])
    policy = settings.get("sparse_bins", "merge_adjacent")
    seed = settings["seed"]
    selected = settings["benchmarks"]
    if "warm_ic50" in selected:
        subset = all_indices[rows.inhibition.between(0.45 - 1e-12, 0.55 + 1e-12)]
        if len(subset) < 5:
            raise ValueError("IC50 cohort requires at least five records")
        for r in range(settings["repetitions"]):
            splitter = KFold(5, shuffle=True, random_state=r)
            for k, (_, t) in enumerate(splitter.split(subset)):
                test = subset[t]
                yield Split(
                    "warm_ic50",
                    r,
                    k,
                    np.setdiff1d(all_indices, test),
                    test,
                    metadata={"split_seed": r, "comparison_protocol": "repeated_cv"},
                )
    for benchmark in ("warm_full", "permutation"):
        if benchmark not in selected:
            continue
        repetitions = settings["repetitions"] if benchmark == "warm_full" else 1
        for r in range(repetitions):
            split_seed = r if benchmark == "warm_full" else seed
            mapping = stratification_labels(bins, 5, policy)[1]
            for k, (train, test) in enumerate(stratified_folds(bins, 5, split_seed, policy)):
                if benchmark == "permutation" and k >= (
                    settings.get("permutation_fold_limit") or 5
                ):
                    break
                yield Split(
                    benchmark,
                    r,
                    k,
                    train,
                    test,
                    metadata={"stratification_bin_mapping": mapping, "split_seed": split_seed},
                )
                if benchmark == "permutation":
                    yield Split(
                        benchmark,
                        r,
                        k,
                        train,
                        test,
                        variant="modified",
                        metadata={"stratification_bin_mapping": mapping, "split_seed": split_seed},
                    )
    if "cold_drug" in selected:
        drugs = set(rows.drug_a) | set(rows.drug_b)
        for k, drug in _held_out_entities(drugs, settings.get("cold_drug_limit"), seed):
            mask = (rows.drug_a.eq(drug) | rows.drug_b.eq(drug)).to_numpy()
            yield Split("cold_drug", 0, k, all_indices[~mask], all_indices[mask], held_out=drug)
    if "cold_cell" in selected:
        for k, cell in _held_out_entities(set(rows.cell_id), settings.get("cold_cell_limit"), seed):
            mask = rows.cell_id.eq(cell).to_numpy()
            yield Split("cold_cell", 0, k, all_indices[~mask], all_indices[mask], held_out=cell)
    if "cold_pair" in selected:
        groups = pairs(rows)
        count = settings["pair_folds"]
        unique_pairs = rows[["drug_a", "drug_b"]].apply(lambda s: s.astype(str)).copy()
        unique_pairs["pair"] = groups
        unique_pairs = unique_pairs.drop_duplicates("pair")
        degrees = pd.concat([unique_pairs.drug_a, unique_pairs.drug_b]).value_counts()
        singleton_drugs = set(degrees.index[degrees < 2])
        locked = rows.drug_a.isin(singleton_drugs) | rows.drug_b.isin(singleton_drugs)
        if locked.any() and settings.get("pair_ineligible", "train_only") == "error":
            raise ValueError(
                "Some drug pairs cannot be held out while observing both drugs in training"
            )
        eligible = all_indices[~locked.to_numpy()]
        if len(np.unique(groups[eligible])) < count:
            raise ValueError("Fewer unordered drug pairs than pair_folds")
        stratified, mapping = stratification_labels(bins[eligible], count, policy)
        unique, inverse = np.unique(groups[eligible], return_inverse=True)
        assignment = np.empty(len(unique), dtype=int)
        splitter = StratifiedGroupKFold(
            count, shuffle=True, random_state=settings["pair_split_seed"]
        )
        for k, (_, t) in enumerate(splitter.split(eligible, stratified, groups[eligible])):
            assignment[inverse[t]] = k
        covered = set(rows.loc[locked, "drug_a"]) | set(rows.loc[locked, "drug_b"])
        assignment, repairs = repair_pair_assignment(
            unique, inverse, stratified, assignment, count, covered
        )
        for k in range(count):
            test = eligible[assignment[inverse] == k]
            train = np.setdiff1d(all_indices, test)
            yield Split(
                "cold_pair",
                0,
                k,
                train,
                test,
                metadata={
                    "train_only_pairs": sorted(set(groups[locked])),
                    "pair_coverage_repairs": repairs,
                    "stratification_bin_mapping": mapping,
                },
            )


def repair_pair_assignment(unique, inverse, labels, assignment, folds, covered):
    """Repair SGKF group assignment while retaining whole pairs and inhibition balance.

    A drug needs incident pairs in >=2 folds, unless a permanently training-only
    pair already covers it. Move an entire pair to fix a monochromatic drug,
    avoiding any move that creates another monochromatic drug. Choose the
    feasible move with the smallest increase in bin-balance squared error.
    """
    drugs = {}
    endpoints = [pair.split("\x1f") for pair in unique]
    for index, pair in enumerate(endpoints):
        for drug in pair:
            drugs.setdefault(drug, []).append(index)
    _, bin_indices = np.unique(labels, return_inverse=True)
    bins = int(bin_indices.max()) + 1
    hist = np.bincount(inverse * bins + bin_indices, minlength=len(unique) * bins).reshape(
        len(unique), bins
    )
    fold_hist = np.asarray([hist[assignment == k].sum(axis=0) for k in range(folds)], dtype=float)
    totals = np.maximum(hist.sum(axis=0), 1)
    group_counts = np.bincount(assignment, minlength=folds)
    repairs = []
    for drug in sorted(drugs):
        indices = drugs[drug]
        colors = set(assignment[indices])
        if drug in covered or len(colors) > 1:
            continue
        source = next(iter(colors))
        candidates = []
        if group_counts[source] <= 1:
            raise ValueError(
                "Cannot repair pair folds without creating an empty fold; increase pair_folds or data"
            )
        for index in indices:
            forbidden = {source}
            for endpoint in endpoints[index]:
                if endpoint in covered:
                    continue
                remaining = [j for j in drugs[endpoint] if j != index]
                remaining_colors = set(assignment[remaining])
                if not remaining:
                    raise ValueError("A singleton pair was incorrectly included in test candidates")
                if len(remaining_colors) == 1:
                    forbidden.update(remaining_colors)
            for target in set(range(folds)) - forbidden:
                before = np.square(fold_hist[[source, target]] / totals).sum()
                after = np.square(
                    (fold_hist[[source, target]] + np.stack([-hist[index], hist[index]])) / totals
                ).sum()
                candidates.append((float(after - before), index, target))
        if not candidates:
            raise ValueError("No drug-coverage-preserving group partition; increase pair_folds")
        _, index, target = min(candidates)
        assignment[index] = target
        fold_hist[source] -= hist[index]
        fold_hist[target] += hist[index]
        group_counts[source] -= 1
        group_counts[target] += 1
        repairs.append({"pair": unique[index], "from": int(source), "to": int(target)})
    assert all(
        drug in covered or len(set(assignment[indices])) >= 2 for drug, indices in drugs.items()
    )
    return assignment, repairs
