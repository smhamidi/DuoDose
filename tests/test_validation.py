"""Scientific validation contracts independent of trained model performance."""

import copy

import numpy as np
import pandas as pd
import pytest

from reverse_dose.config import ExperimentConfig
from reverse_dose.validation.data import Corpus, SplitBundle
from reverse_dose.validation.evaluator import Evaluator, regression_metrics
from reverse_dose.validation.splits import Split, audit_split, benchmark_splits, inhibition_bins


def settings(**updates):
    return dict(
        seed=42,
        benchmarks=["warm_ic50", "warm_full", "cold_drug", "cold_cell", "cold_pair", "permutation"],
        repetitions=2,
        inhibition_bin_width=0.1,
        pair_folds=3,
        pair_split_seed=42,
        inner_folds=5,
        cell_features="expression",
        weighted_loss=True,
        **updates,
    )


def corpus():
    rows = []
    for cell in range(6):
        for a, b in (("d0", "d1"), ("d0", "d2"), ("d1", "d2")):
            for j, inhibition in enumerate([0.12, 0.32, 0.47, 0.52, 0.72, 0.92] * 5):
                rows.append(
                    dict(
                        observation_id=f"c{cell}-{a}-{b}-{j}",
                        matrix_id=f"c{cell}-{a}-{b}",
                        cell_id=f"c{cell}",
                        drug_a=a,
                        drug_b=b,
                        dose_a_um=0.1 * (1 + j),
                        dose_b_um=0.2 * (1 + j),
                        inhibition=inhibition,
                    )
                )
    rows = pd.DataFrame(rows)
    raw = np.random.default_rng(5).uniform(0, 10, (6, 8))
    return Corpus(
        rows,
        rows.copy(),
        pd.DataFrame(
            {"cell_id": [f"c{i}" for i in range(6)], "model_id": [f"m{i}" for i in range(6)]}
        ),
        raw,
        [f"g{i}" for i in range(8)],
        [f"id{i}" for i in range(6)],
        ["d0", "d1", "d2"],
        np.eye(3, dtype=np.float32),
        {"synthetic": True},
    )


def test_all_split_contracts_and_paired_permutation_indices():
    c, s = corpus(), settings()
    splits = list(benchmark_splits(c.rows, s))
    for split in splits:
        audit_split(c.rows, split, s["inhibition_bin_width"])
        if split.benchmark == "warm_ic50":
            assert c.rows.iloc[split.test].inhibition.between(0.45, 0.55).all()
            assert set(c.rows.index[~c.rows.inhibition.between(0.45, 0.55)]) <= set(split.train)
    permutation = [p for p in splits if p.benchmark == "permutation"]
    for a, b in zip(permutation[::2], permutation[1::2]):
        np.testing.assert_array_equal(a.train, b.train)
        np.testing.assert_array_equal(a.test, b.test)
    with pytest.raises(AssertionError, match="overlap"):
        audit_split(c.rows, Split("warm_full", 0, 0, np.array([0]), np.arange(len(c.rows))), 0.1)


def test_evaluator_pair_sums_original_scale_and_matrix_response_mapping():
    rows = pd.DataFrame(
        [
            dict(
                matrix_id="m",
                cell_id="c",
                drug_a="a",
                drug_b="b",
                dose_a_um=1.0,
                dose_b_um=2.0,
                inhibition=0.5,
            )
        ]
        * 2
    )
    grid = rows.iloc[:1].copy()
    grid.loc[1] = ["m", "c", "a", "b", 2.0, 4.0, 0.55]
    true, predicted = np.array([[0.0, 1.0], [0.0, 1.0]]), np.array([[1.0, 2.0], [0.0, 1.0]])
    metrics, frame = Evaluator(grid).evaluate(rows, true, predicted)
    assert metrics["mae_log2"] == 1
    assert metrics["mse_log2"] == 1
    assert metrics["mae_original"] == 1.5
    assert metrics["mse_original"] == 2.5
    assert metrics["accuracy_pct"] == 100
    assert metrics["dev_x"] == pytest.approx(0.025)
    assert metrics["tpr"] == sorted(metrics["tpr"])
    assert metrics["r2_log2"] is None
    swapped = rows.rename(
        columns={
            "drug_a": "drug_b",
            "drug_b": "drug_a",
            "dose_a_um": "dose_b_um",
            "dose_b_um": "dose_a_um",
        }
    )
    m2, _ = Evaluator(grid).evaluate(swapped, true[:, ::-1], predicted[:, ::-1])
    assert m2 == metrics
    assert frame.mapped_inhibition.tolist() == [0.55, 0.5]


def test_cold_cell_features_weights_and_vae_are_train_only():
    c, s = corpus(), settings()
    split = next(p for p in benchmark_splits(c.rows, s) if p.benchmark == "cold_cell")
    config = ExperimentConfig()
    config.features.n_genes = 4
    original = SplitBundle(c, split, config, s)
    changed = copy.deepcopy(c)
    changed.expression[0] = 1e20
    other = SplitBundle(changed, split, config, s)
    np.testing.assert_array_equal(
        original.expression_transform.mean, other.expression_transform.mean
    )
    np.testing.assert_array_equal(original.cell_features[1:], other.cell_features[1:])
    assert "c0" not in original.audit["vae_fit_cells"] + original.audit["vae_validation_cells"]
    weights = original.weights[original.fit_indices]
    assert weights.mean() == pytest.approx(1)
    bins = inhibition_bins(c.rows.iloc[original.fit_indices].inhibition, s["inhibition_bin_width"])
    totals = [weights[bins == b].sum() for b in np.unique(bins)]
    assert max(totals) == pytest.approx(min(totals))


def test_permutation_swaps_exactly_half_and_retains_targets():
    c, s, config = corpus(), settings(), ExperimentConfig()
    config.features.n_genes = 4
    split = next(p for p in benchmark_splits(c.rows, s) if p.variant == "modified")
    bundle = SplitBundle(c, split, config, s)
    assert bundle.swap_mask.sum() == len(c.rows) // 2
    np.testing.assert_array_equal(
        bundle.targets[bundle.swap_mask],
        np.log2(c.rows.loc[bundle.swap_mask, ["dose_b_um", "dose_a_um"]]).astype(np.float32),
    )


def test_regression_r2_is_uniform_coordinate_average():
    true = np.array([[0.0, 0.0], [1.0, 10.0], [2.0, 20.0]])
    predicted = true + 1
    assert regression_metrics(true, predicted)["r2"] == pytest.approx(1 - (3 / 2 + 3 / 200) / 2)
