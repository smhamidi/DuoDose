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


def test_sparse_bins_merge_without_discarding_rows():
    from reverse_dose.validation.splits import stratification_labels, stratified_folds

    labels = np.array([-20] + [0] * 10 + [1] * 10 + [30])
    merged, mapping = stratification_labels(labels, 5)
    assert len(merged) == len(labels)
    assert mapping["-20"] == mapping["0"]
    assert mapping["30"] == mapping["1"]
    tests = [test for _, test in stratified_folds(labels, 5, 42)]
    assert sorted(np.concatenate(tests)) == list(range(len(labels)))
    with pytest.raises(ValueError, match="sparse"):
        stratified_folds(labels, 5, 42, "error")


def test_suite_runs_all_six_benchmarks_and_resumes_three_datasets(tmp_path, monkeypatch):
    import yaml
    from reverse_dose.validation import runner
    from reverse_dose.utils import read_json

    source = corpus()
    configs = []
    for name in ["AstraZeneca–DREAM", "ONeil-Merck", "NCI-ALMANAC"]:
        path = tmp_path / (name + ".yaml")
        path.write_text(
            yaml.safe_dump(
                dict(
                    dataset_root=str(tmp_path / "dataset"),
                    dataset_name=name,
                    features={"n_genes": 4},
                    threads=1,
                    vae={"hidden_dims": [4], "latent_dim": 2},
                    model={
                        "encoder_dim": 2,
                        "encoder_hidden_dim": 4,
                        "mf_dim": 2,
                        "deep_hidden_dims": [4],
                        "deep_dim": 4,
                        "mixture_components": 1,
                    },
                    vae_training={"epochs": 1, "batch_size": 16},
                    training={"epochs": 1, "batch_size": 256},
                )
            )
        )
        configs.append({"config": str(path)})
    suite = tmp_path / "validation.yaml"
    suite.write_text(
        yaml.safe_dump(
            {
                "settings": {"repetitions": 2, "inhibition_bin_width": 0.1, "pair_folds": 3},
                "datasets": configs,
            }
        )
    )
    monkeypatch.setattr(runner, "prepare_corpus", lambda config, entry: copy.deepcopy(source))
    output = tmp_path / "results"
    partial = runner.run_validation(suite, output, max_splits=1)
    assert partial["status"] == "partial"
    completed_path = next(output.glob("*/*/repeat_*/fold_*/*/result.json"))
    timestamp = completed_path.stat().st_mtime_ns
    complete = runner.run_validation(suite, output, resume=True)
    assert complete["status"] == "complete"
    assert complete["completed"] == 3 * (10 + 10 + 3 + 6 + 3 + 10)
    assert completed_path.stat().st_mtime_ns == timestamp
    assert len(list((output / "report").glob("table*.tex"))) == 4
    assert len(list((output / "report").glob("*.pdf"))) == 5
    assert read_json(output / "progress.json")["status"] == "complete"
    table = pd.read_csv(output / "report/table1_regression.csv")
    warm = table.loc[table.Benchmark.isin(["Warm IC50", "Warm full range"])]
    assert warm.Units.eq(2).all()
    assert warm.Aggregation.eq("repetition means").all()
    assert "baseline_folds_matched" not in pd.read_csv(output / "report/per_fold.csv")
    results = [read_json(p) for p in output.glob("*/*/repeat_*/fold_*/*/result.json")]
    assert all(r["metrics"]["encoder_unchanged"] for r in results)
    for dataset in ["AstraZeneca–DREAM", "ONeil-Merck", "NCI-ALMANAC"]:
        original = read_json(
            output / dataset / "permutation/repeat_000/fold_0000/original/result.json"
        )
        modified = read_json(
            output / dataset / "permutation/repeat_000/fold_0000/modified/result.json"
        )
        assert (
            original["metrics"]["encoder_state_sha256"]
            == modified["metrics"]["encoder_state_sha256"]
        )
    # Tampering cannot be silently accepted as a completed cached result.
    prediction = completed_path.parent / "predictions.parquet"
    with prediction.open("ab") as handle:
        handle.write(b"tamper")
    with pytest.raises(ValueError, match="artifact changed"):
        runner.run_validation(suite, output, resume=True)


def test_pair_assignment_repairs_coverage_without_dropping_groups():
    from reverse_dose.validation.splits import repair_pair_assignment

    unique = np.array(["a\x1fb", "a\x1fc", "b\x1fc", "c\x1fd", "d\x1fe", "e\x1ff", "d\x1ff"])
    inverse = np.repeat(np.arange(len(unique)), 10)
    labels = np.tile(np.arange(2), len(inverse) // 2)
    assignment = np.array([0, 0, 1, 2, 3, 4, 4])
    repaired, changes = repair_pair_assignment(unique, inverse, labels, assignment, 5, set())
    assert changes
    assert len(repaired) == len(unique)
    assert set(repaired) == set(range(5))
    for drug in "abcdef":
        incident = [i for i, pair in enumerate(unique) if drug in pair.split("\x1f")]
        assert len(set(repaired[incident])) > 1


def test_combined_metadata_transform_is_fitted_on_training_cells_only():
    c, s, config = corpus(), settings(), ExperimentConfig()
    s["cell_features"] = "expression_mutation_cnv"
    config.features.n_genes = 4
    c.mutation = np.random.default_rng(2).integers(0, 2, (6, 3)).astype(float)
    c.cnv = np.random.default_rng(4).normal(size=(6, 2))
    split = next(p for p in benchmark_splits(c.rows, s) if p.benchmark == "cold_cell")
    original = SplitBundle(c, split, config, s)
    c.cnv[0] = 1e10
    c.mutation[0] = 1
    changed = SplitBundle(c, split, config, s)
    assert original.cell_features.shape[1] == 4 + 3 + 2
    np.testing.assert_array_equal(original.cell_features[1:], changed.cell_features[1:])
    c.cnv = None
    with pytest.raises(ValueError, match="requires both"):
        SplitBundle(c, split, config, s)


def test_official_warm_protocol_uses_fifty_repetitions_and_seeds_zero_to_49():
    from sklearn.model_selection import KFold
    from reverse_dose.validation.runner import DEFAULTS
    from reverse_dose.validation.splits import stratified_folds

    c, s = corpus(), settings()
    assert DEFAULTS["repetitions"] == 50
    s.update(repetitions=50, benchmarks=["warm_ic50", "warm_full"])
    splits = list(benchmark_splits(c.rows, s))
    assert len(splits) == 500
    ic50 = np.flatnonzero(c.rows.inhibition.between(0.45, 0.55))
    bins = inhibition_bins(c.rows.inhibition.to_numpy(), s["inhibition_bin_width"])
    for benchmark in s["benchmarks"]:
        group = [p for p in splits if p.benchmark == benchmark]
        assert set(p.repetition for p in group) == set(range(50))
        for r in (0, 49):
            actual = [p for p in group if p.repetition == r]
            expected = (
                KFold(5, shuffle=True, random_state=r).split(ic50)
                if benchmark == "warm_ic50"
                else stratified_folds(bins, 5, r)
            )
            for split, (_, test) in zip(actual, expected):
                np.testing.assert_array_equal(
                    split.test, ic50[test] if benchmark == "warm_ic50" else test
                )
                assert split.metadata["split_seed"] == r
                audit_split(c.rows, split, s["inhibition_bin_width"])


def test_weighted_likelihood_changes_only_training_objective():
    import torch
    from reverse_dose.models import ModelConfig, ReverseDoseModel, VAEConfig, mixture_nll
    from reverse_dose.training import _loss

    model = ReverseDoseModel(
        3,
        2,
        VAEConfig(hidden_dims=(4,), latent_dim=2),
        ModelConfig(
            encoder_dim=2,
            encoder_hidden_dim=4,
            mf_dim=2,
            deep_hidden_dims=(4,),
            deep_dim=4,
            mixture_components=1,
        ),
    )
    batch = {
        "cell": torch.ones(2, 3),
        "drug_a": torch.ones(2, 2),
        "drug_b": torch.zeros(2, 2),
        "inhibition": torch.tensor([[0.2], [0.9]]),
        "target": torch.tensor([[0.0, 1.0], [-2.0, -1.0]]),
        "weight": torch.tensor([0.2, 1.8]),
    }
    parameters = model(batch["cell"], batch["inhibition"], batch["drug_a"], batch["drug_b"])
    per_row = mixture_nll(parameters, batch["target"], reduction="none")
    assert torch.allclose(
        _loss(model, batch, "model", 1.0)["loss"], (per_row * batch["weight"]).mean()
    )
    assert torch.allclose(
        _loss(model, batch, "model", 1.0, validation=True)["loss"], per_row.mean()
    )
