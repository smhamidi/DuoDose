"""Scientific validation contracts independent of trained model performance."""

import copy
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from duodose.config import ExperimentConfig
from duodose.validation.data import Corpus, SplitBundle
from duodose.validation.evaluator import Evaluator, regression_metrics
from duodose.validation.splits import Split, audit_split, benchmark_splits, inhibition_bins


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


def corpus(drug_count=3):
    rows = []
    drugs = [f"d{i}" for i in range(drug_count)]
    for cell in range(6):
        for a, b in combinations(drugs, 2):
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
        drugs,
        np.eye(drug_count, dtype=np.float32),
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


def test_preliminary_splits_preserve_full_partitions_and_select_identities_reproducibly():
    from collections import Counter
    from duodose.validation.runner import load_suite

    rows = corpus(drug_count=6).rows
    s = load_suite(Path("configs/validation_preliminary.yaml"))["settings"]
    preliminary = list(benchmark_splits(rows, s))
    assert Counter(p.benchmark for p in preliminary) == {
        "warm_ic50": 5,
        "warm_full": 5,
        "cold_drug": 5,
        "cold_cell": 5,
        "cold_pair": 5,
        "permutation": 4,
    }
    full_settings = {
        **s,
        "cold_drug_limit": None,
        "cold_cell_limit": None,
        "permutation_fold_limit": None,
    }
    full = {p.name: p for p in benchmark_splits(rows, full_settings)}
    for p, repeated in zip(preliminary, benchmark_splits(rows, s)):
        audit_split(rows, p, s["inhibition_bin_width"])
        assert p.name == repeated.name and p.held_out == repeated.held_out
        np.testing.assert_array_equal(p.train, repeated.train)
        np.testing.assert_array_equal(p.test, repeated.test)
        # Limits select full protocols' existing partitions, never subsample records.
        np.testing.assert_array_equal(p.train, full[p.name].train)
        np.testing.assert_array_equal(p.test, full[p.name].test)
    for benchmark in ("warm_full", "cold_pair"):
        tests = np.concatenate([p.test for p in preliminary if p.benchmark == benchmark])
        np.testing.assert_array_equal(np.sort(tests), np.arange(len(rows)))
    other_seed = list(benchmark_splits(rows, {**s, "seed": 43}))
    for benchmark in ("cold_drug", "cold_cell"):
        chosen = {p.held_out for p in preliminary if p.benchmark == benchmark}
        others = {p.held_out for p in other_seed if p.benchmark == benchmark}
        assert len(chosen) == 5 and chosen != others
        assert chosen != {f"{'d' if benchmark == 'cold_drug' else 'c'}{k}" for k in range(5)}
    permutation = [p for p in preliminary if p.benchmark == "permutation"]
    assert [p.fold for p in permutation] == [0, 0, 1, 1]
    assert [p.variant for p in permutation] == ["original", "modified"] * 2


def test_all_preliminary_configs_agree_and_full_suites_remain_unlimited():
    from duodose.validation.runner import load_suite

    shared = load_suite(Path("configs/validation_preliminary.yaml"))
    names = ["astra_zeneca", "oneil", "nci_almanac"]
    assert shared["datasets"] == [{"config": f"configs/{name}.yaml"} for name in names]
    for name in [None, *names]:
        suffix = f"_{name}" if name else ""
        preliminary = load_suite(Path(f"configs/validation_preliminary{suffix}.yaml"))
        full = load_suite(Path(f"configs/validation{suffix}.yaml"))
        assert preliminary["settings"] == shared["settings"]
        assert preliminary["datasets"] == full["datasets"]
        for key in ("cold_drug_limit", "cold_cell_limit", "permutation_fold_limit"):
            assert full["settings"][key] is None
        assert full["settings"]["repetitions"] == 50
        unchanged = set(full["settings"]) - {
            "repetitions",
            "cold_drug_limit",
            "cold_cell_limit",
            "permutation_fold_limit",
        }
        assert all(preliminary["settings"][k] == full["settings"][k] for k in unchanged)


@pytest.mark.parametrize(
    "key,value",
    [
        ("cold_drug_limit", 0),
        ("cold_drug_limit", True),
        ("cold_cell_limit", -1),
        ("cold_cell_limit", 2.5),
        ("permutation_fold_limit", 0),
        ("permutation_fold_limit", 6),
    ],
)
def test_invalid_preliminary_limits_fail_before_training(tmp_path, key, value):
    import yaml
    from duodose.validation.runner import load_suite

    path = tmp_path / "suite.yaml"
    path.write_text(yaml.safe_dump({"settings": {key: value}, "datasets": [{"config": "unused"}]}))
    with pytest.raises(ValueError, match=key):
        load_suite(path)


def test_preliminary_cold_limit_cannot_silently_drop_missing_identities():
    s = settings()
    s.update(benchmarks=["cold_drug"], cold_drug_limit=5)
    with pytest.raises(ValueError, match="3 available identities"):
        list(benchmark_splits(corpus().rows, s))


@pytest.mark.parametrize("repetitions", [1, 2])
def test_warm_summary_retains_undefined_r2_for_single_and_repeated_cv(repetitions):
    from duodose.validation.visualize_and_report import METRICS, _format, _summary_units

    frame = pd.DataFrame(
        [
            {
                "benchmark": "warm_full",
                "repetition": r,
                "fold": k,
                **{m: None if m.startswith("r2_") else float(k) for m in METRICS},
            }
            for r in range(repetitions)
            for k in range(5)
        ]
    )
    units, _ = _summary_units(frame)
    assert len(units) == (5 if repetitions == 1 else 2)
    for scale in ("log2", "original"):
        assert units[f"r2_{scale}"].isna().all()
        assert _format(units[f"r2_{scale}"]) == "undefined"
    assert units.mae_log2.mean() == 2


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
    from duodose.validation.splits import stratification_labels, stratified_folds

    labels = np.array([-20] + [0] * 10 + [1] * 10 + [30])
    merged, mapping = stratification_labels(labels, 5)
    assert len(merged) == len(labels)
    assert mapping["-20"] == mapping["0"]
    assert mapping["30"] == mapping["1"]
    tests = [test for _, test in stratified_folds(labels, 5, 42)]
    assert sorted(np.concatenate(tests)) == list(range(len(labels)))
    with pytest.raises(ValueError, match="sparse"):
        stratified_folds(labels, 5, 42, "error")


@pytest.mark.parametrize("preliminary", [False, True], ids=["full", "preliminary"])
def test_suite_runs_all_six_benchmarks_and_resumes_three_datasets(
    tmp_path, monkeypatch, preliminary
):
    import yaml
    from duodose.validation import runner
    from duodose.utils import read_json, load_checkpoint, sha256_file

    source = corpus(drug_count=6 if preliminary else 3)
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
    suite_settings = (
        runner.load_suite(Path("configs/validation_preliminary.yaml"))["settings"]
        if preliminary
        else {"repetitions": 2, "inhibition_bin_width": 0.1, "pair_folds": 3}
    )
    suite.write_text(
        yaml.safe_dump(
            {
                "settings": suite_settings,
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
    assert complete["completed"] == 3 * (29 if preliminary else 42)
    assert completed_path.stat().st_mtime_ns == timestamp
    assert len(list((output / "report").glob("table*.tex"))) == 4
    assert len(list((output / "report").glob("*.pdf"))) == 5
    assert read_json(output / "progress.json")["status"] == "complete"
    table = pd.read_csv(output / "report/table1_regression.csv")
    warm = table.loc[table.Benchmark.isin(["Warm IC50", "Warm full range"])]
    assert warm.Units.eq(5 if preliminary else 2).all()
    assert warm.Aggregation.eq(
        "folds (single repetition)" if preliminary else "repetition means"
    ).all()
    baseline = pd.read_csv(output / "report/baseline_comparison.csv")
    assert baseline.Units.eq(5 if preliminary else 2).all()
    if preliminary:
        plan = read_json(output / "plan.json")
        assert plan["planned_splits"] == 87 and plan["stage_trainings"] == 174
        for dataset_scope in plan["datasets"]:
            assert len(dataset_scope["cold_drug"]["selected"]) == 5
            assert len(dataset_scope["cold_cell"]["selected"]) == 5
            assert dataset_scope["cold_drug"]["available"] == 6
            assert dataset_scope["cold_cell"]["available"] == 6
            assert dataset_scope["permutation_matched_folds"] == [0, 1]
        report = read_json(output / "report/report.json")
        assert report["benchmark_scope"] == plan["datasets"]
        assert report["suite_settings"] == plan["settings"]
        assert report["status"] == "complete"
        assert pd.read_csv(output / "report/table4_drug_order.csv").Units.eq(2).all()
        assert len(pd.read_csv(output / "report/paired_permutation.csv")) == 3 * 2
        per_fold = pd.read_csv(output / "report/per_fold.csv")
        for _, row in warm.iterrows():
            name = "warm_ic50" if row.Benchmark == "Warm IC50" else "warm_full"
            values = per_fold.loc[
                (per_fold.dataset == row.Dataset) & (per_fold.benchmark == name), "mae_log2"
            ]
            mean, sd = map(float, row["MAE (Log)"].split(" ± "))
            assert mean == pytest.approx(values.mean(), rel=1e-4)
            assert sd == pytest.approx(values.std(ddof=1), rel=1e-3)
    assert "baseline_folds_matched" not in pd.read_csv(output / "report/per_fold.csv")
    results = [read_json(p) for p in output.glob("*/*/repeat_*/fold_*/*/result.json")]
    assert all(r["metrics"]["encoder_unchanged"] for r in results)
    assert not list(output.rglob("last.pt"))
    assert not list(output.rglob("epoch_*.pt"))
    for checkpoint in output.glob("*/*/repeat_*/fold_*/*/vae/best.pt"):
        selected = load_checkpoint(checkpoint)
        assert selected["vae_encoder_only"]
        assert all(name.startswith("encoder.") for name in selected["model_state"])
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
    # Once finalized, every split must resume without re-entering training.
    # All tables, metadata and rendered PNGs regenerate exactly from the same
    # predictions, even though neither stage has a last.pt anymore.
    report_hashes = {
        path.name: sha256_file(path)
        for path in (output / "report").iterdir()
        if path.suffix in {".csv", ".md", ".tex", ".png", ".json"}
    }

    def reject_training(*args, **kwargs):
        raise AssertionError("A finalized split must not train again")

    monkeypatch.setattr(runner, "train_stage", reject_training)
    assert runner.run_validation(suite, output, resume=True) == complete
    assert all(
        sha256_file(output / "report" / name) == digest for name, digest in report_hashes.items()
    )
    assert completed_path.stat().st_mtime_ns == timestamp
    # Tampering cannot be silently accepted as a completed cached result.
    prediction = completed_path.parent / "predictions.parquet"
    with prediction.open("ab") as handle:
        handle.write(b"tamper")
    with pytest.raises(ValueError, match="artifact changed"):
        runner.run_validation(suite, output, resume=True)


def test_pair_assignment_repairs_coverage_without_dropping_groups():
    from duodose.validation.splits import repair_pair_assignment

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
    from duodose.validation.runner import DEFAULTS
    from duodose.validation.splits import stratified_folds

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
    from duodose.models import ModelConfig, DuoDoseModel, VAEConfig, mixture_nll
    from duodose.training import _loss

    model = DuoDoseModel(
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


@pytest.fixture
def split_run_context(tmp_path):
    from duodose.config import config_from_dict

    c, s = corpus(), settings()
    s.update(
        benchmarks=["warm_full"], repetitions=1, baselines=["training_mean", "inhibition_ridge"]
    )
    config = config_from_dict(
        {
            "dataset_root": str(tmp_path / "dataset"),
            "threads": 1,
            "features": {"n_genes": 4},
            "vae": {"hidden_dims": [4], "latent_dim": 2},
            "model": {
                "encoder_dim": 2,
                "encoder_hidden_dim": 4,
                "mf_dim": 2,
                "deep_hidden_dims": [4],
                "deep_dim": 4,
                "mixture_components": 1,
            },
            "vae_training": {"epochs": 1, "batch_size": 16, "checkpoint_every_epochs": 1},
            "training": {"epochs": 1, "batch_size": 128, "checkpoint_every_epochs": 1},
        }
    )
    split = next(benchmark_splits(c.rows, s))
    return c, split, config, s, tmp_path / "split", Evaluator(c.grid)


@pytest.fixture
def committed_split_with_restarts(split_run_context, monkeypatch):
    from duodose.validation import runner

    finalize = runner.finalize_completed_split
    monkeypatch.setattr(
        runner, "finalize_completed_split", lambda directory, expected=None: expected
    )
    runner.execute_split(*split_run_context)
    monkeypatch.setattr(runner, "finalize_completed_split", finalize)
    return split_run_context[4]


def test_completed_split_cleanup_is_verified_idempotent_and_keeps_selected_models(
    committed_split_with_restarts,
):
    from duodose.utils import read_json, sha256_file
    from duodose.validation.runner import finalize_completed_split

    directory = committed_split_with_restarts
    result = read_json(directory / "result.json")
    before = {name: sha256_file(directory / name) for name in result["artifacts"]}
    timestamp = (directory / "result.json").stat().st_mtime_ns
    assert all((directory / stage / "last.pt").is_file() for stage in ("vae", "model"))
    assert finalize_completed_split(directory, expected=result) == result
    assert finalize_completed_split(directory) == result
    assert all(not (directory / stage / "last.pt").exists() for stage in ("vae", "model"))
    assert all(sha256_file(directory / name) == digest for name, digest in before.items())
    assert (directory / "result.json").stat().st_mtime_ns == timestamp


@pytest.mark.parametrize(
    "artifact",
    ["predictions.parquet", "vae/best.pt", "model/best.pt", "baseline_training_mean.parquet"],
)
def test_failed_artifact_verification_never_prunes_restarts(
    committed_split_with_restarts, artifact
):
    from duodose.utils import sha256_file
    from duodose.validation.runner import finalize_completed_split

    directory = committed_split_with_restarts
    before = {stage: sha256_file(directory / stage / "last.pt") for stage in ("vae", "model")}
    with (directory / artifact).open("ab") as handle:
        handle.write(b"tamper")
    with pytest.raises(ValueError, match="artifact changed"):
        finalize_completed_split(directory)
    assert all(
        sha256_file(directory / stage / "last.pt") == digest for stage, digest in before.items()
    )


def test_incomplete_artifact_inventory_never_prunes_restarts(committed_split_with_restarts):
    from duodose.utils import atomic_json, read_json
    from duodose.validation.runner import finalize_completed_split

    directory = committed_split_with_restarts
    result = read_json(directory / "result.json")
    result["artifacts"].pop("model/best.pt")
    atomic_json(directory / "result.json", result)
    with pytest.raises(ValueError, match="incomplete artifact inventory"):
        finalize_completed_split(directory)
    assert all((directory / stage / "last.pt").is_file() for stage in ("vae", "model"))


def test_cleanup_requires_committed_result(committed_split_with_restarts):
    from duodose.validation.runner import finalize_completed_split

    directory = committed_split_with_restarts
    (directory / "result.json").unlink()
    with pytest.raises(FileNotFoundError):
        finalize_completed_split(directory)
    assert all((directory / stage / "last.pt").is_file() for stage in ("vae", "model"))


def test_cleanup_interruption_between_unlinks_is_recoverable(
    committed_split_with_restarts, monkeypatch
):
    from pathlib import Path
    from duodose.utils import read_json
    from duodose.validation.runner import finalize_completed_split

    directory = committed_split_with_restarts
    expected = read_json(directory / "result.json")
    unlink = Path.unlink

    def interrupt_after_first_unlink(path, *args, **kwargs):
        unlink(path, *args, **kwargs)
        if path == directory / "vae/last.pt":
            raise OSError("interrupted cleanup")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", interrupt_after_first_unlink)
        with pytest.raises(OSError, match="interrupted cleanup"):
            finalize_completed_split(directory)
    assert not (directory / "vae/last.pt").exists()
    assert (directory / "model/last.pt").is_file()
    assert finalize_completed_split(directory) == expected
    assert not (directory / "model/last.pt").exists()


def test_failed_result_publication_preserves_restarts_and_resumes_without_updates(
    split_run_context, monkeypatch
):
    import torch
    from duodose.validation import runner
    from duodose.utils import sha256_file

    directory = split_run_context[4]
    writer = runner.atomic_json

    def fail_result(path, result):
        if path.name == "result.json":
            raise OSError("result publication interrupted")
        writer(path, result)

    with monkeypatch.context() as patch:
        patch.setattr(runner, "atomic_json", fail_result)
        with pytest.raises(OSError, match="result publication interrupted"):
            runner.execute_split(*split_run_context)
    assert not (directory / "result.json").exists()
    assert all((directory / stage / "last.pt").is_file() for stage in ("vae", "model"))
    before = {stage: sha256_file(directory / stage / "best.pt") for stage in ("vae", "model")}

    def reject_updates(*args, **kwargs):
        raise AssertionError("Completed stages must not perform another optimizer update")

    monkeypatch.setattr(torch.optim.Adam, "step", reject_updates)
    runner.execute_split(*split_run_context)
    assert all(
        sha256_file(directory / stage / "best.pt") == digest for stage, digest in before.items()
    )
    assert all(not (directory / stage / "last.pt").exists() for stage in ("vae", "model"))


def test_interrupted_split_retains_full_restarts_and_matches_uninterrupted_predictions(
    split_run_context, monkeypatch
):
    from duodose.validation import runner
    from duodose.utils import load_checkpoint
    from duodose.training import _state_fingerprint

    c, split, config, s, directory, evaluator = split_run_context
    train = runner.train_stage

    def interrupt_main(*args, **kwargs):
        if args[3] == "model":
            kwargs["stop_after_steps"] = 1
        return train(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(runner, "train_stage", interrupt_main)
        assert runner.execute_split(*split_run_context) is None
    assert not (directory / "result.json").exists()
    assert all((directory / stage / "last.pt").is_file() for stage in ("vae", "model"))
    assert any(
        name.startswith("decoder.")
        for name in load_checkpoint(directory / "vae/last.pt")["model_state"]
    )
    assert load_checkpoint(directory / "vae/best.pt")["vae_encoder_only"]
    resumed = runner.execute_split(*split_run_context)
    reference_dir = directory.with_name("uninterrupted")
    reference = runner.execute_split(c, split, config, s, reference_dir, evaluator)
    assert resumed["metrics"] == reference["metrics"]
    assert _state_fingerprint(
        load_checkpoint(directory / "model/best.pt")["model_state"]
    ) == _state_fingerprint(load_checkpoint(reference_dir / "model/best.pt")["model_state"])
    pd.testing.assert_frame_equal(
        pd.read_parquet(directory / "predictions.parquet"),
        pd.read_parquet(reference_dir / "predictions.parquet"),
        check_exact=True,
    )
    assert not list(directory.rglob("last.pt"))
    assert not list(directory.rglob("epoch_*.pt"))


@pytest.mark.parametrize(
    "damage", ["missing_metrics", "short_curve", "unverified_encoder", "nonfinite_metric"]
)
def test_invalid_completion_record_never_prunes_restarts(committed_split_with_restarts, damage):
    import json
    from duodose.utils import read_json
    from duodose.validation.runner import finalize_completed_split

    directory = committed_split_with_restarts
    result = read_json(directory / "result.json")
    if damage == "missing_metrics":
        result.pop("metrics")
    elif damage == "short_curve":
        result["metrics"]["tpr"] = [0.0]
    elif damage == "unverified_encoder":
        result["metrics"]["encoder_unchanged"] = False
    else:
        result["metrics"]["mae_log2"] = float("nan")
    (directory / "result.json").write_text(json.dumps(result))
    with pytest.raises(ValueError):
        finalize_completed_split(directory)
    assert all((directory / stage / "last.pt").is_file() for stage in ("vae", "model"))
