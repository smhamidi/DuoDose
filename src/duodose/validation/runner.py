"""Resumable six-benchmark suite; each split owns a fresh two-stage experiment."""

from __future__ import annotations

import copy
import logging
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader
from sklearn.linear_model import Ridge

from ..config import load_config
from ..data import _atomic_npz, _atomic_parquet, _verify_files, extract_expression
from ..models import DuoDoseModel
from ..preprocess import preprocess_sources
from ..training import _state_fingerprint, train_stage
from ..utils import (
    atomic_json,
    environment_info,
    fingerprint,
    guard_output,
    load_checkpoint,
    read_json,
    resolve_device,
    sha256_file,
)
from .data import Corpus, SplitBundle
from .evaluator import Evaluator
from .splits import audit_split, benchmark_splits, inhibition_bins, stratified_folds

LOGGER = logging.getLogger(__name__)
BENCHMARKS = ["warm_ic50", "warm_full", "cold_drug", "cold_cell", "cold_pair", "permutation"]
SPLIT_ARTIFACTS = (
    "predictions.parquet",
    "split_indices.npz",
    "split.json",
    "leakage_audit.json",
    "expression_transform.npz",
    "extra_transforms.json",
    "vae/best.pt",
    "model/best.pt",
)
DEFAULTS = dict(
    seed=42,
    benchmarks=BENCHMARKS,
    repetitions=50,
    cold_drug_limit=None,
    cold_cell_limit=None,
    permutation_fold_limit=None,
    inhibition_bin_width=0.05,
    sparse_bins="merge_adjacent",
    pair_ineligible="train_only",
    pair_folds=5,
    pair_split_seed=42,
    inner_folds=5,
    weighted_loss=True,
    cell_features="expression",
    grid_scale="original",
    tolerance=0.05,
    tolerances=[i / 100 for i in range(1, 11)],
    baseline_curves=None,
    baselines=["training_mean", "inhibition_ridge"],
)


def load_suite(path: Path) -> dict:
    with path.open() as handle:
        supplied = yaml.safe_load(handle)
    if not isinstance(supplied, dict) or set(supplied) - {"settings", "datasets"}:
        raise ValueError("Validation YAML requires settings and datasets")
    settings = {**DEFAULTS, **supplied.get("settings", {})}
    if set(settings) != set(DEFAULTS):
        raise ValueError(f"Unknown validation settings: {set(settings) - set(DEFAULTS)}")
    if (
        not isinstance(settings["baselines"], list)
        or len(set(settings["baselines"])) != len(settings["baselines"])
        or set(settings["baselines"]) - {"training_mean", "inhibition_ridge"}
    ):
        raise ValueError("baselines must be a unique subset of training_mean,inhibition_ridge")
    for key, minimum in (
        ("seed", 0),
        ("repetitions", 1),
        ("pair_folds", 2),
        ("pair_split_seed", 0),
        ("inner_folds", 2),
    ):
        if type(settings[key]) is not int or settings[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    for key in ("cold_drug_limit", "cold_cell_limit", "permutation_fold_limit"):
        limit = settings[key]
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError(f"{key} must be null or a positive integer")
    if (settings["permutation_fold_limit"] or 5) > 5:
        raise ValueError("permutation_fold_limit cannot exceed the five matched folds")
    if (
        not isinstance(settings["benchmarks"], list)
        or not settings["benchmarks"]
        or set(settings["benchmarks"]) - set(BENCHMARKS)
        or len(set(settings["benchmarks"])) != len(settings["benchmarks"])
    ):
        raise ValueError(f"benchmarks must be a unique subset of {BENCHMARKS}")
    if type(settings["weighted_loss"]) is not bool or settings["cell_features"] not in {
        "expression",
        "expression_mutation_cnv",
    }:
        raise ValueError("Invalid weighted_loss or cell_features setting")
    inhibition_bins(np.array([0.5]), settings["inhibition_bin_width"])
    if settings["sparse_bins"] not in {"merge_adjacent", "error"} or settings[
        "pair_ineligible"
    ] not in {"train_only", "error"}:
        raise ValueError("Invalid sparse_bins or pair_ineligible policy")
    if not np.isfinite(settings["tolerance"]) or settings["tolerance"] < 0:
        raise ValueError("Invalid inhibition tolerance")
    # Validate evaluator settings before any training.
    empty = pd.DataFrame(
        columns=["matrix_id", "cell_id", "drug_a", "drug_b", "dose_a_um", "dose_b_um", "inhibition"]
    ).astype({"dose_a_um": float, "dose_b_um": float, "inhibition": float})
    Evaluator(empty, settings["tolerance"], settings["tolerances"], settings["grid_scale"])
    datasets = supplied.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        raise ValueError("datasets must be a nonempty list")
    for entry in datasets:
        if (
            not isinstance(entry, dict)
            or "config" not in entry
            or set(entry) - {"config", "source_dir", "expression_dir", "mutation", "cnv"}
        ):
            raise ValueError("Invalid dataset entry")
        if settings["cell_features"] == "expression_mutation_cnv" and not {
            "mutation",
            "cnv",
        } <= set(entry):
            raise ValueError(
                "Combined cell features require mutation and cnv NPZ paths for every dataset"
            )
    return {"settings": settings, "datasets": datasets}


def prepare_corpus(config, entry: dict) -> Corpus:
    from ..cli import artifact_paths

    source, expression, _ = artifact_paths(config)
    source = Path(entry.get("source_dir", source))
    expression = Path(entry.get("expression_dir", expression))
    for path in (source, expression):
        guard_output(path, Path(config.dataset_root))
    # Explicit source paths are existing verified imports; defaults use existing extractors.
    if "source_dir" not in entry:
        preprocess_sources(
            Path(config.dataset_root),
            asdict(config.sources),
            source,
            dataset_name=config.dataset_name,
            reference_dataset_name=config.cell_reference_dataset,
        )
    if "expression_dir" not in entry:
        extract_expression(
            Path(config.dataset_root),
            pd.read_parquet(source / "cells.parquet"),
            expression,
            dataset_name=config.dataset_name,
            reference_dataset_name=config.cell_reference_dataset,
        )
    manifest = read_json(source / "source_manifest.json")
    if manifest.get("dataset_name") != config.dataset_name or manifest.get("config") != asdict(
        config.sources
    ):
        raise ValueError("Imported source manifest does not match dataset/source configuration")
    return Corpus.load(
        source, expression, *[Path(entry[k]) if entry.get(k) else None for k in ("mutation", "cnv")]
    )


def _seed(base: int, benchmark: str, repetition: int, fold: int, dataset: str = "") -> int:
    # Deterministic independent initialization per split; B6 variants share a seed.
    offset = int(fingerprint([dataset, benchmark, repetition, fold])[:8], 16)
    return (base + offset) % (2**32 - 1)


@torch.no_grad()
def predict(bundle, config, checkpoint: Path, indices: np.ndarray):
    device = resolve_device(config.device)
    model = DuoDoseModel(
        bundle.cell_features.shape[1], bundle.drug_features.shape[1], config.vae, config.model
    ).to(device)
    saved = load_checkpoint(checkpoint)
    assert (
        saved["selection_only"] and saved["dataset_fingerprint"] == bundle.manifest["fingerprint"]
    )
    model.load_state_dict(saved["model_state"], strict=True)
    model.eval()
    assert all(not p.requires_grad for p in model.vae_encoder.parameters())
    encoder_state = _state_fingerprint(model.vae_encoder.state_dict())
    vae_saved = load_checkpoint(checkpoint.parent.parent / "vae" / "best.pt")
    trained_encoder = {
        k.removeprefix("encoder."): v
        for k, v in vae_saved["model_state"].items()
        if k.startswith("encoder.")
    }
    assert encoder_state == _state_fingerprint(
        trained_encoder
    ), "Frozen encoder changed during Stage 2"
    outputs, swapped = [], []
    for raw in DataLoader(
        bundle.dataset("test"), batch_size=config.evaluation.batch_size, shuffle=False
    ):
        batch = {k: v.to(device) for k, v in raw.items()}
        assert np.isin(raw["index"].numpy(), indices).all()
        p = model(batch["cell"], batch["inhibition"], batch["drug_a"], batch["drug_b"])
        q = model(batch["cell"], batch["inhibition"], batch["drug_b"], batch["drug_a"])
        outputs.append(p.mixture_mean.cpu().numpy())
        swapped.append(q.mixture_mean.flip(-1).cpu().numpy())
    prediction, swap = np.concatenate(outputs), np.concatenate(swapped)
    difference = np.abs(prediction - swap)
    return prediction, {
        "swap_mean_absolute_log2_coordinate_difference": float(difference.mean()),
        "swap_max_absolute_log2_coordinate_difference": float(difference.max()),
        "encoder_unchanged": True,
        "encoder_state_sha256": encoder_state,
    }


def execute_split(corpus, split, config, settings, directory: Path, evaluator: Evaluator):
    audit = audit_split(corpus.rows, split, settings["inhibition_bin_width"])
    effective = copy.deepcopy(config)
    effective.seed = _seed(
        config.seed, split.benchmark, split.repetition, split.fold, config.dataset_name
    )
    bundle = SplitBundle(corpus, split, effective, settings)
    directory.mkdir(parents=True, exist_ok=True)
    audit.update(bundle.audit)
    audit["outer_stratification_bin_mapping"] = split.metadata.get("stratification_bin_mapping", {})
    atomic_json(directory / "leakage_audit.json", audit)
    _atomic_npz(
        directory / "split_indices.npz",
        train=split.train,
        test=split.test,
        main_fit=bundle.fit_indices,
        main_validation=bundle.validation_indices,
        vae_fit=bundle.vae_train_indices,
        vae_validation=bundle.vae_validation_indices,
        swapped_indices=np.flatnonzero(bundle.swap_mask),
    )
    bundle.expression_transform.save(directory / "expression_transform.npz")
    atomic_json(directory / "extra_transforms.json", bundle.extra_transforms)
    atomic_json(
        directory / "split.json",
        {
            "benchmark": split.benchmark,
            "repetition": split.repetition,
            "fold": split.fold,
            "variant": split.variant,
            "held_out": split.held_out,
            "seed": effective.seed,
            "fingerprint": bundle.manifest["fingerprint"],
            **split.metadata,
        },
    )
    for stage in ("vae", "model"):
        last = directory / stage / "last.pt"
        stage_dir = directory / stage
        if stage_dir.exists() and any(stage_dir.iterdir()) and not last.exists():
            # A hard kill may occur after writing experiment.json but before the
            # first recoverable checkpoint. Preserve that attempt and restart fresh.
            orphan = directory / f"{stage}_uncheckpointed"
            suffix = 0
            while orphan.exists():
                suffix += 1
                orphan = directory / f"{stage}_uncheckpointed_{suffix}"
            stage_dir.rename(orphan)
        selected = train_stage(
            bundle,
            effective,
            directory,
            stage,
            vae_checkpoint=directory / "vae" / "best.pt" if stage == "model" else None,
            resume=last if last.exists() else None,
        )
        if selected.name != "best.pt":
            return None
    prediction, symmetry = predict(bundle, effective, directory / "model" / "best.pt", split.test)
    metrics, frame = evaluator.evaluate(
        bundle.observations.iloc[split.test].drop(columns="split"),
        bundle.targets[split.test],
        prediction,
    )
    metrics.update(symmetry)
    baselines = {}
    baseline_files = []
    if split.benchmark == "warm_full":
        x = bundle.observations.inhibition.to_numpy()[:, None]
        fit = bundle.fit_indices
        for name in settings["baselines"]:
            if name == "training_mean":
                baseline_prediction = np.tile(
                    bundle.targets[fit].mean(axis=0), (len(split.test), 1)
                )
            else:
                baseline_prediction = (
                    Ridge(alpha=1.0).fit(x[fit], bundle.targets[fit]).predict(x[split.test])
                )
            baseline_metrics, baseline_frame = evaluator.evaluate(
                bundle.observations.iloc[split.test].drop(columns="split"),
                bundle.targets[split.test],
                baseline_prediction,
            )
            filename = f"baseline_{name}.parquet"
            _atomic_parquet(directory / filename, baseline_frame)
            baseline_files.append(filename)
            baselines[name] = baseline_metrics
    _atomic_parquet(directory / "predictions.parquet", frame)
    paths = [*SPLIT_ARTIFACTS, *baseline_files]
    result = {
        "dataset": config.dataset_name,
        "benchmark": split.benchmark,
        "repetition": split.repetition,
        "fold": split.fold,
        "variant": split.variant,
        "metrics": metrics,
        "baselines": baselines,
        "vae_initialization": read_json(directory / "vae" / "experiment.json")[
            "initial_parameter_fingerprint"
        ],
        "artifacts": {name: sha256_file(directory / name) for name in paths},
        **split.metadata,
    }
    atomic_json(directory / "result.json", result)
    finalize_completed_split(directory, expected=result)
    return result


def finalize_completed_split(directory: Path, *, expected: dict | None = None) -> dict:
    """Verify committed results before pruning only completed-split last.pt files.

    Called on publication and on resume. If interrupted between the two unlinks,
    the result remains authoritative and a later resume finishes cleanup without
    re-entering either training stage. Nothing is removed on verification failure.
    """
    result = read_json(directory / "result.json")
    required_fields = {
        "dataset",
        "benchmark",
        "repetition",
        "fold",
        "variant",
        "metrics",
        "artifacts",
    }
    if not isinstance(result, dict) or not required_fields <= result.keys():
        raise ValueError(f"Completed split result is incomplete: {directory}")
    # Canonical encoding rejects nonfinite numbers accepted by permissive JSON
    # readers. A malformed completion record must never authorize deletion.
    identity = fingerprint(result)
    if expected is not None and identity != fingerprint(expected):
        raise ValueError(f"Completed split result changed: {directory}")
    required_metrics = {
        f"{metric}_{scale}"
        for metric in ("mae", "mse", "rmse", "r2")
        for scale in ("log2", "original")
    } | {"n", "accuracy_pct", "dev_x", "dev_50", "tolerances", "tpr"}
    baselines = result.get("baselines", {})
    if not isinstance(baselines, dict):
        raise ValueError(f"Completed split baseline results are invalid: {directory}")
    for metrics in (result["metrics"], *baselines.values()):
        if not isinstance(metrics, dict) or not required_metrics <= metrics.keys():
            raise ValueError(f"Completed split metrics are incomplete: {directory}")
        if any(
            not isinstance(metrics[key], list) or len(metrics[key]) != 10
            for key in ("tolerances", "tpr")
        ):
            raise ValueError(f"Completed split coverage curve is incomplete: {directory}")
    if result["metrics"].get("encoder_unchanged") is not True:
        raise ValueError(f"Completed split lacks verified frozen encoder evidence: {directory}")
    artifacts = result.get("artifacts", {})
    required = set(SPLIT_ARTIFACTS) | {f"baseline_{name}.parquet" for name in baselines}
    if not isinstance(artifacts, dict) or not required <= artifacts.keys():
        raise ValueError(f"Completed split has an incomplete artifact inventory: {directory}")
    try:
        _verify_files(directory, artifacts, "Completed split")
    except ValueError as exc:
        raise ValueError(f"Completed split artifact changed: {directory}") from exc
    for stage in ("vae", "model"):
        last = directory / stage / "last.pt"
        if last.exists():
            last.unlink(missing_ok=True)
            LOGGER.info("Removed verified completed-split restart checkpoint %s", last)
    return result


def run_validation(
    suite_path: Path, output: Path, *, resume=False, plan_only=False, max_splits: int | None = None
):
    suite = load_suite(suite_path)
    settings = suite["settings"]
    if max_splits is not None and max_splits < 1:
        raise ValueError("max_splits must be positive")
    configs = [load_config(Path(entry["config"])) for entry in suite["datasets"]]
    if len({c.dataset_name for c in configs}) != len(configs):
        raise ValueError("Dataset names must be unique")
    for config in configs:
        guard_output(output, Path(config.dataset_root))
    identity = {
        "schema": "validation-v1",
        "suite": suite,
        "configs": [c.to_dict() for c in configs],
        "environment": environment_info(),
        "imports": {
            str(entry[key]): sha256_file(Path(entry[key]))
            for entry in suite["datasets"]
            for key in ("mutation", "cnv")
            if entry.get(key)
        },
    }
    if settings["baseline_curves"]:
        identity["baseline_curves_sha256"] = sha256_file(Path(settings["baseline_curves"]))
    design_path = output / "design.json"
    if output.exists() and any(output.iterdir()):
        if (
            not resume
            or not design_path.exists()
            or read_json(design_path)["fingerprint"] != fingerprint(identity)
        ):
            raise ValueError(
                "Nonempty validation output requires --resume with identical configuration, imports and source code"
            )
    atomic_json(design_path, {**identity, "fingerprint": fingerprint(identity)})
    completed, planned, executed = 0, 0, 0
    inventory = []
    for config, entry in zip(configs, suite["datasets"]):
        corpus = prepare_corpus(config, entry)
        dataset_dir = output / config.dataset_name
        lineage_path = dataset_dir / "corpus.json"
        if lineage_path.exists() and read_json(lineage_path) != corpus.lineage:
            raise ValueError("Raw corpus lineage changed on resume")
        atomic_json(lineage_path, corpus.lineage)
        # Preflight every planned split before spending any training time on this dataset.
        counts = {}
        held_out = {"cold_drug": [], "cold_cell": []}
        permutation_folds = []
        for split in benchmark_splits(corpus.rows, settings):
            audit_split(corpus.rows, split, settings["inhibition_bin_width"])
            labels = inhibition_bins(
                corpus.rows.iloc[split.train].inhibition.to_numpy(),
                settings["inhibition_bin_width"],
            )
            next(
                stratified_folds(
                    labels,
                    settings["inner_folds"],
                    _seed(
                        config.seed,
                        split.benchmark,
                        split.repetition,
                        split.fold,
                        config.dataset_name,
                    ),
                    settings["sparse_bins"],
                )
            )
            counts[split.benchmark] = counts.get(split.benchmark, 0) + 1
            if split.benchmark in held_out:
                held_out[split.benchmark].append(split.held_out)
            if split.benchmark == "permutation" and split.variant == "original":
                permutation_folds.append(split.fold)
        inventory.append(
            {
                "dataset": config.dataset_name,
                "splits": counts,
                "records": len(corpus.rows),
                "cold_drug": {
                    "available": len(set(corpus.rows.drug_a) | set(corpus.rows.drug_b)),
                    "selected": held_out["cold_drug"],
                },
                "cold_cell": {
                    "available": corpus.rows.cell_id.nunique(),
                    "selected": held_out["cold_cell"],
                },
                "permutation_matched_folds": permutation_folds,
            }
        )
        planned += sum(counts.values())
        atomic_json(
            output / "plan.json",
            {
                "datasets": inventory,
                "planned_splits": planned,
                "stage_trainings": 2 * planned,
                "warm_split_seeds": list(range(settings["repetitions"])),
                "settings": settings,
            },
        )
        LOGGER.info(
            "%s: %d positive-dose records; %s", config.dataset_name, len(corpus.rows), counts
        )
        if plan_only:
            continue
        evaluator = Evaluator(
            corpus.grid, settings["tolerance"], settings["tolerances"], settings["grid_scale"]
        )
        for split in benchmark_splits(corpus.rows, settings):
            audit_split(corpus.rows, split, settings["inhibition_bin_width"])
            directory = dataset_dir / split.name
            result_path = directory / "result.json"
            if result_path.exists():
                finalize_completed_split(directory)
                completed += 1
                continue
            if max_splits is not None and executed >= max_splits:
                atomic_json(
                    output / "progress.json",
                    {"status": "partial", "completed": completed, "planned_so_far": planned},
                )
                return {"status": "partial", "completed": completed}
            LOGGER.info("Starting %s / %s", config.dataset_name, split.name)
            result = execute_split(corpus, split, config, settings, directory, evaluator)
            if result is None:
                atomic_json(
                    output / "progress.json",
                    {"status": "interrupted", "split": str(directory), "completed": completed},
                )
                return {"status": "interrupted", "completed": completed}
            completed += 1
            executed += 1
            atomic_json(
                output / "progress.json",
                {"status": "running", "completed": completed, "planned_so_far": planned},
            )
    status = "planned" if plan_only else "complete"
    if not plan_only:
        from .visualize_and_report import generate_report

        generate_report(output, output / "report", settings.get("baseline_curves"))
    result = {"status": status, "completed": completed, "planned": planned}
    atomic_json(output / "progress.json", result)
    return result
