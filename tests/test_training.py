"""CPU experiment continuity, lineage, and metadata-only selection tests."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

from duodose import training
from duodose.config import ExperimentConfig, TrainingConfig
from duodose.models import ModelConfig, VAEConfig, vae_loss
from duodose.utils import load_checkpoint, sha256_file


class SyntheticResponses(Dataset):
    """Small measured response rows with disjoint final validation cells."""

    def __init__(self, cell_features: np.ndarray, drug_features: np.ndarray, split: str):
        self.cells = torch.from_numpy(cell_features)
        self.drugs = torch.from_numpy(drug_features)
        self.cell_ids = list(range(6)) * 2 + [0] if split == "train" else [6] * 5

    def __len__(self) -> int:
        return len(self.cell_ids)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "cell": self.cells[self.cell_ids[index]],
            "drug_a": self.drugs[index % 3],
            "drug_b": self.drugs[(index + 1) % 3],
            "inhibition": torch.tensor([0.1 + 0.05 * index], dtype=torch.float32),
            "target": torch.tensor([0.1 * index, 0.05 * index + 0.2], dtype=torch.float32),
        }


@dataclass
class SyntheticBundle:
    """DataBundle's public training interface, independent of source parsing."""

    cell_features: np.ndarray
    vae_features: np.ndarray
    drug_features: np.ndarray
    vae_train_indices: np.ndarray
    vae_validation_indices: np.ndarray
    manifest: dict[str, str]

    def dataset(self, split: str) -> SyntheticResponses:
        assert split in {"train", "validation"}
        return SyntheticResponses(self.cell_features, self.drug_features, split)


@pytest.fixture
def bundle() -> SyntheticBundle:
    rng = np.random.default_rng(100)
    features = rng.normal(size=(8, 6)).astype(np.float32)
    return SyntheticBundle(
        features,
        features.copy(),
        rng.normal(size=(3, 4)).astype(np.float32),
        np.array([0, 1, 2, 3, 4]),
        np.array([5]),
        {"fingerprint": "synthetic-training-fixture"},
    )


@pytest.fixture
def config(tmp_path: Path) -> ExperimentConfig:
    stage = TrainingConfig(
        epochs=6,
        batch_size=3,
        learning_rate=0.002,
        early_stopping_patience=3,
        scheduler_patience=1,
        checkpoint_every_steps=1,
        checkpoint_every_epochs=1,
        log_every_steps=1,
    )
    return ExperimentConfig(
        dataset_root=str(tmp_path / "dataset"),
        seed=29,
        device="cpu",
        threads=1,
        vae=VAEConfig(hidden_dims=(8,), latent_dim=3),
        model=ModelConfig(
            encoder_dim=4,
            encoder_hidden_dim=6,
            mf_dim=3,
            deep_hidden_dims=(8,),
            deep_dim=6,
            mixture_components=2,
        ),
        vae_training=copy.deepcopy(stage),
        training=copy.deepcopy(stage),
    )


@pytest.fixture(autouse=True)
def stable_source_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    # Other agents may write source modules during the test session. Capture a
    # real snapshot once per test; explicit drift tests replace it independently.
    snapshot = training.environment_info()
    monkeypatch.setattr(training, "environment_info", lambda: copy.deepcopy(snapshot))


def assert_exact_nested(left: Any, right: Any) -> None:
    if isinstance(left, torch.Tensor):
        assert isinstance(right, torch.Tensor)
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_exact_nested(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert type(left) is type(right)
        assert len(left) == len(right)
        for first, second in zip(left, right):
            assert_exact_nested(first, second)
    else:
        assert left == right


@pytest.mark.parametrize(
    ("stage", "interruption_step"), [("vae", 1), ("vae", 3), ("model", 1), ("model", 7)]
)
def test_interruption_restores_exact_experiment(
    tmp_path: Path,
    bundle: SyntheticBundle,
    config: ExperimentConfig,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
    interruption_step: int,
) -> None:
    # A constant validation sequence exercises LR decay, retaining an earlier
    # selected model, and early stopping, independently of incidental convergence.
    monkeypatch.setattr(training, "_validate", lambda *args, **kwargs: {"loss": 1.0})
    offline = None
    if stage == "model":
        offline = training.train_stage(bundle, config, tmp_path / "offline", "vae")
    reference_dir, interrupted_dir = tmp_path / "reference", tmp_path / "resumed"
    reference_best = training.train_stage(
        bundle, config, reference_dir, stage, vae_checkpoint=offline
    )
    interrupted = training.train_stage(
        bundle,
        config,
        interrupted_dir,
        stage,
        vae_checkpoint=offline,
        stop_after_steps=interruption_step,
    )
    checkpoint = load_checkpoint(interrupted)
    assert checkpoint["progress"]["global_step"] == interruption_step
    assert not checkpoint["progress"]["completed"]
    resumed_best = training.train_stage(
        bundle,
        config,
        interrupted_dir,
        stage,
        vae_checkpoint=offline,
        resume=interrupted,
    )
    reference_last = load_checkpoint(reference_dir / stage / "last.pt")
    resumed_last = load_checkpoint(interrupted_dir / stage / "last.pt")
    for field in (
        "experiment_id",
        "model_state",
        "optimizer_state",
        "scheduler_state",
        "progress",
        "rng_state",
        "sampler_generator_state",
    ):
        assert_exact_nested(reference_last[field], resumed_last[field])
    assert_exact_nested(load_checkpoint(reference_best), load_checkpoint(resumed_best))
    assert reference_last["progress"]["epoch"] == 4
    assert reference_last["progress"]["best_epoch"] == 1
    assert (
        reference_last["optimizer_state"]["param_groups"][0]["lr"] < config.training.learning_rate
    )
    selected = load_checkpoint(resumed_best)
    expected_selected = resumed_last["progress"]["best_model_state"]
    if stage == "vae":
        expected_selected = {k: v for k, v in expected_selected.items() if k.startswith("encoder.")}
    assert_exact_nested(selected["model_state"], expected_selected)
    assert not list(reference_dir.rglob("epoch_*.pt"))
    assert not list(interrupted_dir.rglob("epoch_*.pt"))
    if stage == "model":
        pretrained = load_checkpoint(offline)["model_state"]
        for name, value in resumed_last["model_state"].items():
            if name.startswith("vae_encoder."):
                assert_exact_nested(
                    value, pretrained["encoder." + name.removeprefix("vae_encoder.")]
                )


@pytest.mark.parametrize("mismatch", ["config", "dataset", "source"])
def test_resume_rejects_changed_identity_before_writing(
    tmp_path: Path,
    bundle: SyntheticBundle,
    config: ExperimentConfig,
    monkeypatch: pytest.MonkeyPatch,
    mismatch: str,
) -> None:
    run = tmp_path / "run"
    last = training.train_stage(bundle, config, run, "vae", stop_after_steps=1)
    files_before = {path.name: sha256_file(path) for path in (run / "vae").iterdir()}
    if mismatch == "config":
        config.vae_training.learning_rate *= 2
    elif mismatch == "dataset":
        bundle.manifest["fingerprint"] = "another-dataset"
    else:
        changed = training.environment_info()
        changed["source_hashes"]["training.py"] = "modified-code"
        monkeypatch.setattr(training, "environment_info", lambda: changed)
    with pytest.raises(ValueError, match="Resume rejected"):
        training.train_stage(bundle, config, run, "vae", resume=last)
    assert files_before == {path.name: sha256_file(path) for path in (run / "vae").iterdir()}


def test_selected_checkpoint_resume_rejected_without_artifact_changes(
    tmp_path: Path,
    bundle: SyntheticBundle,
    config: ExperimentConfig,
) -> None:
    run = tmp_path / "run"
    selected = training.train_stage(bundle, config, run, "vae")
    files_before = {path.name: sha256_file(path) for path in (run / "vae").iterdir()}
    with pytest.raises(ValueError, match="selection/inference"):
        training.train_stage(bundle, config, run, "vae", resume=selected)
    assert files_before == {path.name: sha256_file(path) for path in (run / "vae").iterdir()}


def test_resume_cannot_overwrite_another_experiment_directory(
    tmp_path: Path,
    bundle: SyntheticBundle,
    config: ExperimentConfig,
) -> None:
    last = training.train_stage(bundle, config, tmp_path / "source", "vae", stop_after_steps=1)
    destination = tmp_path / "destination" / "vae"
    destination.mkdir(parents=True)
    metadata = destination / "experiment.json"
    metadata.write_text(json.dumps({"experiment_id": "different-experiment"}))
    before = metadata.read_bytes()
    with pytest.raises(ValueError, match="destination belongs"):
        training.train_stage(bundle, config, destination.parent, "vae", resume=last)
    assert metadata.read_bytes() == before
    assert list(destination.iterdir()) == [metadata]


def test_completed_resume_restores_authoritative_selected_weights(
    tmp_path: Path,
    bundle: SyntheticBundle,
    config: ExperimentConfig,
) -> None:
    run = tmp_path / "run"
    selected = training.train_stage(bundle, config, run, "vae")
    authoritative = load_checkpoint(run / "vae" / "last.pt")
    selected.write_bytes(b"stale-or-incomplete-selected-artifact")
    recovered = training.train_stage(bundle, config, run, "vae", resume=run / "vae" / "last.pt")
    assert recovered == selected
    assert_exact_nested(
        load_checkpoint(recovered)["model_state"],
        {
            k: v
            for k, v in authoritative["progress"]["best_model_state"].items()
            if k.startswith("encoder.")
        },
    )


def test_vae_validation_uses_only_metadata_and_posterior_mean(
    tmp_path: Path,
    bundle: SyntheticBundle,
    config: ExperimentConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_response_access(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Offline VAE must not load response datasets")

    monkeypatch.setattr(bundle, "dataset", no_response_access)
    selected = training.train_stage(bundle, config, tmp_path / "run", "vae")
    checkpoint = load_checkpoint(selected)
    model = training.make_model(bundle, config, "vae")
    # Reconstruction selection still uses the complete best VAE retained in
    # last.pt. Only the published Stage 1 selection is encoder-only.
    model.load_state_dict(
        load_checkpoint(selected.parent / "last.pt")["progress"]["best_model_state"]
    )
    data = training.MetadataDataset(bundle.vae_features, bundle.vae_validation_indices)
    state_before = torch.get_rng_state().clone()
    metrics = training._validate(
        model, data, config.vae_training, torch.device("cpu"), "vae", config.vae_beta
    )
    assert torch.equal(state_before, torch.get_rng_state())
    x = torch.from_numpy(bundle.vae_features[bundle.vae_validation_indices])
    with torch.no_grad():
        mean, logvar = model.encoder(x)
        expected = vae_loss(model.decoder(mean), x, mean, logvar, beta=config.vae_beta)
    for name, value in expected.items():
        assert metrics[name] == pytest.approx(value.item())
    assert checkpoint["progress"]["best_validation"] == pytest.approx(metrics["loss"])


def test_final_loss_reports_covariance_collapse_diagnostics(
    bundle: SyntheticBundle,
    config: ExperimentConfig,
) -> None:
    model = training.make_model(bundle, config, "model")
    data = bundle.dataset("train")
    batch = training._batch(data, torch.arange(3), torch.device("cpu"))
    metrics = training._loss(model, batch, "model", config.vae_beta)
    assert set(metrics) == {
        "loss",
        "mean_log_scale",
        "mean_covariance_log_determinant",
        "mean_mixture_entropy",
        "mixture_mean_rmse",
    }
    assert all(value.ndim == 0 and torch.isfinite(value) for value in metrics.values())
    metrics["loss"].backward()
    assert model.covariance_head.weight.grad is not None


def test_offline_encoder_transfer_rejects_unselected_or_wrong_lineage(
    tmp_path: Path,
    bundle: SyntheticBundle,
    config: ExperimentConfig,
) -> None:
    selected = training.train_stage(bundle, config, tmp_path / "run", "vae")
    with pytest.raises(ValueError, match="selected best.pt"):
        training.make_model(bundle, config, "model", selected.parent / "last.pt")
    bundle.manifest["fingerprint"] = "different-preprocessing"
    with pytest.raises(ValueError, match="different stage or prepared dataset"):
        training.make_model(bundle, config, "model", selected)


@pytest.mark.parametrize("reconstruct_selection", [False, True])
def test_completed_offline_resume_preserves_final_experiment_identity(
    tmp_path: Path,
    bundle: SyntheticBundle,
    config: ExperimentConfig,
    monkeypatch: pytest.MonkeyPatch,
    reconstruct_selection: bool,
) -> None:
    monkeypatch.setattr(training, "_validate", lambda *args, **kwargs: {"loss": 1.0})
    run = tmp_path / "run"
    selected_vae = training.train_stage(bundle, config, run, "vae")
    original_file_hash = sha256_file(selected_vae)
    original_encoder_identity = training._encoder_fingerprint(load_checkpoint(selected_vae))
    interrupted_model = training.train_stage(
        bundle, config, run, "model", vae_checkpoint=selected_vae, stop_after_steps=1
    )
    original_experiment = load_checkpoint(interrupted_model)["experiment_id"]
    if reconstruct_selection:
        selected_vae.unlink()
    restored_vae = training.train_stage(bundle, config, run, "vae", resume=run / "vae" / "last.pt")
    assert training._encoder_fingerprint(load_checkpoint(restored_vae)) == original_encoder_identity
    if reconstruct_selection:
        # The reconstructed artifact carries later progress/optimizer counters.
        assert sha256_file(restored_vae) != original_file_hash
    else:
        assert sha256_file(restored_vae) == original_file_hash
    resumed_model = training.train_stage(
        bundle,
        config,
        run,
        "model",
        vae_checkpoint=restored_vae,
        resume=interrupted_model,
    )
    assert load_checkpoint(resumed_model)["experiment_id"] == original_experiment


def test_completed_vae_strips_only_decoder_payload(tmp_path, bundle, config):
    selected = training.train_stage(bundle, config, tmp_path / "run", "vae")
    checkpoint = load_checkpoint(selected)
    last = load_checkpoint(selected.parent / "last.pt")
    vae = training.make_model(bundle, config, "vae")
    encoder_names = {name for name, _ in vae.named_parameters() if name.startswith("encoder.")}
    encoder_ids = {
        i for i, (name, _) in enumerate(vae.named_parameters()) if name.startswith("encoder.")
    }
    assert checkpoint["format_version"] == 2
    assert checkpoint["vae_encoder_only"] is True
    assert set(checkpoint["model_state"]) == encoder_names
    assert set(checkpoint["progress"]["best_model_state"]) == encoder_names
    assert set(checkpoint["optimizer_state"]["state"]) == encoder_ids
    assert set(checkpoint["optimizer_state"]["param_groups"][0]["params"]) == encoder_ids
    assert checkpoint["selection_only"] is True
    assert checkpoint["progress"]["best_epoch"] == last["progress"]["best_epoch"]
    for name in encoder_names:
        assert torch.equal(
            checkpoint["model_state"][name], last["progress"]["best_model_state"][name]
        )
    # Active/recovery state retains the full VAE, all optimizer slots and RNGs.
    assert any(name.startswith("decoder.") for name in last["model_state"])
    assert any(name.startswith("decoder.") for name in last["progress"]["best_model_state"])
    assert len(last["optimizer_state"]["state"]) == len(list(vae.parameters()))
    for key in ("scheduler_state", "rng_state", "sampler_generator_state"):
        assert key in checkpoint and key in last


def test_encoder_only_and_full_vae_transfer_preserve_initialization_rng_and_predictions(
    tmp_path, bundle, config
):
    from duodose.models import mixture_log_prob

    selected = training.train_stage(bundle, config, tmp_path / "run", "vae")
    encoded = load_checkpoint(selected)
    legacy = load_checkpoint(selected.parent / "last.pt")
    legacy["model_state"] = legacy["progress"]["best_model_state"]
    legacy["selection_only"] = True
    legacy_path = tmp_path / "legacy.pt"
    torch.save(legacy, legacy_path)
    torch.manual_seed(857)
    full = training.make_model(bundle, config, "model", legacy_path).eval()
    full_rng = torch.get_rng_state().clone()
    torch.manual_seed(857)
    stripped = training.make_model(bundle, config, "model", selected).eval()
    assert torch.equal(full_rng, torch.get_rng_state())
    assert_exact_nested(full.state_dict(), stripped.state_dict())
    assert all(not p.requires_grad for p in stripped.vae_encoder.parameters())
    assert not hasattr(stripped, "decoder")
    batch = training._batch(bundle.dataset("validation"), torch.arange(5), torch.device("cpu"))
    with torch.no_grad():
        p = full(batch["cell"], batch["inhibition"], batch["drug_a"], batch["drug_b"])
        q = stripped(batch["cell"], batch["inhibition"], batch["drug_a"], batch["drug_b"])
    for field in ("logits", "means", "scales", "correlations"):
        assert torch.equal(getattr(p, field), getattr(q, field))
    assert torch.equal(mixture_log_prob(p, batch["target"]), mixture_log_prob(q, batch["target"]))
    assert training._encoder_fingerprint(encoded) == training._encoder_fingerprint(legacy)


def test_vae_finalization_failure_recovers_from_full_completed_last(
    tmp_path, bundle, config, monkeypatch
):
    save = training.atomic_torch_save

    def fail_encoder_publication(path, checkpoint):
        if checkpoint.get("vae_encoder_only"):
            raise OSError("interrupted encoder publication")
        save(path, checkpoint)

    monkeypatch.setattr(training, "atomic_torch_save", fail_encoder_publication)
    run = tmp_path / "run"
    with pytest.raises(OSError, match="encoder publication"):
        training.train_stage(bundle, config, run, "vae")
    last = load_checkpoint(run / "vae/last.pt")
    assert last["progress"]["completed"]
    assert any(k.startswith("decoder.") for k in last["model_state"])
    assert any(
        k.startswith("decoder.") for k in load_checkpoint(run / "vae/best.pt")["model_state"]
    )
    monkeypatch.setattr(training, "atomic_torch_save", save)
    selected = training.train_stage(bundle, config, run, "vae", resume=run / "vae/last.pt")
    checkpoint = load_checkpoint(selected)
    assert checkpoint["vae_encoder_only"]
    assert_exact_nested(
        checkpoint["model_state"],
        {k: v for k, v in last["progress"]["best_model_state"].items() if k.startswith("encoder.")},
    )


def test_rollback_before_vae_completion_keeps_full_recovery_state(
    tmp_path, bundle, config, monkeypatch
):
    import shutil

    monkeypatch.setattr(training, "_validate", lambda *args, **kwargs: {"loss": 1.0})
    run = tmp_path / "run"
    early = training.train_stage(bundle, config, run, "vae", stop_after_steps=5)
    recovery = tmp_path / "saved-recovery.pt"
    shutil.copy2(early, recovery)
    selected = training.train_stage(bundle, config, run, "vae", resume=early)
    assert load_checkpoint(selected)["vae_encoder_only"]
    interrupted = training.train_stage(
        bundle, config, run, "vae", resume=recovery, stop_after_steps=6
    )
    assert not load_checkpoint(interrupted)["progress"]["completed"]
    full_selection = load_checkpoint(selected)
    assert not full_selection.get("vae_encoder_only", False)
    assert any(k.startswith("decoder.") for k in full_selection["model_state"])
    finalized = training.train_stage(bundle, config, run, "vae", resume=interrupted)
    assert load_checkpoint(finalized)["vae_encoder_only"]
