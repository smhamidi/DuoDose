"""Raw input alignment and strictly outer-training-local feature fitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ..config import ExperimentConfig
from ..data import ExpressionTransform, _verify_files
from ..utils import fingerprint, read_json, sha256_file
from .splits import Split, inhibition_bins, pairs, stratified_folds, stratification_labels


@dataclass
class Corpus:
    rows: pd.DataFrame
    grid: pd.DataFrame
    cells: pd.DataFrame
    expression: np.ndarray
    genes: list[str]
    identities: list[str]
    drug_ids: list[str]
    drug_features: np.ndarray
    lineage: dict
    mutation: np.ndarray | None = None
    cnv: np.ndarray | None = None

    @classmethod
    def load(
        cls, source: Path, expression: Path, mutation: Path | None = None, cnv: Path | None = None
    ):
        sm, em = read_json(source / "source_manifest.json"), read_json(
            expression / "expression_manifest.json"
        )
        _verify_files(source, sm["output_hashes"], "Validation source")
        _verify_files(expression, em["artifacts"], "Validation expression")
        rows = pd.read_parquet(source / "observations.parquet")
        if rows.observation_id.duplicated().any() or not len(rows):
            raise ValueError("Unique nonempty observation IDs required")
        for column in ("observation_id", "matrix_id", "cell_id", "drug_a", "drug_b"):
            if rows[column].isna().any():
                raise ValueError(f"Missing {column}")
            rows[column] = rows[column].astype(str)
        numeric = rows[["dose_a_um", "dose_b_um", "inhibition"]].to_numpy(dtype=float)
        if not np.isfinite(numeric).all() or (numeric[:, :2] < 0).any():
            raise ValueError("Invalid raw doses or responses")
        grid = rows.copy()
        # True log2 has no finite value at zero. Never insert a pseudocount.
        rows = rows.loc[(rows.dose_a_um > 0) & (rows.dose_b_um > 0)].reset_index(drop=True)
        if not len(rows):
            raise ValueError("No positive-dose combination records for log2 training")
        rows["unordered_pair"] = pairs(rows)
        cells = pd.read_parquet(source / "cells.parquet")
        cells = cells.set_index("cell_id").loc[sorted(set(rows.cell_id))].reset_index()
        if cells.cell_id.duplicated().any() or cells.model_id.duplicated().any():
            raise ValueError("Ambiguous cell/model mapping")
        with np.load(expression / "expression.npz", allow_pickle=False) as z:
            ids = z["model_ids"].astype(str).tolist()
            if len(set(ids)) != len(ids):
                raise ValueError("Duplicate expression models")
            lookup = {v: i for i, v in enumerate(ids)}
            indices = [lookup[str(m)] for m in cells.model_id]
            raw = z["values"][indices].astype(float)
            genes = z["gene_ids"].astype(str).tolist()
            identities = z["identity_group_ids"][indices].astype(str).tolist()
        with np.load(source / "drugs.npz", allow_pickle=False) as z:
            drug_ids, drugs = z["ids"].astype(str).tolist(), z["features"].astype(np.float32)
        if len(set(drug_ids)) != len(drug_ids) or not np.isfinite(drugs).all():
            raise ValueError("Invalid drug features")
        lineage = {
            "source_manifest": sha256_file(source / "source_manifest.json"),
            "expression_manifest": sha256_file(expression / "expression_manifest.json"),
            "zero_dose_records_excluded": len(grid) - len(rows),
            "positive_records": len(rows),
        }
        extras = []
        for name, path in (("mutation", mutation), ("cnv", cnv)):
            if path is None:
                extras.append(None)
                continue
            with np.load(path, allow_pickle=False) as z:
                models, features = (
                    z["model_ids"].astype(str).tolist(),
                    z["feature_ids"].astype(str).tolist(),
                )
                values = z["values"].astype(float)
            if (
                len(set(models)) != len(models)
                or len(set(features)) != len(features)
                or not features
                or values.shape != (len(models), len(features))
                or np.isinf(values).any()
            ):
                raise ValueError(f"Invalid {name} archive")
            lookup = {v: i for i, v in enumerate(models)}
            extras.append(values[[lookup[str(m)] for m in cells.model_id]])
            lineage[name] = sha256_file(path)
        return cls(rows, grid, cells, raw, genes, identities, drug_ids, drugs, lineage, *extras)


class Responses(Dataset):
    def __init__(self, bundle: "SplitBundle", split: str):
        self.bundle = bundle
        self.indices = np.flatnonzero(bundle.observations.split.eq(split))
        self.weighted = split == "train" and bundle.weighted

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        b, i = self.bundle, int(self.indices[index])
        row = {
            "cell": torch.from_numpy(b.cell_features[b.cell_index[i]]),
            "inhibition": torch.tensor([b.observations.inhibition.iat[i]], dtype=torch.float32),
            "drug_a": torch.from_numpy(b.drug_features[b.drug_a_index[i]]),
            "drug_b": torch.from_numpy(b.drug_features[b.drug_b_index[i]]),
            "target": torch.from_numpy(b.targets[i]),
            "index": torch.tensor(i),
        }
        if self.weighted:
            row["weight"] = torch.tensor(b.weights[i], dtype=torch.float32)
        return row


class SplitBundle:
    """The trainer's bundle interface, built afresh from this split's raw metadata.

    Inner stratified validation selects Stage 2 checkpoints. Stage 1 metadata
    validation is selected only from outer training cells; preprocessing fits on
    Stage 1 fitting cells. No external CMP cohort enters VAE training.
    """

    def __init__(self, corpus: Corpus, split: Split, config: ExperimentConfig, settings: dict):
        self.observations = corpus.rows.copy()
        seed = config.seed
        outer_train = self.observations.iloc[split.train]
        labels = inhibition_bins(
            outer_train.inhibition.to_numpy(), settings["inhibition_bin_width"]
        )
        policy = settings.get("sparse_bins", "merge_adjacent")
        fit, validation = next(stratified_folds(labels, settings["inner_folds"], seed, policy))
        self.fit_indices, self.validation_indices = split.train[fit], split.train[validation]
        self.observations["split"] = "test"
        self.observations.loc[self.fit_indices, "split"] = "train"
        self.observations.loc[self.validation_indices, "split"] = "validation"
        cell_lookup = {str(c): i for i, c in enumerate(corpus.cells.cell_id)}
        self.cell_index = np.asarray([cell_lookup[c] for c in self.observations.cell_id])
        outer_cells = np.unique(self.cell_index[split.train])
        # At least two fitting cells are needed to select variable expression genes.
        if len(outer_cells) < 3:
            raise ValueError("Need >=3 outer-training cell metadata vectors for VAE fit/validation")
        order = np.random.default_rng(seed).permutation(outer_cells)
        # Keep biological identities together, even if multiple names map to one identity.
        identities = np.asarray(corpus.identities)
        identity_order = list(dict.fromkeys(identities[order]))
        n_val = max(1, int(np.ceil(len(identity_order) * config.split.vae_validation_fraction)))
        val_groups = set(identity_order[:n_val])
        vae_val = outer_cells[np.isin(identities[outer_cells], list(val_groups))]
        vae_fit = np.setdiff1d(outer_cells, vae_val)
        assert set(vae_fit) | set(vae_val) == set(outer_cells)
        assert set(corpus.cells.cell_id.iloc[outer_cells]) <= set(outer_train.cell_id)
        if split.benchmark == "cold_cell":
            held_identity = identities[cell_lookup[split.held_out]]
            assert held_identity not in set(
                identities[outer_cells]
            ), "Held-out cell identity aliases training metadata"
        transform = ExpressionTransform.fit(
            corpus.expression[vae_fit], corpus.genes, config.features.n_genes
        )
        self.expression_transform = transform
        self.cell_features = transform.transform(corpus.expression, corpus.genes)
        self.extra_transforms = {}
        if settings["cell_features"] == "expression_mutation_cnv":
            for name in ("mutation", "cnv"):
                raw = getattr(corpus, name)
                if raw is None:
                    raise ValueError(
                        "expression_mutation_cnv requires both mutation and cnv NPZ archives"
                    )
                valid = np.isfinite(raw[vae_fit])
                counts = valid.sum(axis=0)
                if (counts == 0).any() or (~np.isfinite(raw)).all(axis=1).any():
                    raise ValueError(
                        f"{name}: unobserved training feature or entirely missing cell"
                    )
                mean = np.nansum(raw[vae_fit], axis=0) / counts
                train = np.where(valid, raw[vae_fit], mean)
                scale = train.std(axis=0)
                scale[scale < 1e-12] = 1
                self.extra_transforms[name] = {"mean": mean, "scale": scale}
                features = ((np.where(np.isfinite(raw), raw, mean) - mean) / scale).astype(
                    np.float32
                )
                if not np.isfinite(features).all():
                    raise ValueError(f"{name} transform overflow")
                self.cell_features = np.concatenate([self.cell_features, features], axis=1)
        self.vae_features = self.cell_features
        self.vae_train_indices, self.vae_validation_indices = vae_fit, vae_val
        self.drug_features = corpus.drug_features
        drug_lookup = {d: i for i, d in enumerate(corpus.drug_ids)}
        self.drug_a_index = np.asarray([drug_lookup[d] for d in self.observations.drug_a])
        self.drug_b_index = np.asarray([drug_lookup[d] for d in self.observations.drug_b])
        self.targets = np.log2(self.observations[["dose_a_um", "dose_b_um"]].to_numpy()).astype(
            np.float32
        )
        self.weights = np.ones(len(self.observations))
        bins, counts = np.unique(labels[fit], return_counts=True)
        frequency = dict(zip(bins, counts))
        weights = np.asarray([1 / frequency[b] for b in labels[fit]])
        self.weights[self.fit_indices] = weights / weights.mean()
        self.weighted = settings["weighted_loss"]
        # B6 starts both variants from exactly the same random state and metadata.
        if split.variant == "modified":
            mask = np.zeros(len(self.observations), dtype=bool)
            mask[
                np.random.default_rng(settings["seed"] + 918).choice(
                    len(mask), len(mask) // 2, replace=False
                )
            ] = True
            self.drug_a_index[mask], self.drug_b_index[mask] = (
                self.drug_b_index[mask].copy(),
                self.drug_a_index[mask].copy(),
            )
            self.targets[mask] = self.targets[mask, ::-1]
            for a, b in (("drug_a", "drug_b"), ("dose_a_um", "dose_b_um")):
                self.observations.loc[mask, [a, b]] = self.observations.loc[mask, [b, a]].to_numpy()
            self.swap_mask = mask
        else:
            self.swap_mask = np.zeros(len(self.observations), dtype=bool)
        self.audit = {
            "inner_stratification_bin_mapping": stratification_labels(
                labels, settings["inner_folds"], policy
            )[1],
            "outer_train_cells": corpus.cells.cell_id.iloc[outer_cells].tolist(),
            "vae_fit_cells": corpus.cells.cell_id.iloc[vae_fit].tolist(),
            "vae_validation_cells": corpus.cells.cell_id.iloc[vae_val].tolist(),
            "main_fit_records": len(fit),
            "main_validation_records": len(validation),
            "inner_selection": "stratified validation drawn only from outer training records",
            "metadata_fit": "VAE-fitting cells only; held-out cells transformed without refitting",
            "shared_warm_cells": sorted(
                set(outer_train.cell_id) & set(corpus.rows.iloc[split.test].cell_id)
            ),
        }
        self.manifest = {
            "fingerprint": fingerprint(
                {
                    "lineage": corpus.lineage,
                    "split": split.name,
                    "train": split.train,
                    "test": split.test,
                    "seed": seed,
                    "settings": settings,
                    "audit": self.audit,
                }
            )
        }

    def dataset(self, split: str):
        return Responses(self, split)
