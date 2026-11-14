"""Publication figures and CSV/Markdown/LaTeX tables from saved split artifacts.

Repeated-CV summaries use repetition means of five fold metrics; a single
repetition reports the five fold metrics. Cold protocols use equal
held-out-entity/fold means. SD is sample SD (ddof=1), descriptive for these
overlapping test populations. All paired MAE/MSE values sum coordinates.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..utils import atomic_json, read_json, sha256_file, guard_output

METRICS = [
    f"{metric}_{domain}"
    for domain in ("log2", "original")
    for metric in ("mae", "mse", "rmse", "r2")
]
LABELS = {
    "warm_ic50": "Warm IC50",
    "warm_full": "Warm full range",
    "cold_drug": "Cold drug",
    "cold_cell": "Cold cell line",
    "cold_pair": "Cold drug pair",
    "permutation": "Drug order",
}
METRIC_LABELS = {
    f"{metric}_{domain}": f"{metric.upper()} ({label})"
    for domain, label in (("log2", "Log"), ("original", "Original"))
    for metric in ("mae", "mse", "rmse", "r2")
}


def _save(fig, directory: Path, name: str):
    fig.savefig(directory / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(directory / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _latex(value) -> str:
    text = str(value)
    substitutions = {
        "\\": r"\textbackslash{}",
        "_": r"\_",
        "%": r"\%",
        "&": r"\&",
        "#": r"\#",
        "{": r"\{",
        "}": r"\}",
        "$": r"\$",
        "±": r"$\pm$",
        "–": "--",
    }
    return "".join(substitutions.get(c, c) for c in text)


def _table(frame: pd.DataFrame, directory: Path, name: str):
    frame.to_csv(directory / f"{name}.csv", index=False)
    columns = frame.columns.tolist()
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    lines += [
        "| " + " | ".join(str(v).replace("|", "\\|") for v in row) + " |"
        for row in frame.itertuples(index=False, name=None)
    ]
    (directory / f"{name}.md").write_text("\n".join(lines) + "\n")
    tex = [
        r"\begin{tabular}{" + "l" * len(columns) + "}",
        r"\hline",
        " & ".join(_latex(v) for v in columns) + r" \\",
        r"\hline",
    ]
    tex += [
        " & ".join(_latex(v) for v in row) + r" \\"
        for row in frame.itertuples(index=False, name=None)
    ]
    tex += [r"\hline", r"\end{tabular}"]
    (directory / f"{name}.tex").write_text("\n".join(tex) + "\n")


def _format(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return "undefined"
    return (
        f"{values.mean():.5g} ± {values.std(ddof=1):.4g}"
        if len(values) > 1
        else f"{values[0]:.5g} (n=1)"
    )


def _summary_units(folds: pd.DataFrame):
    if len(folds) and folds.benchmark.iloc[0] in {"warm_ic50", "warm_full"}:
        if folds.repetition.nunique() > 1:
            # Explicit columns retain undefined R2 even when every value is None.
            metrics = [m for m in METRICS + ["accuracy_pct", "dev_x", "dev_50"] if m in folds]
            return folds.groupby("repetition")[metrics].mean(), "repetition means"
        return folds, "folds (single repetition)"
    return folds, "held-out folds/entities"


def generate_report(suite: Path, output: Path, baseline_curves: str | None = None) -> dict:
    if (suite / "design.json").exists():
        for config in read_json(suite / "design.json")["configs"]:
            guard_output(output, Path(config["dataset_root"]))
    output.mkdir(parents=True, exist_ok=True)
    paths = sorted(suite.glob("*/*/repeat_*/fold_*/*/result.json"))
    if not paths:
        raise ValueError("No completed validation splits")
    records, curves, source_paths = [], [], {}
    baseline_records, baseline_coverage = [], []
    for path in paths:
        result = read_json(path)
        for name, digest in result["artifacts"].items():
            artifact = path.parent / name
            if not artifact.is_file() or sha256_file(artifact) != digest:
                raise ValueError(f"Report source artifact changed: {artifact}")
        metadata = {k: result[k] for k in ("dataset", "benchmark", "repetition", "fold", "variant")}
        metrics = result["metrics"]
        records.append(
            {
                **metadata,
                **{k: v for k, v in metrics.items() if k not in {"tpr", "tolerances"}},
            }
        )
        curves.extend(
            {**metadata, "step": i + 1, "tolerance": t, "tpr": p}
            for i, (t, p) in enumerate(zip(metrics["tolerances"], metrics["tpr"]))
        )
        source_paths[tuple(metadata.values())] = path.parent
        if result["benchmark"] == "warm_full":
            for model, baseline in {"DuoDose": metrics, **result.get("baselines", {})}.items():
                baseline_records.append(
                    {
                        **metadata,
                        "model": model,
                        **{key: baseline[key] for key in METRICS + ["accuracy_pct", "dev_x"]},
                    }
                )
                baseline_coverage.extend(
                    {**metadata, "model": model, "step": i + 1, "tolerance": t, "tpr": p}
                    for i, (t, p) in enumerate(zip(baseline["tolerances"], baseline["tpr"]))
                )
    folds = pd.DataFrame(records)
    for name in ("mae_log2", "mse_log2"):
        # Descriptive min-max scaling across folds/repetitions, independently per protocol/variant.
        folds[f"normalized_{name}"] = folds.groupby(["dataset", "benchmark", "variant"])[
            name
        ].transform(lambda v: (v - v.min()) / (v.max() - v.min()) if v.max() > v.min() else v * 0)
    folds.to_csv(output / "per_fold.csv", index=False)
    numeric = [
        *METRICS,
        "accuracy_pct",
        "dev_x",
        "dev_50",
        "normalized_mae_log2",
        "normalized_mse_log2",
        "swap_mean_absolute_log2_coordinate_difference",
        "swap_max_absolute_log2_coordinate_difference",
    ]
    repetitions = folds.groupby(["dataset", "benchmark", "variant", "repetition"], as_index=False)[
        numeric
    ].mean()
    repetitions.to_csv(output / "per_repetition.csv", index=False)
    if baseline_records:
        baseline_frame = pd.DataFrame(baseline_records)
        baseline_frame.to_csv(output / "baseline_per_fold.csv", index=False)
        baseline_repetitions = baseline_frame.groupby(
            ["dataset", "model", "repetition"], as_index=False
        )[METRICS + ["accuracy_pct", "dev_x"]].mean()
        baseline_repetitions.to_csv(output / "baseline_per_repetition.csv", index=False)
        baseline_summary = []
        for (dataset, model), g in baseline_frame.groupby(["dataset", "model"]):
            units, aggregation = _summary_units(g)
            baseline_summary.append(
                {
                    "Dataset": dataset,
                    "Model": model,
                    "Units": len(units),
                    "Aggregation": aggregation,
                    **{m: _format(units[m]) for m in METRICS + ["accuracy_pct", "dev_x"]},
                }
            )
        _table(pd.DataFrame(baseline_summary), output, "baseline_comparison")
    summary, classification = [], []
    for (dataset, benchmark, variant), g in folds.groupby(
        ["dataset", "benchmark", "variant"], sort=False
    ):
        units, aggregation = _summary_units(g)
        meta = {
            "Dataset": dataset,
            "Benchmark": LABELS[benchmark],
            "Variant": variant,
            "Units": len(units),
            "Aggregation": aggregation,
        }
        summary.append({**meta, **{m: _format(units[m]) for m in METRICS}})
        classification.append(
            {
                **meta,
                "Accuracy (%)": _format(units.accuracy_pct),
                "Dev_x": _format(units.dev_x),
                "Dev_50": _format(units.dev_50),
            }
        )
    _table(pd.DataFrame(summary).rename(columns=METRIC_LABELS), output, "table1_regression")
    _table(pd.DataFrame(classification), output, "table2_classification")
    comprehensive = []
    for dataset in folds.dataset.unique():
        for metric in ("mae_log2", "mse_log2", "accuracy_pct", "dev_x"):
            row = {"Dataset": dataset, "Metric": METRIC_LABELS.get(metric, metric)}
            for benchmark in list(LABELS)[:5]:
                data, _ = _summary_units(
                    folds.loc[
                        (folds.dataset == dataset)
                        & (folds.benchmark == benchmark)
                        & (folds.variant == "original")
                    ]
                )
                row[LABELS[benchmark]] = _format(data[metric])
            comprehensive.append(row)
    _table(pd.DataFrame(comprehensive), output, "table3_warm_vs_cold")
    invariance = []
    for dataset, g in folds.loc[folds.benchmark == "permutation"].groupby("dataset"):
        for variant, label in (("original", "Original Data"), ("modified", "Modified Data")):
            data = g.loc[g.variant == variant]
            invariance.append(
                {
                    "Dataset": dataset,
                    "Data": label,
                    "Units": len(data),
                    **{m: _format(data[m]) for m in ("mae_log2", "mse_log2", "accuracy_pct")},
                    "Direct swap error (log2)": _format(
                        data.swap_mean_absolute_log2_coordinate_difference
                    ),
                }
            )
    _table(
        pd.DataFrame(
            invariance,
            columns=[
                "Dataset",
                "Data",
                "Units",
                "mae_log2",
                "mse_log2",
                "accuracy_pct",
                "Direct swap error (log2)",
            ],
        ).rename(
            columns={
                "mae_log2": "MAE (Log)",
                "mse_log2": "MSE (Log)",
                "accuracy_pct": "Accuracy (%)",
            }
        ),
        output,
        "table4_drug_order",
    )
    perm = folds.loc[folds.benchmark == "permutation"]
    paired = perm.loc[perm.variant == "original"].merge(
        perm.loc[perm.variant == "modified"],
        on=["dataset", "benchmark", "repetition", "fold"],
        suffixes=("_original", "_modified"),
    )
    for m in ("mae_log2", "mse_log2", "accuracy_pct"):
        paired[f"delta_{m}"] = paired[f"{m}_modified"] - paired[f"{m}_original"]
    paired.to_csv(output / "paired_permutation.csv", index=False)
    curve_frame = pd.DataFrame(curves)
    curve_frame.to_csv(output / "coverage_per_fold.csv", index=False)
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    ):
        for dataset, g in folds.loc[
            (folds.benchmark == "warm_full") & (folds.variant == "original")
        ].groupby("dataset"):
            fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
            for ax, metric, title in zip(
                axes.flat,
                ["mae_log2", "mse_log2", "normalized_mae_log2", "normalized_mse_log2"],
                [
                    "Boxplot of MAE",
                    "Boxplot of MSE",
                    "Boxplot of Normalized MAE",
                    "Boxplot of Normalized MSE",
                ],
            ):
                groups = [v[metric].to_numpy() for _, v in g.groupby("repetition", sort=True)]
                ax.boxplot(
                    groups,
                    widths=0.6,
                    patch_artist=True,
                    boxprops={"facecolor": "#9ecae1"},
                    medianprops={"color": "#143b63"},
                )
                ax.set(
                    title=title, xlabel="Independent repetition", ylabel=metric.replace("_", " ")
                )
                ax.grid(axis="y", alpha=0.25)
                if len(groups) > 15:
                    ax.set_xticks(np.arange(1, len(groups) + 1, 5))
            fig.suptitle(dataset)
            _save(fig, output, f"boxplots_{dataset}")
        datasets = folds.dataset.unique().tolist()
        fig, axes = plt.subplots(
            1,
            len(datasets),
            figsize=(5 * len(datasets), 4.5),
            squeeze=False,
            constrained_layout=True,
        )
        representative = {}
        for ax, dataset in zip(axes.flat, datasets):
            g = folds.loc[(folds.dataset == dataset) & (folds.variant == "original")]
            benchmark = "warm_full" if g.benchmark.eq("warm_full").any() else g.benchmark.iloc[0]
            chosen = g.loc[g.benchmark == benchmark].sort_values(["repetition", "fold"]).iloc[0]
            key = (dataset, benchmark, int(chosen.repetition), int(chosen.fold), "original")
            representative[dataset] = {
                "benchmark": benchmark,
                "repetition": int(chosen.repetition),
                "fold": int(chosen.fold),
            }
            frame = pd.read_parquet(source_paths[key] / "predictions.parquet")
            true = frame[["true_a_log2", "true_b_log2"]].to_numpy().ravel()
            prediction = frame[["predicted_a_log2", "predicted_b_log2"]].to_numpy().ravel()
            ax.scatter(true, prediction, alpha=0.2, s=5, rasterized=True)
            limits = [min(true.min(), prediction.min()), max(true.max(), prediction.max())]
            ax.plot(limits, limits, "r--", linewidth=1)
            ax.set(
                title=dataset,
                xlabel="True Log2 Concentration",
                ylabel="Predicted Log2 Concentration",
            )
            ax.text(
                0.04,
                0.96,
                f"MAE = {chosen.mae_log2:.4g}\nMSE = {chosen.mse_log2:.4g}",
                transform=ax.transAxes,
                va="top",
                bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "0.7"},
            )
        _save(fig, output, "true_vs_predicted_log2")
        fig, ax = plt.subplots(figsize=(7.5, 5), constrained_layout=True)
        coverage = (
            curve_frame.loc[
                (curve_frame.benchmark == "warm_full") & (curve_frame.variant == "original")
            ]
            .groupby(["dataset", "step", "tolerance"], as_index=False)
            .tpr.mean()
        )
        for dataset, g in coverage.groupby("dataset"):
            ax.plot(g.step, g.tpr, "o-", label=f"DuoDose: {dataset}")
        if baseline_coverage:
            bc = pd.DataFrame(baseline_coverage)
            bc.to_csv(output / "baseline_coverage_per_fold.csv", index=False)
            for (dataset, model), g in bc.loc[bc.model != "DuoDose"].groupby(["dataset", "model"]):
                average = g.groupby("step", as_index=False).tpr.mean()
                ax.plot(average.step, average.tpr, "--", alpha=0.7, label=f"{model}: {dataset}")
        if baseline_curves:
            baseline = pd.read_csv(baseline_curves)
            if set(baseline) != {"dataset", "model", "step", "tolerance", "tpr"}:
                raise ValueError("Baseline curve CSV requires dataset,model,step,tolerance,tpr")
            for (dataset, model), g in baseline.groupby(["dataset", "model"]):
                g = g.sort_values("step")
                actual = coverage.loc[coverage.dataset == dataset].sort_values("step")
                if (
                    g.step.tolist() != list(range(1, 11))
                    or len(actual) != 10
                    or not np.allclose(g.tolerance, actual.tolerance)
                    or not g.tpr.between(0, 1).all()
                    or (np.diff(g.tpr) < -1e-12).any()
                ):
                    raise ValueError(
                        "Baseline curves must use the same ten tolerances and monotonic TPR in [0,1]"
                    )
                ax.plot(g.step, g.tpr, "--", label=f"{model}: {dataset}")
        coverage.to_csv(output / "coverage.csv", index=False)
        ax.set(
            xlabel="Tolerance step (widening range)",
            ylabel="True Positive Rate (TPR)",
            ylim=(0, 1),
            xticks=range(1, 11),
        )
        ax.grid(alpha=0.25)
        if len(coverage):
            ax.legend(fontsize=8)
        _save(fig, output, "coverage_tolerance")
    plan = read_json(suite / "plan.json") if (suite / "plan.json").exists() else {}
    design = read_json(suite / "design.json") if (suite / "design.json").exists() else {}
    expected = plan.get("planned_splits")
    fully_planned = len(plan.get("datasets", [])) == len(design.get("configs", [])) and bool(design)
    manifest = {
        "status": "complete" if fully_planned and expected == len(folds) else "partial",
        "planned_splits": expected,
        "completed_splits": len(folds),
        "suite_settings": design.get("suite", {}).get("settings", {}),
        "benchmark_scope": plan.get("datasets", []),
        "representative_folds": representative,
        "metric_definition": "MAE/MSE sum two coordinates per sample; original=2**log2 in micromolar",
        "normalization": "min-max across all fold errors within dataset/benchmark/variant; constant range maps to zero; visualization only",
        "aggregation": "B1/B2: mean and sample SD across repetition means of five fold metrics when multiple repetitions exist; across fold metrics for a single repetition. Others: mean and sample SD across folds/held-out entities. Fold metrics retained; undefined R2 excluded with available counts in raw CSV.",
        "uncertainty": "Descriptive SD; repeated folds and cold-drug tests overlap and are not independent biological replicates",
        "grid_policy": "nearest measured concentration pair; original micromolar Euclidean distance by default; no response interpolation",
    }
    atomic_json(output / "report.json", manifest)
    return manifest
