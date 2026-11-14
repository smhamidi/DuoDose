# DuoDose storage audit for review

Audit date: 2026-11-14. The original measurements and remaining proposals are
retained below. **Only three reviewed changes are now implemented:** stop epoch
archives; delete both `last.pt` files after a complete CV split and all artifacts
verify; and strip the decoder from the selected VAE after Stage 1. The last
change also removes decoder optimizer slots and the decoder's copy in saved
best state. Encoder optimizer/RNG/selection metadata remains. Main selected
checkpoints, prediction formats, caches, model architecture, hyperparameters,
splits, seeds and benchmark protocols are unchanged. All other proposals below
remain unimplemented.

The fresh start requested before implementation was completed. Generated runs, processed inputs and
project caches were removed. All 97,168 files under `dataset/raw/` retain the
same paths, sizes, modification times and SHA256 checksums. Source, configs,
documentation, Git history and `.venv` were preserved. The disk had about
109 GiB available after cleanup.

The audit covers the `duodose validate` commands and their preprocessing,
training, evaluation, reporting and recovery dependencies. It also identifies
outputs specific to the separate `run`, `evaluate`, `assess-suite`, `predict`
and `export` workflows so those are not mistaken for CV storage costs.

## Evidence and meaning of “no benchmark effect”

Before deletion, a size inventory was recorded outside the repository. Six
completed AstraZeneca warm-IC50 splits occupied 531–718 MB each, averaging
654.12 MB. On average, each split contained:

| Artifact category | Bytes per completed split | Share of total |
| --- | ---: | ---: |
| Periodic `epoch_*.pt` archives | 561,496,694 | 85.84% |
| Four `best.pt` / `last.pt` files across two stages | 91,199,217 | 13.94% |
| Predictions, membership arrays, transforms, logs and JSON | 1,426,678 | 0.22% |

These measurements cover the first six IC50 splits. Full-range prediction
files will be larger, particularly for O'Neil and NCI-ALMANAC. Their size cannot
be estimated reliably from IC50 files alone.

A safe implementation must preserve the actual selected tensors, every split
and fitting population, all repetitions and seeds, optimizer updates, checkpoint
selection, predictions, metrics, tolerances, statistical aggregation and
required publication outputs. Exact restart of an unfinished stage must also
remain available. Rewriting file bytes can legitimately change file hashes;
new formats must declare their schema and retain meaningful integrity checks.

An isolated serialization experiment used the current configured dimensions,
populated Adam state with one synthetic update and saved files outside the
project. Removing training-only fields from a selected checkpoint preserved
its tensor fingerprint. Restored main-model logits, means, scales, correlations
and per-sample NLL were bit-for-bit identical on the test inputs. A separate
Zstandard Parquet round trip preserved all tested values and dtypes exactly.
These establish feasibility, not full-suite equivalence of a future policy.

A second isolated experiment completed five synthetic full-range CV splits,
removed their 20 epoch archives and 10 completed-stage `last.pt` files, and
resumed the suite with training explicitly forbidden. Resume succeeded;
selected checkpoints, predictions and result files were unchanged. Regenerated
CSV, Markdown, LaTeX, PNG and report JSON files were byte-identical. These
temporary experiments did not recreate project-local runs or processed data.

## What can be removed with the current file format

| File or directory | Safe removal point | Conditions and consequence |
| --- | --- | --- |
| `vae/epoch_*.pt`, `model/epoch_*.pt` | Once a valid `last.pt` covers the same or a later optimizer step and the selected checkpoint is recoverable | Automatic recovery uses `last.pt`, and reports never read epoch archives. Removes the option to manually roll back to those older epochs, but preserves latest-state recovery and benchmark calculations. |
| `vae/last.pt`, `model/last.pt` for a completed split | After `result.json` is atomically committed and every artifact named in it verifies | Completed CV splits are skipped without reading either `last.pt`. Retain both selected `best.pt` files. Do not apply this to an unfinished split, even when one stage has finished. |
| Stale atomic `*.tmp` files and abandoned preprocessing staging directories | No writer is active, and a complete verified replacement exists or a deliberate restart is possible | Successful writes already remove temporary files. Hard kills can leave them. Never remove a file currently being written. |
| `*_uncheckpointed*` and legacy `*.interrupted.*` backup directories | A replacement attempt has completed and its outputs verify | These are preserved failed attempts, not selected benchmark results. Check the surviving attempt before removal. |
| Project Python/test/lint caches and OS metadata | No process depends on a partially written file | Recreated as needed; negligible compared with model checkpoints. Excludes raw datasets and the installed environment. |

The old trainer wrote best, last and periodic epoch archives. The updated
[trainer](../src/duodose/training.py) writes selected and latest checkpoints
without historical epoch copies.
The completed-split shortcut and artifact checks are in
[the validation runner](../src/duodose/validation/runner.py#L485).
Neither epoch archives nor `last.pt` is in the completed split's artifact
inventory. This is why pruning them at the stated point does not require
loosening report verification.

This completed-split last-file policy applies to `validate`. The separate
legacy `run --resume` command re-enters its training stages and would need its
own completed-stage handling before pruning its last checkpoints.

The default archive interval is five epochs. Lowering the frequency of
`last.pt` writes is not the main space saving: that file is overwritten rather
than accumulated. Keep regular latest-state saves for reliable recovery.

## Reviewed decoder change and remaining format proposals

| Proposal | What remains available | Required implementation work |
| --- | --- | --- |
| Save selected `best.pt` as model weights plus provenance and selection summary | Identical selected parameters and inference; full restart state still exists in the active stage's `last.pt` | Use a compact selected-checkpoint schema. Exclude optimizer, scheduler, RNG, sampler permutation and resumable progress payload. Preserve config, model/data identity, lineage, best epoch/step/loss and selection-only status. |
| Store only the selected VAE encoder after Stage 1 | The exact trained encoder for Stage 2 and frozen-encoder checks | Implemented: load the encoder strictly while retaining the original full-VAE constructor RNG draws. Earlier full selected VAE artifacts are also supported. Full VAE restart checkpoints remain until the CV split commits successfully. |
| Remove the separate VAE checkpoint after the entire split verifies | The final main model already contains a copy of the selected frozen encoder | Record Stage 1 selection metadata and encoder fingerprint, verify equality against the embedded encoder, then finalize under a new artifact schema. Current inference and report checks still require `vae/best.pt`; simply deleting it today fails. Retain per-split Stage 1 audit history. |
| Keep full restart checkpoints only for the currently unfinished work | Exact interrupted-stage recovery; all completed splits retain selected models and results | Implemented for completed CV splits through verified result/artifact barriers. A VAE stage finishing alone is not sufficient: both latest checkpoints remain until the complete split is verified. Legacy single-run commands retain their restart files. |
| Remove duplicated input metadata and derived columns from per-split prediction files | Every sample's exact prediction and experimental-grid outcome; source inputs stored once per dataset | Store stable observation keys, original numeric precision and a compact prediction schema. Reconstruct shared cell/drug/matrix metadata from one immutable source table. Preserve or exactly reconstruct true targets and all coordinate conventions. Update the report reader and artifact hashes. |
| Store baseline predictions compactly | Both baseline comparisons and per-record auditability | Baseline Parquet files currently repeat the whole input/true-target/grid table. Share input columns with the main prediction table, retain each baseline's actual per-row predictions and outcomes, and preserve all metrics and coverage curves. Do not disable either baseline. |
| Store fold assignments instead of repeated complementary index arrays | Exact outer/inner/VAE memberships and permutation masks | Retain actual assignments, not just random seeds. A repetition can store one fold-label vector rather than five copies of train/test complements. Preserve fitting/validation IDs and membership fingerprints; verify reconstructed arrays exactly before adopting the format. Integer narrowing must be checked for range and exact round trip. |
| Use stronger lossless Parquet/log/checkpoint compression | Identical data values and model tensors | Add compatible readers and schema metadata. Recheck tensor fingerprints, dtypes, predictions and metrics after decompression. Compression must preserve the existing floating-point values; no quantization. Measure runtime and peak temporary space as well as final bytes. |
| Keep only response-cell rows in a validation-specific raw expression cache | The same raw metadata vectors and identity groups used by every CV split | Crop only after the current full extraction and identity grouping, preserving gene order, values, missingness and group IDs exactly. This applies to strict split-local validation only. The legacy `run` workflow uses a broader VAE population and would change if its cache were cropped. |
| Share identical immutable reference data across datasets/config variants | All independent train-only fits and all independent VAEs | Deduplicate raw metadata/chemistry bytes only after hash and schema equality checks. Each split still fits its own preprocessing and trains its own VAE; never share fitted encoders across splits. |
| Avoid duplicate legacy prepared/export copies | The same portable model and input definitions | `export` currently copies the entire prepared bundle. A smaller inference bundle needs a new validated loader. Legacy `splits.parquet` and portions of `features.npz` duplicate information, but their manifest and readers must be updated together. These files are not generated per CV split today. |

Selected checkpoints still retain training state even though they are marked
selection-only; only decoder-specific VAE state has been removed: see [the save payload](../src/duodose/training.py#L409).
That training state is the largest unnecessary part of a selected checkpoint.
The VAE/main selected checkpoints were approximately 26.8/9.2 MiB. In the
isolated experiment, compact full-VAE/main selected checkpoints were about
8.9/6.0 MiB; encoder-only VAE tensors were about 4.5 MiB. Keep enough metadata
in the real format to explain precisely how those tensors were selected.

Do not remove `best_model_state` from an active `last.pt` merely because a
`best.pt` exists. A crash can happen between publishing a newer best and a
consistent last checkpoint. The saved best tensors in `last.pt` let the trainer
restore a consistent selection when rolling back. A scheme replacing them with
references needs versioned immutable artifacts and an atomic commit protocol;
it is a more complex optimization with little benefit when only active restart
files remain.

## Artifact inventory to retain

| Artifact | Why it is retained |
| --- | --- |
| `dataset/raw/**` | Original measurements, molecular inputs, official downloads and reference manifests. Never remove or alter. |
| Exact resolved chemistry and its evidence | PubChem response bytes, canonical identifiers, hashes and acquisition records pin the actual chemical features. They are small. Refetching instead can change provenance or availability. |
| One verified source cache per active dataset/config | `observations.parquet`, `cells.parquet`, `drugs.npz`, chemistry tables, exclusions, available grid design and source manifests. Corpus loading verifies all manifest-listed artifacts, even files not numerically consumed by training. |
| Raw expression and requested mutation/CNV values | Needed to reconstruct each train-only transform and VAE input. Preserve feature IDs, missing values, identity groups and exact values. Full `expression.npz` also contains measurement counts; preserve that evidence or its recoverable source. |
| `design.json`, `corpus.json`, effective config/environment/code identity, seeds | Define the actual experiment and bind it to source inputs and implementation. They are small. |
| `split.json`, `split_indices.npz` or an equally auditable compact assignment format, `leakage_audit.json` | Demonstrate the precise held-out and fitting cohorts, cold-start exclusions, stratification and permutation masks. |
| `expression_transform.npz`, `extra_transforms.json` | Selected gene IDs and training-only imputation/scaling values are necessary to reproduce model inputs. |
| Main selected weights for every completed split | Recreate its exact predictive distribution, support later checks, and avoid retraining thousands of stages to inspect a result. Keep the embedded frozen VAE encoder. |
| Exact per-row predictions and grid-mapping outcomes | Recompute metrics, examine errors and reproduce representative scatter plots. Compact encoding is possible; aggregate metrics alone lose independent per-row verification. |
| Baseline outputs and settings | Keep both baselines, all evaluated test observations, and their scores/curves. A compact representation can replace duplicated tables. |
| `result.json`, including scalar metrics, TPR thresholds/curves and identity checks | Produces all summaries and marks a split complete. Preserve the metrics exactly. |
| Stage experiment and selection records | Preserve initialization fingerprint, train/validation losses, learning-rate/stop history, selected epoch/step and encoder lineage. Full minibatch JSONL logs can be compressed; they are not the principal storage issue. |
| All requested PNG/PDF and CSV/Markdown/LaTeX reports | Explicit deliverables. They can be regenerated from retained inputs/results, but are small and should remain available. |
| Latest full restart state for unfinished stages | Includes current weights, optimizer/scheduler, RNGs, sampler order, partial-epoch accumulators, early-stop counters and selected weights. Needed for exact continuation. |

## Current verification dependencies must remain strict

The result artifact list includes both `vae/best.pt` and `model/best.pt`, both
baseline prediction files when enabled, the main predictions, membership arrays,
audits and transforms: see [the inventory](../src/duodose/validation/runner.py#L308).
Both [CV resumption](../src/duodose/validation/runner.py#L485) and
[report generation](../src/duodose/validation/visualize_and_report.py#L109) check
that every declared file still exists and matches its hash. Therefore a file
that is no longer needed numerically can still be required by the existing
artifact contract. Replace the contract explicitly; do not bypass the checks
or silently accept missing files.

Prediction itself also loads the standalone VAE checkpoint to compare its
encoder tensors with the main model's encoder:
[encoder equality check](../src/duodose/validation/runner.py#L190).
Removing that standalone file needs an equally strong finalized lineage check.

Preprocessing manifests likewise verify every declared source file through
[`_verify_files`](../src/duodose/data.py#L123). Do not delete chemistry tables,
exclusions or matrix designs from an active source directory simply because
`Corpus.load` does not use their contents for a forward pass.

Selected checkpoints are not accepted for training resumption. A valid
`best.pt` cannot replace an unfinished stage's `last.pt`. Conversely, a completed
split's `last.pt` is not needed to run its selected model again.

## Additional workflows and smaller savings

The six-benchmark validation command reuses source/expression artifacts once per
dataset and constructs split features in memory. It does **not** write a full
prepared feature matrix per fold, save every MDN parameter tensor to disk, or
automatically export every trained model. Avoid introducing those duplications.

The separate legacy workflows store more files:

- `run`/`prepare` create portable bundles under `dataset/splits/`, including
  observations, split membership, features and copies of source manifests/grid
  designs. Keep the bundle while any training, evaluation, transfer or export
  depends on it. Completed obsolete variants can be removed only after checking
  references or archived with their original hashes.
- `evaluate` stores `mixture_parameters.npz`; `assess_saved` reads it for density,
  coverage and calibration assessments. It cannot be dropped while retaining
  that reassessment functionality. Compress or encode it losslessly instead.
- `assessment/diagnostic_rows.parquet`, target choices/scores and grouped CSVs
  support independent biological-unit checks. Some duplicate other tables, but
  removing them loses convenient audit views. Prefer reconstructible compact
  views, not dropping density/target metrics.
- `predict/distribution.npz` contains requested candidate samples and optional
  map arrays. Their deletion loses those requested prediction outputs. This is
  not a cost of the validation suites.
- `export` duplicates its source data bundle and selected checkpoint. Export
  only deliberately selected models, or redesign the portable bundle without
  changing its predictive inputs. Validation does not call export automatically.
- Repeated source-cache variants, copied report directories and preserved failed
  attempts can accumulate after code/configuration changes. Reference-aware
  cleanup can reclaim obsolete versions. Retain one verified version required
  by each still-active or retained experiment.

Processed caches can be moved to a verified archive after all dependent work
finishes, with their bytes and hashes preserved. Removing them while planning
to regenerate them later is not the same preservation guarantee, especially if
regeneration depends on external chemistry responses. Saving a few hundred MB
here is a lower priority than removing hundreds of GiB of model archives.

Keep atomic saves. Temporarily holding the previous file and its replacement
is intentional protection against interrupted writes. Disk planning needs
headroom for at least the largest active checkpoint and any preprocessing
staging operation; disabling atomicity would trade away recovery safety.

## Size implications for one AstraZeneca suite

The following estimates cover **checkpoint files only**, projected over 705
AstraZeneca splits. Other datasets have different split counts and test-table
sizes. Active restart files still require temporary extra space.

| Retention strategy after each split finishes | Checkpoints per split | Projected checkpoint storage |
| --- | ---: | ---: |
| Current observed retention | 622.46 MiB average | 428.55 GiB |
| Remove epoch archives; retain all four best/last files | 86.97 MiB | 59.88 GiB |
| Also remove completed-split last files; keep current best files | 36.00 MiB | 24.79 GiB |
| **Implemented: previous row plus decoder-only pruning of the selected VAE** | **~22.6 MiB** | **~15.6 GiB** |
| Further proposal: compact selected full VAE and main model | ~14.97 MiB | ~10.31 GiB |
| Further proposal: selected VAE encoder plus compact selected main model | ~10.52 MiB | ~7.24 GiB |
| Further proposal: compact selected main model containing the frozen encoder, with separate Stage 1 audit/encoder hash | ~6.04 MiB | ~4.16 GiB |

These rows are progressively different policies, not additive savings. The
compact rows use the isolated serialization measurements and exclude small
provenance/header differences. **Predictions, baseline outputs, indices,
transforms, logs, source caches and final reports must be added.** The earlier
~1.2 TiB projection assumed retaining the observed epoch archives. It is not
an intrinsic storage requirement of the benchmarks.

Do not promise a final total from the first IC50 folds. Measure at least one
full-range fold from each dataset after implementing the reviewed policy,
including both baseline prediction files and active-checkpoint peak space.

## Implementation status and remaining proposals

1. **Implemented:** stop writing epoch archives; retain verified latest and
   selected checkpoints.
2. **Implemented:** after a split's complete result and all referenced artifacts
   verify, remove its two `last.pt` files. Preserve active/interrupted stages in
   full, and recover safely from interrupted cleanup.
3. **Implemented:** strip decoder tensors and decoder optimizer slots from the
   selected VAE only after Stage 1 completes; preserve encoder tensor identity
   and legacy-compatible downstream RNG consumption.
4. **Not implemented:** general compact selected checkpoints, removal of the
   separate VAE checkpoint, compact prediction/baseline/membership formats,
   stronger compression, or automatic cleanup of caches and failed attempts.

For each implementation step, verify bit-identical selected tensors, MDN
outputs, per-row predictions and metrics; unchanged split/weighting/selection
histories; exact interrupted continuation; and report regeneration from a
completed compact suite. Also exercise interruptions before/after writing a
result and before/after cleanup so a partially finalized split is never treated
as complete.

The following are outside a storage-only change: fewer folds/repetitions,
skipping any benchmark/entity/baseline/test record, altering early stopping or
epoch limits, changing batching or sample weights, reducing genes/fingerprints
or model dimensions, changing floating-point precision, clipping predictions,
sharing a pretrained VAE across splits, or changing statistical aggregation.
