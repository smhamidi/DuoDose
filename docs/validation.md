# DuoDose automated validation

The validation runner wraps the existing `VariationalAutoencoder` and
`DuoDoseModel` classes without changing their architecture, forward pass,
MDN, or inference point estimator. Encoder-only transfer preserves the original
VAE-constructor RNG consumption, so downstream initialization is unchanged.
The original `run`, `train`, and evaluation
commands retain their original dose-transform and reporting conventions.
Validation artifacts are separate and use true base-two dose coordinates.

Run every benchmark on the three independently processed datasets:

```bash
duodose validate --suite configs/validation.yaml --output runs/validation
```

To run each dataset separately with all six benchmarks and its own report:

```bash
uv run --locked duodose validate --suite configs/validation_astra_zeneca.yaml --output runs/validation_astra_zeneca --resume
uv run --locked duodose validate --suite configs/validation_oneil.yaml --output runs/validation_oneil --resume
uv run --locked duodose validate --suite configs/validation_nci_almanac.yaml --output runs/validation_nci_almanac --resume
```

These commands work for both fresh and interrupted runs. The dataset-specific
suites contain the same settings as the shared suite at creation; edit their
`settings` mappings to customize a separate run. Each output's `report/`
directory contains its tables and figures. The shared three-dataset suite
above additionally produces combined dataset comparison figures.

Resume the identical suite, including interrupted minibatches:

```bash
duodose validate --suite configs/validation.yaml --output runs/validation --resume
```

Inspect input integrity and every planned partition without training:

```bash
duodose validate --suite configs/validation.yaml --output runs/validation --plan-only
```

A planned directory can subsequently be trained with `--resume`. Change the
suite, code, scientific settings, runtime, or imported inputs only in a new
output directory. `--max-splits N` explicitly stops after N newly completed
splits and records a partial status. It does not label partial results complete.

Regenerate figures and tables from completed splits:

```bash
duodose validation-report --suite runs/validation --output runs/validation/report
```

The report command can describe a partial suite; its manifest records completed
split counts. A complete suite automatically generates its report.

## Preliminary model assessment

The preliminary suites assess model quality across every dataset and benchmark
before the full protocol. They use the same model classes, dataset processing,
epoch budgets, early stopping, train-only preprocessing, weighted loss,
two-stage training, leakage assertions, evaluator and reporting as the full
suites. Only the number of repetitions and held-out identities/folds changes.

| Benchmark | Preliminary scope per dataset | Split experiments |
| --- | --- | --- |
| Warm IC50 | One complete five-fold partition of the IC50 subset, seed 0; all other ranges remain in training | 5 |
| Warm full range | One complete stratified five-fold partition, seed 0 | 5 |
| Cold drug | Five distinct sampled drugs; each split holds out every record containing that drug | 5 |
| Cold cell line | Five distinct sampled cells; each split holds out every record of that cell | 5 |
| Cold drug pair | One complete stratified grouped five-fold partition of eligible pairs | 5 |
| Drug-order permutation | Folds 0 and 1 from the usual stratified five-fold partition, seed 42; original and half-swapped data trained separately on identical indices | 4 |

This totals **29 split experiments per dataset**, with 58 stage trainings
(29 fresh VAEs and 29 fresh main models). Across three datasets the total is
87 split experiments and 174 stage trainings. Two matched permutation folds
means four split experiments; it does not switch to two-fold CV.

Run these commands sequentially, from the repository root:

```bash
uv run --locked duodose validate --suite configs/validation_preliminary_astra_zeneca.yaml --output runs/preliminary_astra_zeneca --resume
uv run --locked duodose validate --suite configs/validation_preliminary_oneil.yaml --output runs/preliminary_oneil --resume
uv run --locked duodose validate --suite configs/validation_preliminary_nci_almanac.yaml --output runs/preliminary_nci_almanac --resume
```

Or run the same scope for all three datasets sequentially with combined reports:

```bash
uv run --locked duodose validate --suite configs/validation_preliminary.yaml --output runs/preliminary --resume
```

Both fresh and interrupted runs accept these commands. Separate preliminary
outputs keep the frozen full-suite results distinct. Each dataset command
automatically produces its tables, figures, predictions, selected checkpoints,
leakage audits and baseline comparisons, including all ten tolerance steps.
Boxplots contain one box with the five fold scores for the single repetition.

`cold_drug_limit: 5` and `cold_cell_limit: 5` uniformly sample identities without
replacement using the suite seed (42). Sampling occurs before training, without
using model results. Selection is deterministic on resume. Each selected identity
keeps its full-suite fold number and is held out completely, so cold leakage
rules are unchanged. `plan.json` and `report/report.json` record the available
identity counts, selected identities, and permutation fold IDs. A requested cold
limit larger than the available cohort fails before training.

`permutation_fold_limit: 2` selects the first two matched folds of the fixed
five-fold partition. Both variants retain the same model seed, train/test indices
and exactly half-swapped records. The swap mask is fixed across the matched folds.
Five cold-pair folds test every eligible unordered pair once while preserving
the original train-only policy for ineligible pairs.

Single-repetition warm tables report the mean and sample SD across the five
fold scores, with `Units: 5` and `Aggregation: folds (single repetition)`.
This applies to regression, classification, warm-versus-cold and baseline
tables. Cold tables aggregate the five selected identities/group folds;
permutation tables aggregate two folds per variant. Raw per-fold and
per-repetition CSVs remain available. Multiple-repetition suites continue to
aggregate repetition means, as required by the official protocol.

The existing `validation*.yaml` full suites retain 50 warm repetitions and
exhaustive cold-drug/cell testing. The three limits default to `null`, so existing
suite files keep their full scope. Preliminary results cover the explicitly
selected cold entities rather than the exhaustive leave-one-entity-out cohort.

## Training and leakage control

Every outer split constructs its own raw-input adapter. No globally pretrained
VAE, external CMP model cohort, or globally fitted expression transform enters
these benchmarks. Independent deterministic training seeds are derived from the
dataset name/config seed and benchmark/repetition/fold. Original and modified drug
order variants deliberately share a seed, split indices and metadata fitting.

1. Split outer training records again using inhibition-stratified inner CV;
   the first inner fold is the main model's checkpoint-selection validation
   set. It is never part of the outer test set. `inner_folds: 5` reserves about
   20% of outer training records for selection. Reported outer train counts
   therefore include both fitting and selection records, saved separately.
2. Partition only the unique outer-training cell metadata into VAE fitting and
   validation groups, keeping CMP biological identities together. Expression
   gene selection, imputation and scaling fit exclusively on VAE fitting cells.
   Both VAE cohorts contain only cells represented in outer training records.
   At least two fitting cells and one metadata validation identity are needed.
3. Initialize a fresh encoder + decoder, optimize the VAE, and select its
   checkpoint using metadata-only validation reconstruction + KL. The VAE's
   selected encoder is copied into a fresh main model, permanently frozen;
   no decoder enters the main model. Fit the main architecture using its
   inner training records and select by unweighted inner-validation NLL.
4. Predict outer test records using the selected main model's MDN mixture mean.
   Verify that its encoder tensor hash exactly matches Stage 1's encoder.
   Evaluate only now, using the held-out experimental responses for scoring.

Warm splits can contain the same cell identity on both sides: the VAE may learn
that cell's metadata because it occurs in training records. No *test-only* cell
is used in VAE training. Cold-cell splits additionally reject biological aliases
of the held-out cell in either VAE cohort. Outer training/test indices are
asserted disjoint before training and checked again on resume.

Stage 2's optional `weighted_loss: true` uses inverse training-bin frequencies,
normalized to mean one, multiplied by the unchanged per-record MDN NLL. Counts
come only from the actual inner fitting records, using the original inhibition
bins. Inner validation and all evaluation metrics are unweighted.

## Dose units, cell features and experimental grids

The source table provides `dose_a_um`, `dose_b_um`, and fractional `inhibition`
(`0.5` means 50%). Training targets are `log2(dose_um)`, with no standardization.
Records having zero in either coordinate cannot have finite true log2 targets;
they are excluded from the training/test cohort and counted in `corpus.json`.
Their measured points remain available to original-scale experimental-grid
mapping. There is no pseudocount and no clipping of predictions.

`cell_features: expression` uses selected, train-fitted `log1p(TPM)` features.
`cell_features: expression_mutation_cnv` concatenates expression, mutation and
CNV vectors. For each dataset add both `mutation` and `cnv` paths to NPZ archives
with the following arrays:

| Array | Shape | Meaning |
| --- | --- | --- |
| `model_ids` | `[cells]` | Unique CMP model IDs matching `cells.parquet` |
| `feature_ids` | `[features]` | Unique, stable modality feature IDs |
| `values` | `[cells, features]` | Numeric measurements; explicit NaN for missing values |

The runner aligns modalities by model ID, fits imputation and scaling on VAE
fitting cells only, and saves those statistics. Missing required models,
features never measured among fitting cells, entirely missing cell modalities,
and missing modality files fail explicitly. The repository's current native
preprocessing extracts expression; mutation/CNV inputs must be supplied as
aligned archives. It never substitutes expression-only input for a requested
combined configuration.

The unified evaluator uses the corresponding matrix ID and canonical
`(cell, unordered drug pair)` to find the nearest measured pair in Euclidean
micromolar space. It searches available pairs, including irregular grids,
rather than inventing responses at missing points. `grid_scale: log2` is an
explicit alternative; it excludes zero grid coordinates. Replicate matrices
are kept separate; repeated readings of one coordinate *inside* a matrix are
averaged with their multiplicity recorded. Experimental responses enter this
step only after model prediction. The full measured grid is a retrospective
scoring oracle, including held-out response values; it is never training input.

## Benchmarks and feasibility policies

| Name | Outer test definition | Aggregation |
| --- | --- | --- |
| `warm_ic50` | Fifty independent five-fold partitions of the inclusive 45–55% cohort; all other ranges remain in training | Fifty repetition means |
| `warm_full` | Fifty independent stratified five-fold partitions of the full positive-dose cohort | Fifty repetition means |
| `cold_drug` | Every record containing the held-out drug in either position | Equal weight per drug |
| `cold_cell` | Every record of the held-out cell | Equal weight per cell |
| `cold_pair` | Stratified grouped folds of unordered pairs, across all cells and ranges | Equal weight per group fold |
| `permutation` | Original and half-swapped data, identical stratified five-fold indices | Paired fold results |

The baseline comparison benchmark evaluates two simple references,
`training_mean` and `inhibition_ridge`, on B2's exact test folds. Each fits only
the main model's inner training records, with ordinary unweighted regression.
These are reference controls, not implementations of published baseline models.
Set `baselines: []` to disable them. Their predictions, paired-dose metrics,
coverage curves and formatted comparison table are retained.

Raw responses outside [0,1] that pass native source quality control remain in
the cohort and are binned without clipping. Five-percent bins are the default.
Exact proportions are mathematically impossible for bins with fewer records
than folds, for indivisible group sizes, or for imposed leave-one-entity-out
tests. The runner never claims otherwise:

- `sparse_bins: merge_adjacent` merges sparse adjacent intervals deterministically
  until stratified splitting is feasible. Mappings are saved for outer and
  inner partitions. Dense intervals retain their original bins. No response is
  discarded. `sparse_bins: error` requires the original bins strictly.
- Stratified group folds approximate the inhibition proportions subject to
  keeping complete drug pairs together. Every split audit saves original-bin
  train/test/full counts and their maximum train/test proportion difference.
- Leave-one-drug/cell-out sets are fixed by the requested entity. They cannot
  simultaneously impose an arbitrary inhibition distribution. The same audit
  quantifies this shift; records are not resampled to disguise it.
- A drug with only one partner makes that pair ineligible for cold-pair testing:
  holding it out also holds out an individual drug. `pair_ineligible: train_only`
  keeps these pairs in training in every fold and records them explicitly.
  `pair_ineligible: error` rejects the infeasible design. Stratified group folds
  are repaired by moving complete pairs when a drug would otherwise be absent
  from training. Each move preserves individual-drug coverage for both endpoints
  and minimizes the increase in inhibition-bin imbalance among feasible moves.
  Every repair is recorded. Assignment uses identities and strata, never model
  scores. Infeasible configurations fail before training.

No benchmark holds out an inhibition range.

## Official repeated-CV comparison protocol

Both warm-start benchmarks use `repetitions: 50` by default. Their split seeds
are exactly 0 through 49, independent of the dataset's model-training seed.
`warm_ic50` uses shuffled ordinary KFold inside the IC50 subset for each seed:
only that repetition's held-out IC50 fold is excluded from the full training
cohort. `warm_full` uses shuffled inhibition-stratified KFold on the full cohort
with the same seed sequence. Each repetition has five independently trained,
split-local VAEs and main models. Compute the five-fold mean for each metric
within each repetition, then report the mean and sample standard deviation of
those 50 means. Raw fold scores and repetition means are both saved.

This repeated-CV procedure is the official comparison protocol for
ComplexMatrixComb and other papers. No external test-fold assignment file is
required or accepted. Lower repetition counts are configurable for integration
checks and preliminary assessment; the configuration and report record the
actual repetition count. With one repetition, tables report mean and sample
SD across folds; variation across repetitions requires multiple repetitions.

The publication figure layouts follow the
[ComplexMatrixComb article](https://pmc.ncbi.nlm.nih.gov/articles/PMC13693093/),
Figures 4, 5 and 7. Additional published coverage curves can be passed to
`validation-report --baseline-curves path.csv` or configured as
`settings.baseline_curves`; columns are `dataset,model,step,tolerance,tpr`.
All ten tolerance values must match those used in the suite, with fractional
inhibition units. Baseline inference results should be produced under the same
cohort and split protocol to support a valid comparison.

## Metrics and reports

MAE and MSE sum both coordinate errors per record, then average across records;
RMSE is the square root of that paired MSE. Original-scale values exponentiate
both true and predicted coordinates with base two. R2 averages the two
coordinate-specific standard scores. A constant true coordinate or fewer than
two samples produces undefined R2, saved as null, rather than a substituted
perfect score. Aggregate formatting excludes undefined values; raw per-fold
files retain them.

Grid accuracy is the percentage within an inclusive 0.05 inhibition tolerance
(default). `Dev_x` uses each record's target inhibition. `Dev_50` separately
measures deviation from exactly 0.5 when the entire test fold is in the IC50
window. Coverage reports ten configurable increasing tolerance thresholds,
defaulting to 0.01 through 0.10.

The report directory contains:

- Four-panel MAE, MSE and min-max-normalized error boxplots for each dataset.
  Each repetition's box contains its five fold scores. Normalization fits
  across the dataset/protocol/variant's fold errors and is descriptive only;
  constant ranges map to zero.
- One horizontal concentration scatter panel per dataset, with a dashed red
  identity line and paired MAE/MSE inset. Representative selection is fixed to
  B2 repetition 0, fold 0, without looking at test performance.
- Dataset and reference-baseline TPR/tolerance curves; exact thresholds in CSV.
- Four required summary tables, each in CSV, Markdown and LaTeX, plus the
  full-range baseline comparison table and raw per-fold/per-repetition files.
- Paired original/modified fold differences and direct inference swap errors.
  The fixed unrestricted MDN does not guarantee final coordinate equivariance;
  these are measurements, not a declaration that the model is invariant.

PNG files use 300 DPI; PDF files retain vector axes, text and lines (large
scatter point clouds are rasterized). Standard deviations use ddof=1 and are
descriptive: folds and repetitions reuse biological identities, and cold-drug
sets overlap. The saved manifests explain the aggregation units. These SDs
are not confidence intervals or independent biological-replicate uncertainty.

## Checkpoints and provenance

Each dataset/benchmark/repetition/fold/variant directory contains split indices,
train-only transform statistics, leakage audits, training seeds, stage events,
`vae/best.pt`, `model/best.pt`, held-out predictions and metrics. Unfinished
splits additionally retain each stage's `last.pt` for exact continuation.
Initial VAE parameter fingerprints identify independent split initializations;
B6 variants intentionally initialize identically. The main checkpoint contains
the encoder and no decoder. After Stage 1 finishes, the selected VAE checkpoint
also contains only encoder parameters: decoder weights, decoder optimizer slots
and the decoder portion of its saved best state are removed. Encoder optimizer
state, RNG state, selection metadata and other provenance remain; the main
model's selected checkpoint format is unchanged. An encoder hash verifies the
transferred parameters stayed frozen.

`last.pt` resumes optimizer, scheduler, RNGs, minibatch order, partial-epoch
accumulators and early stopping. `best.pt` is used only for stage transfer and
inference. Historical `epoch_*.pt` snapshots are no longer written. Latest
checkpoints still update periodically and at every epoch; the legacy
`checkpoint_every_epochs` config key is accepted but does not enable archives.

Only after `result.json` is committed, its metric/coverage record is complete,
and every required artifact hash verifies, the runner deletes both stage
`last.pt` files. It retains both selected models and all predictions, baseline
outputs, memberships, transforms, audits and reports. Unfinished or unverifiable
splits retain their restart files. Cleanup is idempotent on resume, including
interruption between the two deletions. Legacy single-run commands retain their
last checkpoints. Completed CV splits skip training after verification.
The frozen design includes effective configs, source-code hashes, package
versions and imported metadata/curve hashes. Source/expression manifests
and their artifact hashes are independently verified. Resume rejects changed
inputs or settings; reports revalidate their source artifacts.
