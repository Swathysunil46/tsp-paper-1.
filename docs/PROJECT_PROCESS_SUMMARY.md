# Project and reproduction process summary

**Project:** NSL-KDD and refined CICIDS2017 comparison of Baseline, AT-FGSM, AT-PGD, and CF-Aug  
**Paper:** Al-Essa et al., “From Hardening to Understanding: Adversarial Training vs. CF-Aug for Explainable Cyber-Threat Detection System,” *Computers, Materials & Continua*, 87(3), 2026. [Paper page and DOI](https://www.techscience.com/cmc/v87n3/66932/html)  
**Prepared:** 24 November 2026

## Executive summary

This repository implements the paper’s shared experiment: train a baseline detector, generate FGSM and PGD adversarial training sets, create label-preserving prediction-flipping counterfactuals, train the augmented models, and compare predictive and explainability outputs. It also has a Streamlit viewer and a new standalone visual working model under `docs/visual/`.

The main NSL-KDD experiment completed and its results are in `artifacts/nslkdd/`. Its saved aggregate accuracy is below the paper’s reported accuracy for all four models. CF-Aug improves macro F1 markedly over the other models, but its generated R2L and U2R counts remain below Table 4. Treat this as a methodology-aligned reproduction with documented assumptions and gaps, rather than an exact reproduction.

This summary was prepared without opening KDDTest+ records or the saved test-sample array. The existing reproduction report says that the historical pipeline did evaluate on KDDTest+ without prior approval; consequently the saved `metrics.json` is test-derived. Its values below are taken from the existing report/artifacts, not from a new evaluation.

## Dataset sources and handling

### NSL-KDD

- The project’s declared source is the [UNB Canadian Institute for Cybersecurity NSL-KDD page](https://www.unb.ca/cic/datasets/nsl.html). That page describes the full train file, the `KDDTrain+_20Percent` subset, and `KDDTest+`; it currently notes the dataset is no longer available from that page.
- The project expects `data/raw/KDDTrain+_20Percent.txt` and `data/raw/KDDTest+.txt`. The local files are present. The training file has 25,192 rows according to the project’s validation logic; KDDTest+ is expected to have 22,544. The 20-percent training subset is intentional: the full KDDTrain+ file must not be substituted.
- `scripts/download_nslkdd.py` is the acquisition/validation helper. It first tries the `nidsdata` package’s NSL-KDD loader, normalizes its output to the original 43 columns, and verifies the exact training class counts and expected train/test row totals. Its fallback checks Zenodo record 17424143 and refuses to replace the missing 20-percent training file with the full training set.
- The historical notes in `docs/ASSUMPTIONS.md` say the `nidsdata` network fetch failed and that the Zenodo record did not contain the exact 20-percent file. Since there is no local checksum or acquisition manifest, the repository does not establish the exact route by which the currently present raw NSL-KDD files arrived. The declared dataset/source is clear; the exact local transfer provenance is not independently recorded.
- The source rows contain 41 predictors, a label, and a difficulty field. Labels are grouped to **Normal, DoS, Probe, R2L, U2R**. `src/data_nslkdd.py` one-hot encodes `protocol_type`, `service`, and `flag`, producing 118 model features in this run.
- The source file contains 25,192 training rows with Table 4 counts Normal 13,449; DoS 9,234; Probe 2,289; R2L 209; U2R 11. A seeded, stratified 80/20 train/validation split leaves 20,153 fit rows and 5,039 validation rows. Fit counts are 10,759 / 7,387 / 1,831 / 167 / 9. The scaler and imputer are fit on the fit rows only.
- KDDTest+ is transformed by the saved fit-only preprocessing and used by the historical pipeline evaluation. `artifacts/nslkdd/test_samples.npz` is also written by that pipeline. Neither its records nor that NPZ file were opened while preparing this summary.

### Refined CICIDS2017

- The project identifies the source as the corrected/refined WTMC 2021 CICIDS2017 release from [KU Leuven DistriNet’s WTMC2021 page](https://intrusion-detection.distrinet-research.be/WTMC2021/tools_datasets.html), rather than the original uncleaned CICIDS2017 CSV release. The original CICIDS2017 lineage is associated with the [UNB CIC dataset page](https://www.unb.ca/cic/datasets/ids-2017.html).
- Local inputs are `data/raw/cicids17/dataset.zip` plus five weekday CSVs: Monday, Tuesday, Wednesday, Thursday, and Friday. The project notes record the zip as 333,841,436 bytes and extracted CSVs as approximately 1.15 GB in total.
- `src/data_cicids17.py` maps label aliases, selects numeric fields, converts infinities to missing values, and uses train-derived medians. It builds disjoint stratified train/test samples of 100,000 rows each, with seed 42 and the paper’s train class quotas. Constant and exact duplicate features are removed; `Src Port` and `Dst Port` are excluded as high-cardinality identifiers to reach the required 72 features. The paper does not enumerate its six excluded features, so this feature-selection rule is a documented reconstruction assumption.
- CICIDS data is present, but there is no `artifacts/cicids17/` result directory: the CICIDS experiment has not been trained/evaluated in this project state.

## Experiment settings and process

### Shared model and tuning

- `config.py` is the experiment’s central settings file. The global random seed is 42; validation fraction is 20%; maximum training is 150 epochs; early-stopping patience is 10; Hyperopt runs 30 trials.
- `src/tuning.py` uses Hyperopt TPE with batch sizes 32, 64, 128, 256, or 512; learning rate from 1e-4 to 1e-3 (log-uniform); dropout from 0 to 0.95; and a shared hidden width selected from 32, 64, 128, 256, 512, or 1024.
- The same selected baseline configuration is reused for the augmented models. The objective is minimum validation loss; early stopping restores the best validation weights.
- `src/model.py` builds a three-hidden-layer dense network. Each hidden layer uses Dense without bias, Batch Normalization, ReLU, and Dropout; the output is a five-class softmax for NSL-KDD. `src/train.py` applies seeded training, validation, early stopping, and optional checkpoint backup.
- The saved Hyperopt choice is `artifacts/nslkdd/best_config.json`. The pipeline reuses it on ordinary reruns unless forced to retune. The requested search space, 30-trial count, and seed were preserved.

### Adversarial training

- `src/attacks.py` uses the Adversarial Robustness Toolbox TensorFlow V2 classifier. Both attacks use the L-infinity threat model and epsilon 0.01. FGSM is one step; PGD uses step size 10 and 10 iterations, with ART projection/clipping enforcing epsilon.
- The adversarial rows keep their source labels. Each AT training set concatenates the fit data with its adversarial counterpart, doubling its fit-row count. Validation rows support early stopping; held-out evaluation is performed by the historical pipeline on KDDTest+.

### Counterfactual generation

- The paper formalizes CF generation as minimizing L1 distance while changing the baseline prediction, staying within feasible set F, and respecting a maximum distance tau. Each candidate keeps the seed’s original ground-truth label for augmentation.
- The first project generator used tau 0.25, step size 0.01, 100 updates, and a deterministic single path. It yielded only three feasible CFs. The training-split diagnosis is in `artifacts/nslkdd/cf_diagnostics.csv`; the dated settings and class results are in `docs/ASSUMPTIONS.md`.
- The final generator in `src/counterfactuals.py` performs sparse gradient-guided updates toward another class, adds random restart noise and noisy feature selection, projects within the loop, then rechecks the model prediction and feasibility after projection. It discards over-tau, infeasible, non-flipping, or duplicate results.
- Final saved settings are tau 3.0, step size 0.10, 80 updates, selection noise 0.20, randomized non-baseline target classes, and `top_k=1` except U2R where `top_k=4`. Per-source restart budgets are Normal 2, DoS 8, Probe 6, R2L 20, U2R 512. Tau, steps, targets, restart budgets, and projection strategy are implementation choices filling in details not operationally specified by the paper.
- Feasibility projection clips to [0,1] and nonnegative values; thresholds binary features; inverse-scales, rounds, and rescales integer/count features; restores one-hot groups using their maximal coordinate; and leaves protocol columns immutable. These are feature/type constraints, not a complete causal network traffic simulator.
- Validation sweeps were used for settings, not test observations. Only two U2R examples exist in the validation partition. The final U2R pairing of 512 restarts with `top_k=4` was not directly measured in the validation sweep: `top_k=4` was measured at 1,024 restarts. This mismatch and the two-seed uncertainty are documented in `docs/ASSUMPTIONS.md`.
- A 50% check measures generated CF count against half of each class’s target additions and CF-Aug training count against half of each Table 4 target. It is a count regression guard, not a performance score; it uses training-derived counts and target constants.

### Evaluation and analysis

- `src/evaluate.py` computes overall accuracy, weighted F1, macro F1, per-class F1, and a confusion matrix. Existing `artifacts/nslkdd/metrics.json` contains the measured values.
- `src/explain_dalex.py` computes global permutation feature importance with DALEX, capped at 500 rows and 10 permutations, using one minus accuracy as its loss. `src/stability.py` compares feature-importance values with the baseline using Spearman correlation and top-10 overlap/Jaccard.
- `src/pca_analysis.py` fits two-component PCA on original fit rows and calculates mean projected displacement for CF, FGSM, and PGD. The saved NSL-KDD displacement is CF 0.032679, FGSM 0.021118, PGD 0.021418; the expected paper ordering `d_CF < d_FGSM < d_PGD` therefore fails in this run.
- `src/plots.py` saves the aggregate metric plot, PCA grid, and DALEX rank heatmap. `src/report.py` compares saved metrics/counts with paper targets in `docs/REPRODUCTION_REPORT.md`.

## NSL-KDD outcomes

### Aggregate metrics: saved results vs. paper

These values are documented in the existing report and come from the existing result artifact; no evaluation was rerun for this summary.

| Model | OA ours | OA paper | Weighted F1 ours | Weighted F1 paper | Macro F1 ours | Macro F1 paper |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 0.7445 | 0.78 | 0.6974 | 0.76 | 0.4722 | 0.57 |
| AT-FGSM | 0.7394 | 0.78 | 0.6947 | 0.75 | 0.4628 | 0.56 |
| AT-PGD | 0.7516 | 0.79 | 0.7056 | 0.76 | 0.4742 | 0.58 |
| CF-Aug | 0.7512 | 0.79 | 0.7165 | 0.77 | 0.5729 | 0.59 |

OA is about 3.6–4.1 percentage points below the paper for all four models. CF-Aug macro F1 is within 0.02 of the paper target; its other displayed aggregate metrics are below target. These differences are results, not a reason to tune against KDDTest+.

### Per-class F1: saved values

| Class | Baseline | AT-FGSM | AT-PGD | CF-Aug |
|---|---:|---:|---:|---:|
| Normal | 0.7674 | 0.7733 | 0.7885 | 0.7859 |
| DoS | 0.8754 | 0.8771 | 0.8766 | 0.8582 |
| Probe | 0.7159 | 0.6588 | 0.7015 | 0.6480 |
| R2L | 0.0021 | 0.0046 | 0.0045 | 0.1813 |
| U2R | 0.0000 | 0.0000 | 0.0000 | 0.3913 |

The full confusion matrices and values are retained in `metrics.json`.

### Counts: generated counterfactuals and CF-Aug

| Class | Generated CFs | Target additions | CF-Aug achieved | Table 4 total target |
|---|---:|---:|---:|---:|
| Normal | 3,396 | 3,396 | 14,155 | 14,155 |
| DoS | 2,315 | 2,936 | 9,702 | 10,323 |
| Probe | 1,758 | 1,758 | 3,589 | 3,589 |
| R2L | 366 | 498 | 533 | 665 |
| U2R | 406 | 457 | 415 | 466 |

The CF-Aug achieved value is fit rows plus generated additions. Normal and Probe match the Table 4 total; DoS, R2L, and U2R remain short. The 50% generated-count and final CF-Aug count regression checks passed, but this does not mean the full paper targets were achieved.

## Work performed and file-by-file guide

### Files created for the visual working model

All were created under `docs/visual/`; the HTML embeds JSON as well as keeping `data.json` beside it so it can be opened from disk without `fetch` or a server.

| File | Contents / role |
|---|---|
| `docs/visual/index.html` | Responsive standalone interaction with light/dark themes; real seed dropdown; trajectory scrubber; live tau acceptance display; raw/projected prediction comparison; feature movement; seven pipeline stages; ours-versus-paper metric chart; per-class coverage and caveats. Vanilla JS and embedded real data. Only Google Fonts are external. |
| `docs/visual/data.json` | 20 real examples (four per class), final feature changes, baseline probabilities, L1 distances, changed-feature counts, and recorded/replayed per-update raw/projected predictions and distances. Also contains saved aggregate metrics, paper comparisons, class counts, search settings, and provenance notes. |
| `docs/visual/scripts/export_visual_data.py` | Rebuilds the fit/validation matrix from KDDTrain+_20Percent only; reads the saved baseline, saved CF rows, settings, constraints, counts, metrics, and paper targets; exactly replays matched training-seed CF paths; writes `data.json`. It does not train/evaluate or open KDDTest+. |

The visual exporter requires the project Python environment and existing inputs/artifacts. The page itself is self-contained with embedded JSON. The expected design reference `docs/visual/cf_model.html` was not present in the repository, so the page was styled from the layout, palette, font, and control requirements in the request rather than compared against that file.

### Root files

| File | Contents / role |
|---|---|
| `README.md` | Paper citation, data setup, commands, runtime expectations, repository layout, and caveats. |
| `config.py` | Seeds, epochs, patience, validation fraction, attacks, CF settings and budgets, per-dataset class labels/sizes/targets, model names. |
| `run_all.py` | CLI entry point for NSL-KDD, CICIDS17, or both; validates presence of expected input paths and dispatches the pipeline. `--force` recomputes; `--regenerate-cf` regenerates CF/CF-Aug dependent outputs while reusing Baseline and AT artifacts. |
| `requirements.txt` | Pinned Python dependencies for data processing, ML, ART, Hyperopt, DALEX, Streamlit, plotting, and tests. |
| `pytest.ini` | Pytest discovery/configuration. |

### `src/` implementation modules

| File | Contents / role |
|---|---|
| `src/data_nslkdd.py` | NSL-KDD column names, attack subtype mapping, loader, train-fitted categorical one-hot encoder. |
| `src/data_cicids17.py` | Refined CICIDS label normalization, numeric cleanup, sampling, train-only feature selection, and 72-feature validation. |
| `src/preprocessing.py` | Global seeding, stratified fit/validation split, training-only median imputation and MinMax scaling. |
| `src/model.py` | Three-layer dense network builder with BatchNorm, ReLU, dropout, and softmax output. |
| `src/train.py` | Seeded Keras training, early stopping, best-weight restore, optional training checkpoint. |
| `src/tuning.py` | Hyperopt TPE search over batch, learning rate, dropout, and hidden width. |
| `src/attacks.py` | ART FGSM/PGD creation and epsilon-bound assertion. |
| `src/counterfactuals.py` | `Feasibility` projection/integrity checking; single and batched restart CF searches; validation-based attempt-budget helper. |
| `src/pipeline.py` | Stage-resumable experiment orchestration and result persistence. Loader outputs are converted to float NumPy arrays before NumPy-style column slicing; this is the root fix for the DataFrame `InvalidIndexError`. It saves settings, datasets, models, metrics, DALEX, PCA, plots, and report. |
| `src/evaluate.py` | OA, weighted/macro/per-class F1 and confusion matrix. |
| `src/explain_dalex.py` | DALEX global permutation feature importance. |
| `src/pca_analysis.py` | PCA fit on originals and synthetic-sample projections/displacement. |
| `src/plots.py` | Metric bars, PCA panels, importance rank heatmap. |
| `src/stability.py` | DALEX importance rank/value stability relative to Baseline. |
| `src/report.py` | Paper target constants and generated Markdown comparison report. |
| `src/__init__.py` | Package marker. |

### `scripts/`, `tests/`, and `app/`

| File | Contents / role |
|---|---|
| `scripts/download_nslkdd.py` | Download/normalize/verify helper for the exact NSL-KDD splits; refuses to use full KDDTrain+ as a substitute. |
| `scripts/diagnose_counterfactuals.py` | Training-set CF failure diagnosis (raw flips, projected flips, feasibility/tau, distance, iteration cap). Its current implementation calls the shared NSL loader, which also parses the test file even though diagnostic calculations use the training split; this historical behavior is documented in `ASSUMPTIONS.md`. Do not run it under a no-test-read restriction without first changing/authorizing that workflow. |
| `scripts/tune_cf_validation.py` | Validation-row CF search setting sweep and yield/distance summaries. It calls the shared loader as written, so the loader also reads the test file; despite only using validation rows for selection, it is not safe to rerun under a strict no-test-read instruction without refactoring. |
| `scripts/tune_cf_u2r_validation.py` | U2R restart/top-k/tau/noise sweep on validation U2R examples. Same shared-loader test-file caveat as above. |
| `scripts/smoke_pipeline.py` | Small synthetic 80-row, 4-feature, 2-class smoke workflow covering baseline, attacks, augmented models, CF, evaluation, DALEX, PCA, stability and plots. Writes only to `artifacts/smoke/`; records `used_for_real_metrics=false`. |
| `tests/test_invariants.py` | Tests train-only scaler fitting, attack epsilon and doubled size, CF flip/feasibility/tau, NSL data row/count verification if inputs are present, and CICIDS loading if present. |
| `tests/test_cf_targets.py` | Ensures each class produces at least 50% of the generated-CF deficit and final CF-Aug Table 4 count. Uses train-derived counts, not evaluation metrics. |
| `app/streamlit_app.py` | Saved-artifact viewer: overview, datasets, augmentation, metrics, PCA, DALEX, live prediction/attack/CF demo, reproduction report. It can load the saved test sample array for the live demo. |

### `docs/`

| File | Contents / role |
|---|---|
| `docs/ASSUMPTIONS.md` | Detailed implementation decisions, source/validation notes, CF diagnostic and sweep results, U2R limitation, count check definition, test-split disclosure, timestamp notes. It contains early historical entries that describe the first tau=0.25 search and pre-completion data status; read the dated final NSL-KDD section for the later selected settings and completed run. |
| `docs/REPRODUCTION_REPORT.md` | Generated measured-versus-paper metrics, per-class F1, counts, PCA displacement, DALEX summary, CICIDS status, and test-split disclosure. |
| `docs/PROJECT_PROCESS_SUMMARY.md` | This file: consolidated process narrative and repository inventory. |
| `docs/visual/index.html`, `data.json`, `scripts/export_visual_data.py` | Standalone interactive working model and its training-only exporter, described above. |

## `artifacts/nslkdd/` output inventory

| File(s) | Contents / role |
|---|---|
| `best_config.json` | Saved Hyperopt-selected model configuration, reused on rerun. |
| `baseline.keras`, `fgsm.keras`, `pgd.keras`, `cf_aug.keras` | Saved Keras model weights/configs for Baseline, AT-FGSM, AT-PGD, CF-Aug. |
| `scaler.npz`, `features.json`, `data_cleaning.json`, `feature_constraints.json` | Fit transformation parameters, encoded feature names, loader metadata, and per-feature feasibility/type/bounds metadata. |
| `fgsm_augmented.npz`, `pgd_augmented.npz` | Cached adversarial examples (and their labels). |
| `fgsm_train.npz`, `pgd_train.npz` | Final doubled AT fit matrices and labels. |
| `counterfactuals.npz` | Generated CF vectors `x`, original labels `y`, and source seed vectors `source`. |
| `cf_aug_train.npz` | Final CF-Aug training matrix and retained labels. |
| `cf_search_settings.json`, `cf_attempt_budgets.json` | Final CF parameters and per-class attempt budgets. |
| `cf_diagnostics.csv`, `cf_validation_tuning.csv`, `cf_u2r_validation_tuning.json` | First-search diagnosis, broad validation sweep, and U2R-specific validation sweep. |
| `augmentation_counts.csv` | Per-class training row counts for Baseline and each augmentation regime. |
| `metrics.json` | Saved model metrics including aggregate/per-class scores and confusion matrices. It is the existing source of the measured metric values; no new evaluation was run for this summary. |
| `learning_curves.json` | Training history values when recorded by the pipeline. |
| `importance_baseline.csv`, `importance_at_fgsm.csv`, `importance_at_pgd.csv`, `importance_cf_aug.csv` | DALEX feature importance per model. |
| `importance_stability.csv` | Stability comparison against Baseline importance. |
| `pca.npz`, `pca_displacement.json` | Projected original/synthetic coordinates and mean displacement measures. |
| `fig2_metrics.png`, `fig3_pca.png`, `fig4_importance.png` | Saved metric, PCA, and importance figures. |
| `test_samples.npz` | Pipeline output containing transformed held-out examples/labels for evaluation and app demo. It was not opened for this summary. |

## `artifacts/smoke/` output inventory

This is a deliberately isolated synthetic smoke run, not NSL-KDD results. It uses 80 synthetic rows, four features, and two classes; 48 fit, 16 validation, 16 smoke-test rows. `smoke_report.json` records its synthetic-only scope and `used_for_real_metrics=false`.

- Models: `baseline.keras`, `at_fgsm.keras`, `at_pgd.keras`, `cf_aug.keras`.
- Generated synthetic examples: `fgsm_samples.npy`, `pgd_samples.npy`, `cf_sample.npz`.
- Smoke outputs: `metrics.json`, `learning_curves.json`, `pca.npz`, `pca_displacement.json`, metric/PCA/importance figures, four per-model importance CSVs, `importance_stability.csv`, and `smoke_report.json`.
- Nothing from this folder is mixed into `artifacts/nslkdd/` or the paper comparison.

## Work chronology

1. The experiment scaffold and configuration were reviewed against the paper and documented in README and assumptions/report files.
2. The NSL-KDD pipeline crashed after the 30 Hyperopt trials because a DataFrame reached NumPy-style `x[:, i]` feature inspection. `src/pipeline.py` now converts feature and label arrays immediately after loading. The completed `best_config.json` is reused rather than repeating 30 trials.
3. The original CF generator’s tau/iteration settings yielded only three feasible CFs. A training-only diagnostic showed that too-small tau and projection undoing raw flips were major causes.
4. CF search was revised to sparse gradient-directed updates with randomized restarts, projection inside the loop, and post-projection flip/feasibility checks. Validation setting sweeps and an explicitly limited two-seed U2R sweep are recorded in `docs/ASSUMPTIONS.md`. The final run did not relax U2R tau to force yield.
5. The CF set was regenerated and CF-Aug retrained. Baseline, AT-FGSM, AT-PGD, and Hyperopt artifacts were preserved. CF-Aug metrics, DALEX, PCA, report, figures and counts were refreshed in the original experiment.
6. A 50% count guard was added. The synthetic downstream smoke workflow lives only under `artifacts/smoke/`.
7. The interactive visual model was built without changing result artifacts. The exporter reconstructs the fit split from the training input only, matches each saved CF to its source and deterministic restart trajectory, and embeds a compact subset in the standalone page. JavaScript syntax and JSON embedding were checked; a browser preview was unavailable in the environment.
8. This summary document was added under `docs/`. No new model training or evaluation was run to prepare it.

## Important caveats and follow-up

- The paper’s objective and high-level pipeline are implemented, but exact CF optimizer settings and search budgets are explicit reproduction assumptions, and some class-count targets were not reached.
- The final U2R setting (512 restarts with `top_k=4`) was not directly validated as a paired setting; only two U2R validation examples support the sweep.
- Feasibility rules cover numeric bounds, feature types, one-hot integrity, and protocol immutability. They do not guarantee all causal/network-protocol relationships.
- Aggregate scores remain below the paper’s OA targets; the full saved report gives per-class deviations. PCA displacement does not match the expected ordering.
- Historical KDDTest+ access without prior approval is disclosed in `docs/REPRODUCTION_REPORT.md` and `docs/ASSUMPTIONS.md`. Do not use test-derived values for future tuning or rerun evaluation without explicit user approval.
- The visual task’s exporter imported `src.report`; Python refreshed `src/__pycache__/report.cpython-310.pyc`. The Python source, models, and experiment result files were not edited by the visual export. This cache-file side effect is noted for a complete record.
- `docs/ASSUMPTIONS.md` has dated and early historical notes that are not all current-state descriptions. The final dated NSL-KDD section and the saved `cf_search_settings.json` describe the completed CF run.
