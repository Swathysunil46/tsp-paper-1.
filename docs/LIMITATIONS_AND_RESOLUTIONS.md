# Limitations faced and how they were handled

**Project:** NSL-KDD reproduction of Baseline, AT-FGSM, AT-PGD, and CF-Aug  
**Prepared:** 24 November 2026

This document records the main obstacles encountered during the reproduction and the action taken for each. “Resolved” means the implementation obstacle was corrected. “Mitigated” means the work was constrained or documented but the underlying issue remains. “Open” means it was not resolved in the current project state.

For the complete project/file inventory, settings, process and saved outcomes, see [PROJECT_PROCESS_SUMMARY.md](PROJECT_PROCESS_SUMMARY.md). The detailed setting-by-setting logs and historical disclosures remain in [ASSUMPTIONS.md](ASSUMPTIONS.md) and [REPRODUCTION_REPORT.md](REPRODUCTION_REPORT.md).

## Data and preprocessing

| Limitation | How it was handled | Current status |
|---|---|---|
| NSL-KDD acquisition was unreliable. The `nidsdata` fetch failed in the documented attempt; the Zenodo fallback did not contain the required `KDDTrain+_20Percent.txt`. | The download helper validates file width, attack labels, row counts and class counts, and refuses to silently substitute the full KDDTrain+ training file. The expected NSL-KDD files are now present under `data/raw/`. | **Partly resolved.** Inputs are present and the NSL-KDD run completed, but no checksum or manifest proves the exact local transfer route. The declared source is UNB CIC’s NSL-KDD dataset page. |
| The paper’s CICIDS17 feature exclusions were not fully enumerated, and the refined dataset differs from the original release. | The project uses the WTMC2021 refined release. It derives constant and duplicate removal from training data and excludes `Src Port`/`Dst Port` identifiers to reach the paper’s 72-feature matrix. This choice is recorded as an assumption. | **Mitigated.** The loader passes the 72-feature contract, but the exact paper feature-selection rule cannot be confirmed from the paper’s description. CICIDS17 is not trained in this project state. |
| Categorical NSL-KDD fields cannot be fed directly to the dense model. | `src/data_nslkdd.py` fits one-hot encoding for protocol, service and flag using training categories; downstream features are numeric. The encoded model input has 118 columns. | **Resolved for the current dataset.** This is a representation step; it does not add causal traffic semantics. |
| Imputation/scaling could leak validation or test ranges. | `src/preprocessing.py` splits first and fits the median imputer and MinMax scaler on fit rows only. Validation and evaluation data are transformed with those saved fit-derived parameters. | **Resolved in the pipeline design.** The held-out evaluation still occurred historically, as disclosed below. |

## Pipeline and computational issues

| Limitation | How it was handled | Current status |
|---|---|---|
| After Hyperopt trial 30, feature-type inspection failed with `pandas.errors.InvalidIndexError` because a DataFrame was indexed as `x[:, i]`. | `src/pipeline.py` converts loader feature arrays to floating-point NumPy arrays immediately after loading, before NumPy column slicing and feature checks. | **Resolved.** The saved best Hyperopt configuration is reused on an ordinary rerun, so the 30 trials are not repeated unless forced. |
| Full searches and training are compute-heavy. | A small synthetic smoke pipeline was run separately under `artifacts/smoke/`; it exercises training, FGSM/PGD, CF generation, evaluation, DALEX, PCA, stability and plotting. It records `used_for_real_metrics=false`. | **Mitigated.** Smoke outputs are kept apart from `artifacts/nslkdd/`; the smoke set is only a code-path check, not evidence of NSL-KDD performance. |
| Some diagnostic/tuning scripts use the shared loader that parses both train and test files, even when only validation arrays are subsequently used. | This behavior and the affected files (`scripts/diagnose_counterfactuals.py`, `scripts/tune_cf_validation.py`, `scripts/tune_cf_u2r_validation.py`) are documented. The visual exporter separately reconstructs the fit/validation split from KDDTrain+ only. | **Open for those scripts.** Under a no-test-read restriction, do not rerun them until the loaders are refactored to be training-only or the user authorizes the read. |

## Counterfactual generation

### Why the first search produced only three candidates

The original search used tau 0.25, a 0.01 step, 100 updates and one deterministic path per seed. On the 20,153-row fit split, feature projection often undid raw prediction flips, and tau was too small for many moves. The training-only diagnosis is saved in `artifacts/nslkdd/cf_diagnostics.csv`; its summary and full validation sweep log are in `docs/ASSUMPTIONS.md`.

The response was to keep the paper’s constrained minimum-L1 prediction-flip objective while changing only low-level search choices that the paper does not specify in an executable way:

- Use sparse gradient-directed feature updates, small randomized restart noise, noisy gradient feature selection, and alternate non-baseline target classes.
- Project candidates inside the iteration loop, then recheck the model prediction, L1 limit, and feature constraints after projection.
- Raise tau from 0.25 to 3.0 based on training/validation behavior; tau was not raised for the final U2R choice to force a yield.
- Use 80 updates, step size 0.10 and selection noise 0.20. Use top_k 1 generally and top_k 4 for U2R.
- Apply per-class restart attempt budgets of 2 / 8 / 6 / 20 / 512 for Normal / DoS / Probe / R2L / U2R.

The final search implementation and settings are in `src/counterfactuals.py`, `config.py`, and `artifacts/nslkdd/cf_search_settings.json`. Candidates retain the seed’s original label. The detailed sweep and final limitations are logged in `docs/ASSUMPTIONS.md`.

### Remaining CF limitations

| Limitation | Response / resolution | Current status |
|---|---|---|
| Integer/count inverse-scaling can produce small float32 rounding error after projecting to an integer. Earlier validation used a tighter tolerance and rejected some valid projected values. | `Feasibility.valid` uses a 1e-4 tolerance for inverse-scaled integer checks while projection still rounds to integers. | **Resolved for numerical roundoff.** It does not relax the actual integer projection rule. |
| Feature-level constraints do not encode every relationship that makes a network flow causally or operationally possible. | Bounds, non-negativity, binary/integer type, one-hot integrity and immutable protocol columns are enforced; the limitation is stated in the report and visual. | **Open.** These checks should not be described as a full traffic simulator or causal validity proof. |
| Multiple CF examples per source seed were needed to approach Table 4 additions, while the paper’s pseudocode is ambiguous about multiplicity. | Independent deterministic restarts produce distinct feasible flips; generated rows and counts are retained and reported rather than padded with invented examples. | **Method choice documented.** The exact restart policy is a reproduction assumption. |
| Only two U2R validation seeds are available, making yield estimates highly uncertain. | The U2R sweep results and per-seed yields were logged; tau stayed at 3.0. | **Open sampling limitation.** Validation estimates may not predict the nine U2R fit seeds. |
| The final U2R pair of 512 restarts and top_k 4 was not directly tested together; top_k 4 was evaluated at 1,024 restarts. | The mismatch and extrapolation are disclosed; no claim is made that the exact final pair was validated. | **Open.** This uncertainty remains in the final U2R count. |
| The paper’s full Table 4 count targets were not reached for every class. | A 50% generated-CF and CF-Aug-count regression test was added. It uses fit-derived counts and target constants, not evaluation scores. | **Partly mitigated.** The 50% guard passed, but it does not mean the exact paper counts were met. DoS, R2L and U2R remain below the total target. |

### Achieved counts

| Class | Generated CFs | Target additions | CF-Aug achieved | Table 4 target |
|---|---:|---:|---:|---:|
| Normal | 3,396 | 3,396 | 14,155 | 14,155 |
| DoS | 2,315 | 2,936 | 9,702 | 10,323 |
| Probe | 1,758 | 1,758 | 3,589 | 3,589 |
| R2L | 366 | 498 | 533 | 665 |
| U2R | 406 | 457 | 415 | 466 |

“Target additions” are Table 4 CF-Aug total targets minus the fit-split Baseline counts. “CF-Aug achieved” is the actual fit rows plus generated CF rows. The 50% regression test checks both generated CFs against half of target additions and final CF-Aug rows against half of Table 4 totals.

## Results and reproduction fidelity

| Limitation | How it was handled | Current status |
|---|---|---|
| Saved overall accuracy is below paper values by roughly 3.6–4.1 percentage points. Weighted F1 is also below paper targets. | The report keeps measured values separate from paper targets; the visual labels them as ours vs. paper. No result was overwritten with a target value. | **Open performance gap.** No tuning against test metrics is authorized. |
| CF-Aug macro F1 is closer to its target than its OA/weighted F1, while minority class scores still differ from the paper. | Per-class F1 and confusion matrices are preserved in the existing `metrics.json` and reproduction report. | **Open reproduction gap.** This describes measured results; it does not identify a single proven cause. |
| PCA displacement did not follow the paper’s expected order. Saved values are CF 0.032679, FGSM 0.021118, PGD 0.021418, so `d_CF < d_FGSM < d_PGD` fails. | The observed values and failed ordering are reported. | **Open.** No PCA or CF settings were changed based on evaluation results. |
| The project is not an exact code reproduction because the paper does not pin down all search details and the implementation has explicit assumptions. | Settings, feature constraints, budgets, validation sweeps and count discrepancies are recorded in `docs/ASSUMPTIONS.md`; the process summary distinguishes core methodology from implementation choices. | **Documented, not eliminated.** |

## Test-split access and safeguard

The historical `run_all.py --regenerate-cf` invocation proceeded into evaluation and read KDDTest+ before approval. The saved `metrics.json` and corresponding report/figures are therefore test-derived. The prior report and assumptions file disclose this. The diagnostics/tuning scripts also called a loader that parsed test input even when their selection logic used only training/validation observations.

This historical access cannot be undone. The handling since then has been:

1. Record the disclosure in `docs/REPRODUCTION_REPORT.md` and `docs/ASSUMPTIONS.md`.
2. Use existing saved metrics for reporting rather than rerunning evaluation.
3. Require user approval before future test-split reads, test-dependent tuning, or evaluation refresh.
4. Build the visual data exporter to read KDDTrain+ and train-derived artifacts only. It uses the existing metrics artifact for display but does not open KDDTest+ or `test_samples.npz`.

This is a safeguard for future work, not a claim that earlier test access did not happen.

## Visual deliverable constraints

| Limitation | How it was handled | Current status |
|---|---|---|
| The requested design reference `docs/visual/cf_model.html` was not present. | The visual was implemented from the specified layout, colors, typography, controls and content requirements. | **Open visual comparison gap.** Exact matching to the missing reference could not be checked. |
| Browser preview was disabled in the environment. | Embedded JSON and JavaScript syntax were checked statically; the page contains no data `fetch` and only references Google Fonts externally. | **Partly checked.** It is structured to open from disk, but no actual double-click/browser interaction verification was possible here. |
| A previous export imported `src.report`, which refreshed `src/__pycache__/report.cpython-310.pyc`. | The side effect was disclosed; the Python source, model files, metrics, and experiment arrays were not changed by the visual export. The exporter now disables bytecode writes before importing repository modules. | **Known incidental cache change.** The cache file was not restored. |

## Current boundary and next steps

- Completed: NSL-KDD main experiment, saved report and figures, CF diagnosis/validation sweeps, count guard, isolated smoke workflow, and standalone visual files.
- Not completed: CICIDS17 model run; exact Table 4 counts for DoS/R2L/U2R; a directly validated final U2R `512 × top_k=4` setting; a causal traffic-feasibility model; browser preview against the missing design reference; closing the accuracy/PCA gaps.
- Safe next work without accessing test data: improve documentation, check artifacts without opening test-split files, or refactor the diagnostics/tuning loaders to be training-only. Any tuning or evaluation involving KDDTest+ requires explicit approval first.
