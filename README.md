# Faithful IDS augmentation reproduction

Reproduction scaffold for Al-Essa et al., “From Hardening to Understanding: Adversarial Training vs. CF-Aug for Explainable Cyber-Threat Detection System,” DOI 10.32604/cmc.2026.076608. Measured output is never replaced by the paper's reported targets.

## Setup

Use the project `.venv` (Python 3.10.4 on the tested Windows host) and install `requirements.txt`, then place source files in `data/raw/`:

- NSL-KDD: `KDDTrain+_20Percent.txt` and `KDDTest+.txt` from [UNB CIC NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html).
- Refined CICIDS2017 (WTMC 2021): download the regenerated `dataset.zip` from the WTMC2021 Tools & Dataset page and extract its CSV files under `data/raw/cicids17/`.

To fetch and verify the exact NSL-KDD splits, run `python scripts/download_nslkdd.py`. This requires network access; it refuses to replace the 20% split with full KDDTrain+. For CICIDS17, use the regenerated/refined CSV download linked from the WTMC2021 Tools & Dataset page, not the original uncleaned archive.

Run `python run_all.py --dataset nslkdd` first, then `python run_all.py --dataset cicids17`; use `python run_all.py --dataset all` to run both in sequence. Add `--force` to recompute saved stages. It tunes once per dataset, trains four models, evaluates on the held-out test split, computes DALEX explanations and PCA products, and saves outputs under `artifacts/`. Start the viewer with `streamlit run app/streamlit_app.py`.

The full experiment is compute intensive: Hyperopt performs 30 runs per dataset and each training can last 150 epochs. ART attacks operate offline over the training split. CF search is row-wise. Runtime depends heavily on hardware; expect hours on CPU. The app loads saved artifacts and reports which output is missing if a run is incomplete.

## Layout

`config.py` holds the seed and settings; `src/` holds loaders, preprocessing, models, attacks, counterfactuals, evaluation and plots; `docs/` records assumptions and result gaps; `tests/` contains invariant checks.

## Caveats

Exact replication depends on the paper's cleaned source data and its undocumented implementation details. Read `docs/ASSUMPTIONS.md` and `docs/REPRODUCTION_REPORT.md`. The CICIDS loader intentionally errors unless 72 numeric features and both requested sample pools are available. The counterfactual feature feasibility metadata must be completed for a particular encoded dataset before interpreting generated examples as protocol-valid.
