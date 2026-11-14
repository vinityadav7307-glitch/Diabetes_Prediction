# Project Progress: Diabetes Risk Explorer

Educational risk-estimation project. Not a medical device and not a diagnostic system.

**Status: all 10 phases complete (last update 2026-11-13).** Remaining work is manual and needs your accounts: push to GitHub and deploy on Streamlit Community Cloud (see `docs/DEPLOYMENT.md`).

## Phase log

| Phase | Topic | Outcome | Main outputs |
|---:|---|---|---|
| 1 | Data understanding and EDA | `is_synthetic` identified as label leakage (all 29,088 synthetic rows positive); original prevalence 8.8% vs 30.0% pooled | `reports/phase1_eda_report.txt`, `reports/figures/` |
| 2 | Cleaning and preprocessing | Dropped 18 `Other` gender rows and 2,084 duplicate synthetic rows; 123,132 rows left | `data/processed/diabetes_clean.csv`, `src/preprocessing.py`, `src/features.py` |
| 3 | Leak-free splitting | Stratified original-only train/val/test (67,288 / 14,420 / 14,420) plus a synthetic training pool; zero overlap | `data/processed/*.csv`, `reports/phase3_*` |
| 4 | Model training | 20 runs (5 models x original vs augmented x base vs engineered features); validation comparison | `reports/phase4_*` |
| 5 | Tuning, calibration, threshold | Random forest + synthetic rows, isotonic calibration, threshold 0.1129 (validation recall at least 0.90) | `models/best_model.joblib`, `reports/phase5_*` |
| 6 | Evaluation and explainability | Test recall 0.914, specificity 0.951, precision 0.642, ROC-AUC 0.988, PR-AUC 0.925; calibration, subgroups, SHAP | `reports/phase6_*`, `reports/figures/phase6/` |
| 7 | Serialization and backend | Checksummed model, inference module, FastAPI wrapper, API docs | `models/final/`, `src/inference.py`, `api/`, `docs/API.md` |
| 8 | Streamlit frontend | Six-page responsive dashboard calling the model directly | `app/`, `reports/phase8_frontend_report.md` |
| 9 | Integration, testing, validation | 272 tests passing; 9 defects fixed | `tests/`, `reports/phase9_testing_report.md` |
| 10 | Deployment and final documentation | Repo prepared, clean-environment install and run verified, docs written, 12 deployment tests added | `README.md`, `docs/DEPLOYMENT.md`, `docs/FINAL_REPORT.md`, `.gitignore`, requirements files |

## Phase 10 summary

**Done**
- Inspected the complete project: 101 files to commit, 40.75 MiB packed, largest file 19.5 MB (no Git LFS needed). Phase 4/5 model folders (about 73 MB, regenerable) are git-ignored.
- Dependencies: `requirements.txt` (app only, exact pins) installs cleanly into an empty virtual environment (`pip check` clean). Added `requirements-api.txt` and `requirements-dev.txt`. Found and documented that `numpy 2.5` and `scipy 1.18` need **Python 3.12 or newer**.
- Added `.gitignore`, `.gitattributes` (model files binary so line-ending conversion cannot break the checksum), `.streamlit/secrets.toml.example` (no secrets are needed).
- `run_app.py`: API now binds to `127.0.0.1` explicitly; the launcher's file check now fails when run outside the project instead of passing with zero files.
- Wrote `README.md`, `docs/DEPLOYMENT.md` (GitHub and Streamlit steps, post-deployment checklist, error table) and `docs/FINAL_REPORT.md`.
- Added `tests/test_deployment.py` (12 tests): exact pins, pins match the model card, no absolute paths, size limits, secrets hygiene, localhost-only API, disclaimers present, documented commands and links exist.

**Verified**
- Fresh clone of a throwaway repository, new directory, clean virtual environment from `requirements.txt` only: preflight passes, model loads with checksum verified, all 6 pages render at 390 px and 1280 px with no errors, an estimate is produced, memory about 470 MB.
- The same fresh clone passes all 272 earlier tests.
- Final run in the project: **284 passed** (272 earlier + 12 new); 263 pass without the live-server tests. The trained model file and all evaluation results are unchanged (SHA-256 identical to the Phase 7 export).

**Not verified**
- A live deployment on Streamlit Community Cloud. It needs your GitHub and Streamlit accounts. Nothing here claims it succeeded.

## Final test results

| Suite | Tests | Result |
|---|---:|---|
| Inference, API, Streamlit app (Phases 7 and 8) | 64 | pass |
| Edge cases | 132 | pass |
| Consistency, security | 37 | pass |
| Integration | 18 | pass |
| Live servers and browser | 21 | pass |
| Deployment readiness (Phase 10) | 12 | pass |
| **Total** | **284** | **all pass** (2 min 13 s; 263 in 48 s without live tests) |

## Final folder structure

```
diabetes_prediction/
├── README.md                       Project overview, quick start, disclaimers
├── PROJECT_PROGRESS.md             This file
├── requirements.txt                App runtime (exact pins; used by Streamlit Cloud)
├── requirements-api.txt            Optional API (local only)
├── requirements-dev.txt            Tests, browser tests, phase scripts
├── run_app.py                      Preflight check and launcher
├── pytest.ini
├── .gitignore  .gitattributes
├── .streamlit/
│   ├── config.toml
│   └── secrets.toml.example        Template only; real secrets.toml is git-ignored
├── app/                            Streamlit app: streamlit_app.py, ui.py, views/ (6 pages)
├── api/                            FastAPI: main.py, middleware.py, export_openapi.py
├── src/                            preprocessing, features, model_zoo, evaluation, risk_model,
│                                   inference, phase1..phase7 scripts
├── models/
│   ├── final/                      diabetes_risk_model.joblib (20.0 MB) + model_card.json
│   ├── best_model.joblib           Training-time object (parity test)
│   ├── phase4/  phase5/            Regenerable; git-ignored
├── data/
│   ├── raw/diabetes_dataset.csv
│   └── processed/                  diabetes_clean.csv, original_train/val/test.csv, synthetic_pool.csv
├── reports/
│   ├── phase1..phase9 reports, CSVs and JSON
│   └── figures/                    5 EDA figures; phase6/ holds 12 evaluation and SHAP figures
├── docs/                           FINAL_REPORT.md, DEPLOYMENT.md, API.md, openapi.json
└── tests/                          10 files, 284 tests
```

## Deliverables checklist

- [x] Complete project inspected before changes
- [x] `requirements.txt` verified (clean install, `pip check` clean, Python 3.12+ requirement documented)
- [x] GitHub preparation (`.gitignore`, `.gitattributes`, size check, instructions)
- [x] Comprehensive `README.md`
- [x] Streamlit Community Cloud configuration and instructions
- [x] Model files and sizes checked (largest committed file 19.5 MB)
- [x] Model loading verified in a clean, fresh-clone environment
- [x] Secrets and environment variables handled safely (none required; template and rules in place)
- [x] No local absolute paths (searched and enforced by a test)
- [ ] Application tested after deployment on Streamlit Community Cloud (**needs your accounts**)
- [x] Deployment errors and solutions documented
- [x] GitHub upload and deployment instructions
- [x] Final project report
- [x] Medical disclaimers in README, reports, deployment guide and the app
- [x] API not exposed publicly (not deployed; no authentication or rate limiting; localhost-only launcher)
- [x] Trained model and evaluation results unchanged
- [x] All earlier tests preserved; suite re-run (284 passing)
- [x] `PROJECT_PROGRESS.md` updated
- [x] Review package `Diabetes_Prediction_Complete_Project.zip` built and verified (see the section below)

## Known limitations

1. Single public, partly synthetic dataset with imputation artefacts; results may not transfer to any real population.
2. No clinical validation; the output is a risk estimate, not a diagnosis.
3. Precision 0.64 at the high-recall threshold (about one in three flagged people is a false alarm).
4. Calibration underestimates by about 2 to 5 points in the 5% to 40% range.
5. Small subgroups (children) have wide uncertainty; recall differs by 11 points across age bands; no fairness analysis beyond age and gender.
6. The API has no authentication or rate limiting and must stay local.
7. Streamlit Community Cloud deployment is unverified.
8. Dataset licence and origin are not documented; confirm redistribution rights before making the repository public. No project `LICENSE` has been chosen.
9. Built and tested only with the pinned versions on Python 3.13.

## Manual steps for you

1. Check the dataset licence, choose a project licence, replace `<your-username>` in `README.md`.
2. Push to GitHub and deploy (commands in `docs/DEPLOYMENT.md`; main file `app/streamlit_app.py`, Python 3.13 or 3.12).
3. Tick the post-deployment checklist in `docs/DEPLOYMENT.md` on the live URL.

## Review package

`Diabetes_Prediction_Complete_Project.zip` (made after Phase 10) holds the whole project for external review. It leaves out the raw dataset (terms undocumented; see `data/raw/README.md`), `models/phase4/` and `models/phase5/` (regenerable), caches, logs and anything credential-like. `MANIFEST.txt` inside lists every file with its SHA-256 and `START_HERE.txt` gives run instructions. The phases themselves are scripts in `src/`; the teaching notebooks are described below. Also added for the package: `docs/ARCHITECTURE.md`, `reports/phase8_frontend_report.md`, `reports/phase9_coverage.txt`.

## Notebooks (added after Phase 10)

Seven executed teaching notebooks in `notebooks/` (01 data exploration, 02 preprocessing, 03 feature engineering and splitting, 04 model training, 05 hyperparameter tuning, 06 evaluation and explainability, 07 final prediction demo), plus `notebooks/README.md` and `requirements-notebooks.txt`. They reuse `src/` modules, recompute results in memory and assert equality with the saved Phase 2 to 6 artefacts; they write nothing to the project. Notebooks 1 and 2 need the raw CSV (not redistributed). Model, split, threshold, calibration and saved results are unchanged. Suite now 299 passing. `tests/test_notebooks.py` checks validity, executed outputs, no errors, no absolute paths, and that `is_synthetic` is never a model input.
