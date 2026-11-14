# Architecture

Educational risk-estimation project. Not a medical device and not a diagnostic system.

## 1. Big picture

Two separate lifecycles share one set of code:

- **Offline (training):** `src/phase1..phase7` scripts turn the raw dataset into a verified, checksummed model artefact.
- **Online (serving):** the Streamlit app, and optionally the FastAPI service, load that artefact and answer questions. **Both call the same inference module**, so validation and prediction logic exist in exactly one place.

```
                    OFFLINE (run once, in order)
 data/raw/diabetes_dataset.csv
        │  phase1_eda        reports/phase1_*, figures
        │  phase2_cleaning   data/processed/diabetes_clean.csv
        │  phase3_split      original_train/val/test.csv + synthetic_pool.csv
        │  phase4_train      20 comparison runs -> reports/phase4_*
        │  phase5_tune       tuning, calibration, threshold -> models/best_model.joblib
        │  phase6_evaluate   one pass over the test set -> reports/phase6_*, figures
        ▼  phase7_export     models/final/diabetes_risk_model.joblib + model_card.json (SHA-256)

                    ONLINE (every request)
                                   ┌──────────────────────────┐
   browser ──► Streamlit app ────► │                          │
   (app/)      direct import       │   src/inference.py       │ ──► models/final/
                                   │   validate -> predict    │     (checksum verified
   HTTP client ► FastAPI ────────► │   -> risk band, warnings │      before unpickling)
   (api/)       local only         └──────────────────────────┘
```

## 2. Components

| Component | Location | Responsibility |
|---|---|---|
| Preprocessing | `src/preprocessing.py` | Column lists, loading, `get_xy`, the rules applied to raw data |
| Feature pipeline | `src/features.py` | `build_feature_pipeline`: one-hot encoding (and optional scaling and engineered features used only in experiments). Fitted on training data only |
| Model zoo | `src/model_zoo.py` | The five model families compared in Phase 4 |
| Evaluation helpers | `src/evaluation.py` | Shared metric functions |
| Risk model | `src/risk_model.py` | `RiskModel` (pipeline + calibrator + threshold + metadata) and `ScoreCalibrator` (sigmoid or isotonic) |
| Inference | `src/inference.py` | Strict input validation, prediction, risk bands, checksum-verified model loading, sample patients, disclaimer text |
| Streamlit app | `app/` | `streamlit_app.py` (navigation), `ui.py` (styling, cached loaders, shared widgets), `views/` (home, project, predict, performance, explorer, about) |
| API | `api/main.py` | Endpoints `/`, `/health`, `/model-info`, `/predict`, `/predict/batch`; uniform error format; optional, local only |
| API middleware | `api/middleware.py` | 64 KiB request limit (including chunked uploads) and security headers |
| Launcher | `run_app.py` | Preflight checks (`--check`), starts the app and optionally the API (bound to 127.0.0.1) |
| Tests | `tests/` | 284 tests; see section 5 |

## 3. Training design decisions

| Decision | Why |
|---|---|
| `is_synthetic` never used as an input | All synthetic rows are positive, so it would leak the label |
| Duplicates removed before splitting | Prevents identical rows landing in both train and test |
| Validation and test contain original rows only | Pooled data is 30% positive; the original population is 8.8%. Synthetic rows would inflate every metric |
| Synthetic rows used for training only | They add positive examples; Phase 4 showed they raise recall and lower precision at a fixed threshold |
| Calibration on out-of-fold predictions for original rows | Corrects the prevalence shift caused by synthetic rows without touching validation or test |
| Threshold chosen on validation only: largest value with recall at least 0.90 | Screening-style trade-off; the test set never influences it |
| Model chosen by PR-AUC after calibration, with recall, ROC-AUC and Brier as support | Accuracy alone is misleading at 8.8% prevalence |
| Base 8 features, no scaling | Engineered features did not help the tree models; random forest needs no scaling |

## 4. Serving design decisions

- **One inference module.** `DiabetesRiskPredictor` validates a record, builds the same DataFrame the training pipeline expects, calls the same `predict_risk`, and adds the risk band and warnings. The app imports it directly (no HTTP hop), which keeps Streamlit Community Cloud deployment to a single process.
- **Strict validation before the model.** Hard limits reject impossible values (age 0 to 120, BMI 10 to 100, HbA1c 3 to 15, glucose 50 to 600). Values outside the training range but inside those limits are scored with a warning. Unknown categories are rejected, because the encoder would otherwise silently zero them.
- **Integrity.** `model_card.json` stores the SHA-256 of the model file. Loading compares it before unpickling, because a joblib file is a pickle and can execute code. A scikit-learn major.minor mismatch raises a warning.
- **Honest display.** Probabilities show as `<0.1%` or `>99.9%` rather than 0% or 100%. A risk band (low below 5%, moderate, high from the threshold, very high from 50%) accompanies every number, and every result carries a disclaimer.
- **No persistence.** Nothing the user enters is stored or logged; the app has no free-text fields.
- **API is optional and local.** It adds a size limit, security headers and uniform errors but **no authentication or rate limiting**, so it is not deployed and the launcher binds it to `127.0.0.1`.

## 5. Test architecture

| Layer | Files | What it protects |
|---|---|---|
| Unit | `test_inference.py`, `test_edge_cases.py` | Validation, boundaries, numeric parsing, risk bands, batch behaviour, fuzzing |
| Consistency | `test_consistency.py` | Exported preprocessing equals a fresh refit; test metrics reproduced exactly from raw records; determinism across processes and threads |
| Security | `test_security.py` | Body limit, headers, error format, no leakage, checksum before unpickling, escaped HTML, no secrets |
| Component | `test_api.py`, `test_app.py` | FastAPI via TestClient; Streamlit pages via AppTest |
| Integration | `test_integration.py` | App, API and module agree; graceful failure when the model cannot load; launcher |
| Live | `test_live.py` | Real servers, concurrent HTTP, headless browser at phone and desktop widths, dark mode |
| Deployment | `test_deployment.py` | Exact pins match the model card, no absolute paths, size limits, secrets hygiene, disclaimers |

## 6. Data and artefact flow

| Artefact | Produced by | Consumed by |
|---|---|---|
| `data/processed/diabetes_clean.csv` | phase2 | phase3, Data explorer page |
| `data/processed/original_*.csv`, `synthetic_pool.csv` | phase3 | phase4 to phase6, consistency tests |
| `models/best_model.joblib` | phase5 | phase6, phase7, one parity test |
| `models/final/*` | phase7 | inference module, app, API, tests |
| `reports/*`, `reports/figures/*` | phases 1 to 9 | Model performance and Data explorer pages, documentation |

## 7. Dependency boundaries

- `requirements.txt`: what the app needs at run time (Streamlit, Altair, pandas, numpy, scipy, scikit-learn, joblib). Exact pins; scikit-learn must match the model card.
- `requirements-api.txt`: adds FastAPI, uvicorn and pydantic.
- `requirements-dev.txt`: adds test tools, Playwright, and the plotting and SHAP libraries needed only to re-run the phase scripts.
- Python 3.12 or newer is required by the pinned numpy and scipy.
