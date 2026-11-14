# Phase 9: Integration, Testing and Validation Report

Educational risk-estimation tool. Not a medical diagnostic system.

## Result

**272 tests, 272 passed** (full suite 2 min; 251 without the live tests in about 50 s).
Coverage of deployed code: `api/main.py` 98%, `api/middleware.py` 100%, `src/inference.py` 88%.
(Training-only modules, `model_zoo`, `evaluation`, `risk_model` internals, are exercised by the
phase scripts, not by the test suite.)

| File | Tests | What it covers |
|---|---:|---|
| `test_inference.py` | 34 | Validation, prediction, risk bands, batch (Phase 7) |
| `test_api.py` | 19 | Endpoints and error formats via TestClient (Phase 7) |
| `test_app.py` | 11 | Streamlit pages and form flow via AppTest (Phase 8) |
| `test_edge_cases.py` | 132 | Boundaries, corner combinations, numeric forms, hostile strings, fuzzing, batch sizes |
| `test_consistency.py` | 14 | Preprocessing and prediction consistency |
| `test_security.py` | 23 | Size limits, headers, error handling, model integrity, code audits |
| `test_integration.py` | 18 | App, API and module parity; failure handling; launcher |
| `test_live.py` | 21 | Real uvicorn and Streamlit servers, concurrent HTTP, headless Chromium |

## Requirement by requirement

1. **Integration.** One inference module serves the Streamlit app (direct import) and the
   FastAPI wrapper. For 7 inputs spanning all risk bands, the module, the API (TestClient and a
   live server) and the app UI (AppTest and a real browser) return identical probability
   display, class and band. The batch endpoint equals the module exactly.
2. **Frontend/backend communication.** Live: browser result equals the API response for the same
   patient. Changing the example clears the old estimate. All 6 pages render at 390 px and
   1280 px with no exception, no JS page error and no sideways scroll. Dark mode keeps text
   contrast.
3. **Valid/invalid inputs.** Every field is checked for type, category and limits; all problems
   are reported at once in a uniform error format (API 422, form messages in the app).
4. **Edge cases.** Hard limits tested at the limit and the next representable float; the
   training-range edges produce warnings, not errors; 32 corner combinations; strings,
   booleans, bytes, NaN/Inf, huge numbers, hostile text; batches up to 5,000 rows with per-row
   error reporting; random valid and junk fuzzing.
5. **Missing/out-of-range inputs.** Missing, extra, null and wrong-type fields give 422 with the
   field named; values outside training range but within hard limits are scored with a visible
   warning.
6. **Model loading.** Checksum is verified before unpickling (tested by making `joblib.load`
   fail if called). Tampered file, tampered or missing card checksum, corrupt card, wrong
   object, empty folder, env-var override and a sklearn minor-version mismatch are covered. The
   API stays up and reports 503; the app shows a friendly error on every model page.
7. **Prediction consistency.** Re-scoring the held-out test records from raw dicts through the
   inference module reproduces the model card exactly (TP 1162, FN 110, FP 649, TN 12499;
   ROC-AUC and PR-AUC to 1e-9). This was verification only; nothing was tuned. Predictions are
   identical across repeated loads, a fresh process in another directory, alone vs in any batch
   or order, 8 threads, and 80 concurrent HTTP requests. Risk drivers (HbA1c, glucose, age)
   move the estimate in the expected direction.
8. **Preprocessing consistency.** A pipeline refit from the source code on the training data
   gives values identical to the exported one (13 columns). Its categories match the inference
   constants; unseen categories are blocked before they could be silently zero-encoded;
   `is_synthetic` is not an input.
9. **Security and error handling.** See bugs c, d, e, f below. Also verified: generic 500
   without leaks and the server keeps working; logs contain no patient values; no CORS
   headers; no secrets or `eval`/`exec`/`subprocess`/`pickle.loads` in deployed code; every
   `unsafe_allow_html` f-string escapes user-derived values (AST audit); no free-text or
   file inputs; Streamlit XSRF/CORS protections left on and usage stats off.
10. **Bugs fixed.** Eight, below.

## Bugs found and fixed

| # | Bug | Fix |
|---|---|---|
| a | `float()` accepted `"1_0"`, non-ASCII digits and bytes | Strict ASCII number parser; bytes and booleans rejected |
| b | `10**400` raised an uncaught `OverflowError` (would be a 500) | Caught, returned as a validation error |
| c | No request size limit | 64 KiB limit middleware (Content-Length and chunked) |
| d | 404/405 returned a different JSON shape | One handler, uniform `{error, message, details}` |
| e | No security headers | `Cache-Control: no-store`, `nosniff`, `no-referrer` on all responses |
| f | Error messages could echo megabytes of user input | Echoed values truncated to 40 characters |
| g | App showed a stale estimate beside a newly loaded example | Estimate cleared when an example is loaded |
| h | Chunked oversized body returned 400 (FastAPI swallowed the limit exception) | Limit exception now derives from `BaseException`, so 413 is returned |

Also fixed while testing: the launcher's file check passed when run outside the project
(zero files found); it now fails with a clear message.

## Residual risks and limits

- **No authentication or rate limiting** on the API. Fine for local use; do not expose publicly.
- The API accepts JSON `true` for hypertension and numeric strings for numbers (pydantic lax
  mode); the inference layer re-validates, so results are unaffected.
- Not tested on Streamlit Community Cloud or another host. That is Phase 10.
- The app loads Google Fonts, so exact typography needs internet; layout falls back cleanly.
- Calibration underestimates by roughly 2 to 5 points in the 5 to 40% range (Phase 6); the UI
  states estimates are approximate.
- Model quality limits are unchanged: results come from a synthetic-augmented public dataset,
  and are a risk estimate, not a diagnosis.
- Python 3.13 and the pinned versions were used; other versions are untested.

## Commands

```bash
pip install -r requirements.txt
pip install fastapi uvicorn httpx pytest pytest-cov playwright   # API + tests (+ browser tests)
python -m playwright install chromium                            # only for browser tests

python src/phase7_export.py        # only if models/final/ is missing
python run_app.py --check          # preflight
python run_app.py                  # app at http://localhost:8501
python run_app.py --api            # app plus API at http://localhost:8000/docs

streamlit run app/streamlit_app.py
uvicorn api.main:app --port 8000

python -m pytest tests -q                    # everything (about 2 min)
python -m pytest tests -q -m "not live"      # skip servers and browser (about 50 s)
python -m pytest tests -q --cov=src --cov=api
```
