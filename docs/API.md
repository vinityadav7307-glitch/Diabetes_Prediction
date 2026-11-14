# Diabetes Risk Prediction API

> **Educational risk-prediction tool. Not a medical diagnostic system and not clinically
> validated.** Probabilities are calibrated to one partly synthetic dataset (about 8.8%
> diabetes prevalence among original records) and may not reflect any real population.

The API is a thin, optional wrapper over `src/inference.py`. The Streamlit app can import
that module directly; run the API only if another client needs HTTP access.

## Run

```bash
pip install fastapi uvicorn          # plus the project's ML dependencies
python src/phase7_export.py          # creates models/final/ (once, after Phase 5/6)
uvicorn api.main:app --port 8000     # run from the project root
```

- Interactive docs: http://127.0.0.1:8000/docs
- OpenAPI schema: `/openapi.json` (a copy is in `docs/openapi.json`;
  regenerate with `python api/export_openapi.py`)
- Custom model location: set `DIABETES_MODEL_DIR` to a folder containing
  `diabetes_risk_model.joblib` and `model_card.json`.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness and model status. `503` if the model failed to load. |
| GET | `/model-info` | Model card: input schema, decision threshold, validation and test metrics, limitations. |
| POST | `/predict` | Risk estimate for one patient. |
| POST | `/predict/batch` | Risk estimates for 1 to 100 patients (all-or-nothing validation). |

## Input fields (all required, no extra fields allowed)

| Field | Type | Allowed values |
|---|---|---|
| `gender` | string | `Female`, `Male` |
| `age` | number | 0 to 120 (years) |
| `hypertension` | integer | `0` or `1` |
| `heart_disease` | integer | `0` or `1` |
| `smoking_history` | string | `No Info`, `current`, `ever`, `former`, `never`, `not current` |
| `bmi` | number | 10 to 100 |
| `HbA1c_level` | number | 3 to 15 (%) |
| `blood_glucose_level` | number | 50 to 600 (mg/dL) |

Values inside these limits but outside the range seen in training (for example HbA1c above
9.0 or glucose above 300) are accepted and return a `warnings` entry, because the estimate
is then an extrapolation. The `/model-info` response lists the training ranges.

## Example

```bash
curl -s -X POST http://127.0.0.1:8000/predict -H 'content-type: application/json' -d '{
  "gender": "Male", "age": 62, "hypertension": 1, "heart_disease": 0,
  "smoking_history": "former", "bmi": 32.8, "HbA1c_level": 6.8, "blood_glucose_level": 200}'
```

```json
{
  "risk_probability": 1.0,
  "risk_percent": 100.0,
  "risk_display": ">99.9%",
  "risk_level": "very_high",
  "above_threshold": true,
  "decision_threshold": 0.11293634496919917,
  "interpretation": "Estimated risk is very high relative to this dataset and above the screening threshold. This is not a diagnosis; confirmatory testing and clinical evaluation are needed.",
  "warnings": [],
  "model_version": "1.0.0",
  "disclaimer": "Educational risk-prediction tool only; ..."
}
```

Response fields:

- `risk_probability`: calibrated probability from 0 to 1. Use `risk_display` for anything
  shown to people; it never prints 0% or 100%.
- `above_threshold`: `risk_probability >= decision_threshold`. The threshold was chosen on
  validation data in Phase 5 as the largest value giving at least 90% recall.
- `risk_level`: `low` (below 5%), `moderate` (5% up to the threshold), `high` (threshold up
  to 50%), `very_high` (50% and above). The bands are presentation aids, not clinical
  categories.

Batch request body: `{"patients": [ {...}, {...} ]}`. Response:
`{"count": 2, "predictions": [ {...}, {...} ]}` in the same order.

## Errors

| Status | `error` | Meaning |
|---|---|---|
| 422 | `validation_error` | Missing, unknown, mistyped or out-of-limit fields. `details` lists every problem. |
| 404 / 405 | `http_error` | Unknown path or wrong method (same JSON shape as every other error). |
| 413 | `payload_too_large` | Body larger than 64 KiB, whether declared by `Content-Length` or streamed in chunks. |
| 503 | `model_unavailable` | The model file is missing, altered (checksum mismatch) or failed to load. |
| 500 | `internal_error` | Unexpected failure; details are logged server-side without patient data. |

```json
{
  "error": "validation_error",
  "message": "The request body is invalid.",
  "details": [
    {"field": "gender", "message": "Input should be 'Female' or 'Male'"},
    {"field": "age", "message": "Input should be greater than or equal to 0"},
    {"field": "patients[3].bmi", "message": "Input should be greater than or equal to 10"}
  ]
}
```

(`/docs` shows FastAPI's default 422 schema; the actual response body follows the format above.)

Every response (including errors) carries `Cache-Control: no-store`,
`X-Content-Type-Options: nosniff` and `Referrer-Policy: no-referrer`. No CORS headers are
sent, so browsers on other origins cannot call the API.

Numbers are parsed strictly: plain ASCII decimals such as `"6.5"` or `1e2` are accepted;
`"1_0"`, non-ASCII digits, booleans, `NaN` and `Infinity` are rejected with a 422.

## Configuration

| Variable | Effect |
|---|---|
| `DIABETES_MODEL_DIR` | Folder holding `diabetes_risk_model.joblib` and `model_card.json` (default `models/final`). |

## Python usage without HTTP

```python
import sys; sys.path.insert(0, "src")
from inference import get_predictor, InputValidationError

predictor = get_predictor()          # loads once and verifies the checksum
result = predictor.predict({"gender": "Female", "age": 54, "hypertension": 0,
                            "heart_disease": 0, "smoking_history": "never", "bmi": 30.2,
                            "HbA1c_level": 5.8, "blood_glucose_level": 120})
print(result["risk_display"], result["risk_level"])
```

`InputValidationError.errors` carries the same `{field, message}` list as the API.

## Design notes

- **Identical preprocessing.** The exported object bundles the fitted preprocessing
  pipeline, classifier, calibrator and threshold. Inference builds a DataFrame with the
  training column names and calls the same `predict_risk` used in training. On 14,420
  validation rows the exported model reproduces the training-time probabilities exactly.
- **Integrity.** `model_card.json` stores the SHA-256 of the model file; loading refuses a
  mismatch, because joblib files are pickles and can run code.
- **Versions.** Load with the same scikit-learn version recorded in the model card
  (`library_versions`), otherwise a warning is raised and loading may fail.
- **Privacy and security.** Patient inputs are not logged. There is no authentication or rate
  limiting (Phase 9 added a 64 KiB body limit and security headers, nothing more), so do not expose the service publicly as is.
