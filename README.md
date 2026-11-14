# Diabetes Risk Explorer

An end-to-end machine learning project: from a raw, partly synthetic diabetes dataset to a calibrated risk-estimation model, a Streamlit dashboard and a tested, optional FastAPI backend.

> **Medical disclaimer.** This is an **educational project**. It is **not a medical device and not a diagnostic system**. The percentage it shows is a statistical estimate learned from one public dataset, not a diagnosis, and it cannot tell anyone whether they have or will develop diabetes. The model was never clinically validated. Do not use it to make health decisions. Anyone concerned about their health should talk to a qualified healthcare professional; diabetes is diagnosed with laboratory tests, not with this tool.

## What it does

A user enters eight routine inputs (gender, age, hypertension, heart disease, smoking history, BMI, HbA1c and blood glucose). The app returns:

- an estimated probability, shown as a range-safe value (for example `<0.1%` or `>99.9%`, never a false `0%` or `100%`)
- a risk band: low, moderate, high or very high
- the predicted class against a screening threshold chosen to catch about 90% of positive cases
- warnings when an input is outside the range the model was trained on
- reference ranges for each input, with plain-language limits of the estimate

Other pages cover the project story, model performance (confusion matrix, ROC, calibration, subgroups, explainability) and a data explorer.

## Results at a glance

Evaluated once on a held-out, original-only test set (14,420 rows, 1,272 positives) that was never used for tuning, feature selection or threshold choice.

| Metric | Test set | 95% CI |
|---|---:|---|
| Recall (sensitivity) | 0.914 | 0.898 to 0.928 |
| Specificity | 0.951 | 0.947 to 0.954 |
| Precision | 0.642 | 0.621 to 0.663 |
| F1 | 0.754 | 0.738 to 0.770 |
| ROC-AUC | 0.988 | 0.986 to 0.989 |
| PR-AUC | 0.925 | 0.916 to 0.935 |
| Brier score | 0.0186 | 0.0169 to 0.0205 |

At the chosen threshold the model found 1,162 of 1,272 positives and raised 649 false alarms among 13,148 negatives. Overall accuracy is 0.947, but because only 8.8% of the original data are positive, accuracy alone says little; that is why the model was selected on PR-AUC and calibration, not accuracy. These numbers describe this dataset only. They are not clinical accuracy.

## Dataset

`data/raw/diabetes_dataset.csv` has 125,234 rows: 96,146 original records and 29,088 synthetic ones flagged by `is_synthetic`. Every synthetic row is a positive case, so `is_synthetic` is a label leak and is **never used as an input**. Original prevalence is 8.8%; the pooled file shows 30%, which is not realistic. See [`docs/FINAL_REPORT.md`](docs/FINAL_REPORT.md) for the full account.

> **Before you make the repository public:** the dataset's licence and origin are not documented in this project. Check that you are allowed to redistribute it. If not, remove `data/` from the repository (the deployed app needs `data/processed/diabetes_clean.csv` for the explorer page, so keep that one only if you may share it).

## Method in brief

1. **EDA and cleaning.** Dropped 18 `Other` gender rows (too few to model or evaluate) and 2,084 duplicate synthetic rows. Result: 123,132 rows.
2. **Leak-free splitting.** Stratified 70/15/15 split of original rows only; synthetic rows form a separate training pool. Zero identical rows across splits.
3. **Models.** Logistic regression, decision tree, random forest, gradient boosting and histogram gradient boosting, each trained on original-only and on original-plus-synthetic data (20 runs).
4. **Tuning.** Randomised search with 5-fold stratified cross-validation, choosing by PR-AUC after calibration.
5. **Selected model.** Random forest trained on original plus synthetic rows, isotonic calibration fitted on out-of-fold predictions for original rows, threshold fixed on validation data at the largest value giving recall of at least 0.90.
6. **Evaluation.** One pass over the test set, with bootstrap confidence intervals, calibration, error analysis, age and gender subgroups, permutation importance and SHAP.

## Quick start

Requires **Python 3.12 or newer** (`numpy 2.5` and `scipy 1.18` need it; the model was built with 3.13).

```bash
git clone https://github.com/<your-username>/diabetes-risk-explorer.git
cd diabetes-risk-explorer
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_app.py --check          # verifies the environment and the model
python run_app.py                  # opens the app on http://localhost:8501
```

You can also run `streamlit run app/streamlit_app.py` directly.

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for how the pieces fit together.

## Project layout

```
app/            Streamlit app (streamlit_app.py, ui.py, views/)
api/            Optional FastAPI backend (local use only) and its middleware
src/            Shared code (preprocessing, features, inference) and phase1..phase7 scripts
models/final/   Deployed model + model_card.json (SHA-256 checked on load)
models/         best_model.joblib (training-time object used by a parity test)
notebooks/      Seven teaching notebooks (EDA to final prediction demo); see notebooks/README.md
data/           raw/ (place the original CSV here; see data/raw/README.md) and processed/ (clean data and fixed splits)
reports/        Reports, metrics, figures for every phase
docs/           FINAL_REPORT.md, ARCHITECTURE.md, DEPLOYMENT.md, API.md, openapi.json
tests/          272 automated tests
```

## Run the tests

```bash
pip install -r requirements-dev.txt
python -m playwright install chromium     # only for the browser tests
python -m pytest tests -q                 # all 272 tests, about 2 minutes
python -m pytest tests -q -m "not live"   # skip real servers and browser (about 50 seconds)
```

The suite covers input validation, edge cases, preprocessing and prediction consistency, the saved-model checksum, API behaviour, security checks, the Streamlit pages, and live servers driven by a headless browser. See [`reports/phase9_testing_report.md`](reports/phase9_testing_report.md).

## Jupyter notebooks

Seven educational notebooks in [`notebooks/`](notebooks/README.md) explain each stage: exploration, preprocessing, splitting and leakage prevention, model training, tuning, evaluation with SHAP, and a final prediction demo. They reuse the project's `src/` modules, check their results against the saved reports, and never modify the model or data.

```bash
pip install -r requirements-notebooks.txt
jupyter lab                       # open notebooks/01_data_exploration.ipynb; run 01 to 07 in order
```

Notebooks 1 and 2 need the raw CSV in `data/raw/`; the rest do not. Setup and run times: [`notebooks/README.md`](notebooks/README.md).

## Optional API (local only)

```bash
pip install -r requirements-api.txt
python run_app.py --api            # API docs at http://localhost:8000/docs
```

The API has input validation, a 64 KiB body limit and safe response headers, but **no authentication and no rate limiting**. It binds to `127.0.0.1` only. **Do not deploy it publicly** until you add both. Streamlit Community Cloud runs only the app, which calls the model directly and does not need the API. Details: [`docs/API.md`](docs/API.md).

## Deploy

Step-by-step instructions for GitHub and Streamlit Community Cloud, plus a list of errors you may hit and their fixes, are in [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md). Key points: main file `app/streamlit_app.py`, Python 3.12 or 3.13, no secrets required.

## Reproduce the pipeline

Each phase script reads the previous phase's outputs and writes its own. Run from the project root:

```bash
pip install -r requirements-dev.txt
python src/phase1_eda.py
python src/phase2_cleaning.py
python src/phase3_split.py
python src/phase4_train.py      # a few minutes
python src/phase5_tune.py       # about 15 minutes
python src/phase6_evaluate.py   # touches the test set exactly once
python src/phase7_export.py     # writes models/final/
```

Re-running regenerates the model file and its checksum. Results may differ slightly if library versions differ from `requirements.txt`; do not mix a model with a different scikit-learn release, because the app will warn or refuse to load it.

## Known limitations

- Trained on one public, partly synthetic dataset with imputation artefacts (23,714 BMI values equal 27.32). Results may not transfer to any real population.
- Glucose appears to be non-fasting, which limits what the glucose input can mean clinically.
- Predicted probabilities underestimate observed risk by about 2 to 5 points in the 5% to 40% range.
- Wider uncertainty in small subgroups, for example children (11 positives in the test set). Recall varies by age band (0.83 to 0.94 for bands with enough positives).
- Inputs outside the training range (age above 80, HbA1c outside 3.5 to 9.0, glucose outside 80 to 300) are accepted within hard limits but flagged as unreliable.
- No clinical validation, no prospective testing, no fairness audit beyond age and gender.

## Licence

The code in this repository is released under the [MIT License](LICENSE).
This is an educational project and not a medical device. The dataset is not
covered by this licence; see data/raw/README.md for its source and terms.
