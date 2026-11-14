# Notebooks

Seven teaching notebooks that walk through the project step by step. They are **educational and read-only**: they reuse the
project's modules in `src/`, recompute results in memory, and **assert that they match the saved results** from the phase
scripts. They never write to `data/`, `models/` or `reports/`, never retrain the deployed model, and never use
`is_synthetic` as a model input.

> **Educational project.** The model is not a medical device or diagnostic tool and has not been clinically validated.

## Execution order

| # | Notebook | What it covers | Needs raw CSV? | Approx. time |
|---|---|---|---|---|
| 1 | `01_data_exploration.ipynb` | Data quality, original vs synthetic rows, target, correlations, EDA findings | yes | 1 min |
| 2 | `02_data_preprocessing.ipynb` | Cleaning, duplicates, outliers, encoding, train-only preprocessing | yes | 1 min |
| 3 | `03_feature_engineering_and_splitting.ipynb` | Feature selection, engineered features, stratified split, leakage checks | no | 1 min |
| 4 | `04_model_training.ipynb` | Baseline, random forest, 20-run model comparison, model selection | no | 2 min |
| 5 | `05_hyperparameter_tuning.ipynb` | Search design, cross-validation, calibration, threshold selection | no | 1 min |
| 6 | `06_model_evaluation_and_explainability.ipynb` | Test metrics, curves, calibration, subgroups, SHAP, limitations | no | 1 min |
| 7 | `07_final_prediction_demo.ipynb` | Load the saved model with Joblib and make predictions | no | < 1 min |

Run them in order, each from top to bottom. Total about 3 to 4 minutes on a laptop.

## Setup

From the project root (Python 3.12 or 3.13):

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-notebooks.txt
jupyter lab                          # then open notebooks/01_data_exploration.ipynb
```

Pick the **Python 3** kernel. Paths are found automatically (the first cell looks for the folder containing
`src/inference.py`), so the notebooks work whether you start Jupyter from the project root or from `notebooks/`.

## The raw dataset

Notebooks 1 and 2 read `data/raw/diabetes_dataset.csv`. That file is not redistributed with the project (see
`data/raw/README.md`). If it is missing, those two notebooks stop with instructions; their saved outputs can still be read.
Notebooks 3 to 7 use only the processed splits, saved reports and saved model that ship with the project.

## Notes

* The saved outputs in the `.ipynb` files were produced by running them top to bottom in a clean environment.
* Notebook 5 does **not** repeat the 15-minute hyperparameter search; it shows the design, the saved search results, and
  re-derives the calibration and threshold from the saved final model.
* Notebook 6 uses the project's single test-set evaluation; the numbers are re-displayed and checked, not tuned on.
