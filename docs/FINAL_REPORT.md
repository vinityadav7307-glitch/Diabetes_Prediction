# Diabetes Risk Explorer: Final Project Report

**Medical disclaimer.** This is an educational machine learning project. It is not a medical device and not a diagnostic system. Its output is a statistical risk estimate learned from one public, partly synthetic dataset. It is not a diagnosis, has not been clinically validated, and must not be used to make health decisions. Diabetes is diagnosed by laboratory testing and a clinician.

## 1. Objective

Build an end-to-end, reproducible system that estimates diabetes risk from eight routine inputs, evaluate it honestly, and deliver it as a tested Streamlit application with an optional API. Priorities: no data leakage, evaluation on realistic (original-only) data, calibrated probabilities, model selection beyond accuracy, subgroup checks, and clear statements of what the tool cannot do.

## 2. Dataset

| Property | Value |
|---|---|
| File | `data/raw/diabetes_dataset.csv` |
| Rows | 125,234 (96,146 original, 29,088 synthetic) |
| Inputs | gender, age, hypertension, heart_disease, smoking_history, bmi, HbA1c_level, blood_glucose_level |
| Target | `diabetes` (0 or 1) |
| Flag | `is_synthetic` (not an input) |
| Missing values | None |

Three findings shaped everything that followed:

1. **`is_synthetic` is label leakage.** All 29,088 synthetic rows are positive. A model given this flag would score well without learning anything about patients. It is excluded from every model input.
2. **Pooled prevalence is misleading.** The whole file is 30.0% positive, but the original rows are 8.8% positive (8,482 of 96,146). Evaluation therefore uses original rows only.
3. **The synthetic rows are a different population.** Their mean age is 61 vs 42, mean HbA1c 6.9 vs 5.5 and mean glucose 194 vs 138 (original). Mixing them into the test set would inflate every metric.

## 3. Exploratory data analysis (Phase 1)

- **Duplicates:** 1,049 exact duplicate rows, all synthetic; 1,753 rows identical on every feature but differing in `is_synthetic`.
- **Data-quality flags:** 910 ages under 1 year (valid infants), 25,227 BMI values equal to 27.32 (almost certainly an imputed median), 7,319 HbA1c below 4, `smoking_history = No Info` for 34.2% of original rows (17.3% of synthetic).
- **Correlation with the target (original rows):** glucose 0.42, HbA1c 0.41, age 0.27, BMI 0.22, hypertension 0.20, heart disease 0.17.
- **Prevalence among original rows:** 7.2% without hypertension vs 28.0% with; 7.8% without heart disease vs 32.3% with; female 7.9%, male 10.1%.
- **Smoking history:** former smokers 17.1%, ever 11.8%, not current 10.8%, current 10.3%, never 9.7%, No Info 4.4%. The low `No Info` rate shows that the category carries information about how the data were collected and should not be read as "non-smoker".
- **Separability:** the textbook rule "HbA1c at least 6.5 or glucose at least 126" captures all 8,482 positives but also flags 65,300 negatives, so this dataset's labels are not defined by that rule and the problem is not trivially deterministic.

Figures are in `reports/figures/`; the full text is `reports/phase1_eda_report.txt`.

## 4. Cleaning and preprocessing (Phases 2 and 3)

**Cleaning** (`src/phase2_cleaning.py`): trimmed whitespace; dropped the 18 rows with gender `Other` (all negative, too few to model or evaluate); dropped 2,084 duplicate rows (all synthetic; originals kept first); confirmed binary and range checks. Unusual but plausible values (infants, very low or very high BMI, imputed BMI, `No Info`) were flagged and kept. Result: **123,132 rows** (96,128 original, 27,004 synthetic).

**Splitting** (`src/phase3_split.py`): duplicates were removed before splitting. Original rows were split with stratification into train / validation / test:

| Set | Rows | Positives | Prevalence |
|---|---:|---:|---:|
| original_train | 67,288 | 5,938 | 8.82% |
| original_val | 14,420 | 1,272 | 8.82% |
| original_test | 14,420 | 1,272 | 8.82% |
| synthetic_pool | 27,004 | 27,004 | 100% (training only) |

Leakage checks found zero identical rows shared between any two sets, and zero synthetic rows in validation or test.

**Feature pipeline** (`src/features.py`): one-hot encoding for gender and smoking history, numeric inputs passed through. Standard scaling and engineered features (HbA1c at least 6.5, glucose at least 200, BMI category, imputed-BMI flag) were built and compared, but the final model uses the 8 base inputs because engineered features changed PR-AUC by less than 0.003 for every tree model (and slightly lowered it for the augmented random forest). All preprocessing is fitted on training data only. The same fitted pipeline object is used for training and inference.

## 5. Model training (Phase 4)

Five model families (logistic regression, decision tree, random forest, gradient boosting, histogram gradient boosting) were each trained in two variants, original-only and original plus synthetic pool, each with base and engineered features: 20 runs, all scored on the original-only validation set at a 0.5 threshold.

Best validation PR-AUC at 0.5: random forest on augmented data (0.910), then histogram gradient boosting on augmented data (0.892), then gradient boosting on original data (0.887). The effect of synthetic rows was consistent: **recall rose 12 to 18 points and precision fell 25 to 41 points** at a fixed threshold, because the augmented training set is 35% positive instead of 9%. That shift is a calibration problem, not a quality gain, and it is why Phase 5 recalibrates on original rows.

## 6. Tuning, calibration and threshold (Phase 5)

Four candidates (random forest and histogram gradient boosting, each original-only and augmented) were tuned with randomised search and 5-fold stratified cross-validation (10 to 20 candidates each). Probabilities were calibrated on out-of-fold predictions for original training rows only. The operating threshold was chosen on validation data only: the largest threshold with validation recall of at least 0.90. The test set was not touched.

| Candidate | CV PR-AUC | Val PR-AUC | Val Brier (calibrated) | Val precision at recall 0.90 |
|---|---:|---:|---:|---:|
| HistGB, original | 0.887 | 0.887 | 0.0231 | 0.501 |
| HistGB, augmented | 0.907 | 0.901 | 0.0215 | 0.529 |
| RandomForest, original | 0.880 | 0.881 | 0.0235 | 0.488 |
| **RandomForest, augmented** | **0.930** | **0.922** | **0.0186** | **0.653** |

**Selected:** random forest on augmented data (187 trees, `min_samples_leaf=2`, all features per split), isotonic calibration, threshold 0.1129. Selection used PR-AUC after calibration, with recall, ROC-AUC and Brier score as supporting evidence, not accuracy.

## 7. Evaluation on the untouched test set (Phase 6)

14,420 rows, 1,272 positives. Validation values fell inside the test confidence intervals for every metric, so there is no sign of overfitting to validation.

| Metric | Validation | Test | Test 95% CI |
|---|---:|---:|---|
| Accuracy | 0.949 | 0.947 | 0.944 to 0.951 |
| Precision | 0.653 | 0.642 | 0.621 to 0.663 |
| Recall | 0.907 | 0.914 | 0.898 to 0.928 |
| Specificity | 0.953 | 0.951 | 0.947 to 0.954 |
| F1 | 0.760 | 0.754 | 0.738 to 0.770 |
| ROC-AUC | 0.986 | 0.988 | 0.986 to 0.989 |
| PR-AUC | 0.922 | 0.925 | 0.916 to 0.935 |
| Brier | 0.0186 | 0.0186 | 0.0169 to 0.0205 |

**Confusion matrix (test):** TP 1,162, FN 110, FP 649, TN 12,499.

**Calibration.** Mean predicted risk is 0.084 against an observed 0.088. Predictions are accurate at the extremes but underestimate observed risk by about 2 to 5 points in the 5% to 40% range (for example, bin 0.05 to 0.10: predicted 0.065, observed 0.098). The app says estimates are approximate.

**Error analysis.**
- The 110 false negatives are mostly patients with HbA1c below 6.5 (74% of them) and glucose below 200 (95%); they look like typical negatives on the inputs available.
- By HbA1c band, recall is 0.963 at 6.5 or above, 0.833 at 5.7 to 6.4, and there are no positives below 5.7.
- False positives skew older (median age 64 vs 39 for true negatives) with more hypertension and heart disease.

**Subgroups.** Recall by gender: female 0.909, male 0.918 (gap 0.009). By age band with at least 30 positives: 0.829 (18 to 30) to 0.940 (60 to 75), a gap of 0.112. Ages 0 to 18 have only 11 positives (recall 0.727, wide interval) and cannot support firm conclusions.

**Explainability.** Permutation importance (PR-AUC drop): HbA1c 0.563, glucose 0.476, age 0.108, BMI 0.077, smoking 0.033, hypertension 0.017, gender 0.014, heart disease 0.009. SHAP summary, bar and three waterfall plots are in `reports/figures/phase6/`. These explain what the model uses, not causes.

## 8. Serialization and backend (Phase 7)

- `models/final/diabetes_risk_model.joblib` bundles the fitted pipeline, classifier, calibrator and threshold; `model_card.json` records metadata, metrics, input limits and a SHA-256 of the model file. Loading verifies the checksum before unpickling and warns on scikit-learn version drift.
- `src/inference.py` is the single source of validation and prediction logic. On 14,420 validation rows the exported model reproduces training-time probabilities exactly (maximum difference 0.0). Median latency is 15 ms per prediction.
- Validation rules: gender Female or Male; smoking history from six known categories; age 0 to 120; BMI 10 to 100; HbA1c 3 to 15; glucose 50 to 600. Values outside the training range but inside these limits are scored with a warning.
- Optional FastAPI wrapper with `/health`, `/model-info`, `/predict` and `/predict/batch` (maximum 100 patients).

## 9. Application (Phase 8)

A Streamlit app with six pages: Home, Project, Check risk (form with example patients, estimate, class, band, warnings, reference ranges), Model performance, Data explorer and About. It calls the inference module directly, stores nothing, has no free-text fields, and shows the disclaimer beside every estimate. Probabilities display as `<0.1%` or `>99.9%` rather than a false 0% or 100%. The layout was checked at phone and desktop widths and in dark mode.

## 10. Testing and validation (Phase 9)

**272 tests, all passing**, including 21 that run real uvicorn and Streamlit servers and a headless Chromium browser. Coverage of deployed code: `api/main.py` 98%, `api/middleware.py` 100%, `src/inference.py` 88%.

| Area | Result |
|---|---|
| Integration | Module, API and app UI return identical estimates for 7 inputs spanning all risk bands; a live browser matches the API |
| Inputs and edge cases | Boundaries, 32 corner combinations, strict number parsing, hostile strings, fuzzing, batches up to 5,000 rows |
| Model loading | Checksum verified before unpickling; tampered, corrupt, missing and wrong-object files handled; API reports 503 and stays up |
| Prediction consistency | Raw-dict scoring reproduces the model card's test confusion matrix and AUCs exactly; identical across fresh processes, batch order, threads and 80 concurrent requests |
| Preprocessing consistency | A pipeline refit from source matches the exported one column for column |
| Security | Body limit (413), security headers, uniform errors, generic 500s with no leakage, no patient values in logs, escaped HTML, no secrets or dangerous calls in deployed code |

Nine defects were found and fixed (loose number parsing, an overflow crash, no size limit, inconsistent 404/405 errors, missing headers, oversize error echo, stale estimate after loading an example, a chunked-upload status bug, and a launcher check that passed in the wrong directory). Details: `reports/phase9_testing_report.md`.

## 11. Deployment and documentation (Phase 10)

- **Repository preparation.** Added `.gitignore`, `.gitattributes` (model files treated as binary so line-ending conversion cannot break the checksum), split requirements (`requirements.txt` for the app, `requirements-api.txt`, `requirements-dev.txt`), a secrets template, a README and a deployment guide.
- **Size.** 101 tracked files, 40.75 MiB packed, largest file 19.5 MB. Git LFS is not needed. The regenerable Phase 4 and 5 model folders (about 73 MB) are excluded.
- **Dependency check.** `requirements.txt` installs into an empty virtual environment with no conflicts. `numpy 2.5` and `scipy 1.18` need **Python 3.12 or newer**; the deployment must select 3.12 or 3.13.
- **Fresh-clone check.** From a clone in a new directory with only that clean environment: preflight passes, the model loads with checksum verified, all six pages render at 390 px and 1280 px without errors, an estimate is produced, and memory use is about 470 MB.
- **Paths.** No absolute paths in code or configuration; every path derives from `__file__`.
- **Secrets.** None required; documented safe handling.
- **Streamlit Community Cloud.** Configuration and step-by-step instructions are ready (`docs/DEPLOYMENT.md`). **Deployment itself has not been performed or verified**, because it needs the owner's GitHub and Streamlit accounts.
- **API exposure.** The API is not part of the deployment. It has no authentication or rate limiting and binds to `127.0.0.1` only.

## 12. Limitations

1. One public dataset, partly synthetic, with imputation artefacts. Performance may not transfer to any real population.
2. Glucose appears to be non-fasting, which limits its clinical meaning.
3. About 27% of the training rows are synthetic and all positive. Calibration on original rows corrects the prevalence shift, but residual calibration error of 2 to 5 points remains in the 5% to 40% range.
4. Precision is 0.64 at the chosen threshold: about one in three flagged people is a false alarm. This follows from choosing high recall.
5. Small subgroups (children) have wide uncertainty; age bands differ in recall by 11 points; no analysis beyond age and gender.
6. No clinical validation, prospective study or external dataset.
7. Inputs are limited to eight; many real risk factors (family history, ethnicity, waist circumference, medication) are absent.
8. The API lacks authentication and rate limiting. Not deployed on Streamlit Community Cloud as part of this work.
9. Pinned library versions on Python 3.13; other combinations are untested, and the model must be re-exported if scikit-learn changes.
10. The dataset's licence is not documented here; confirm redistribution rights before making the repository public.

## 13. Possible future work

Evaluate on an external dataset, add a fairness audit across more groups, recompute calibration with a dedicated hold-out for the 5% to 40% range, add authentication and rate limiting before any public API, and consult clinicians on thresholds and wording.

## 14. Index of artefacts

| Topic | Location |
|---|---|
| Application | `app/` |
| Inference module | `src/inference.py` |
| API | `api/`, `docs/API.md`, `docs/openapi.json` |
| Model and card | `models/final/` |
| Phase reports | `reports/phase1_*` to `reports/phase9_testing_report.md` |
| Figures | `reports/figures/`, `reports/figures/phase6/` |
| Tests | `tests/` |
| Deployment | `docs/DEPLOYMENT.md`, `README.md` |
