# Phase 6: evaluation on the untouched original-only test set

> Educational risk-prediction project. These results do not establish diagnostic accuracy or clinical validity.

Model: `RandomForest__augmented` | operating threshold 0.1129 (chosen on validation in Phase 5) | test rows 14,420, positives 1,272

## Validation vs test

| metric | validation | test | test_ci_low | test_ci_high | test_minus_val | val_inside_test_CI |
|---|---|---|---|---|---|---|
| accuracy | 0.949 | 0.947 | 0.944 | 0.951 | -0.002 | True |
| precision | 0.653 | 0.642 | 0.621 | 0.663 | -0.012 | True |
| recall | 0.907 | 0.914 | 0.898 | 0.928 | 0.006 | True |
| specificity | 0.953 | 0.951 | 0.947 | 0.954 | -0.003 | True |
| f1 | 0.760 | 0.754 | 0.738 | 0.770 | -0.006 | True |
| roc_auc | 0.986 | 0.988 | 0.986 | 0.989 | 0.002 | True |
| pr_auc | 0.922 | 0.925 | 0.916 | 0.935 | 0.003 | True |
| brier | 0.019 | 0.019 | 0.017 | 0.020 | 0.000 | True |
| ece | 0.004 | 0.004 | nan | nan | 0.000 |  |
| tp | 1154.000 | 1162.000 | nan | nan | 8.000 |  |
| fn | 118.000 | 110.000 | nan | nan | -8.000 |  |
| fp | 612.000 | 649.000 | nan | nan | 37.000 |  |
| tn | 12536.000 | 12499.000 | nan | nan | -37.000 |  |

Bootstrap 95% CIs use 500 resamples of the test set.

## Calibration (test, fixed risk bins)

| bin | n | mean_predicted | observed_rate | positives |
|---|---|---|---|---|
| [0.0, 0.01) | 10465 | 0.001 | 0.001 | 7 |
| [0.01, 0.05) | 1620 | 0.027 | 0.033 | 53 |
| [0.05, 0.1) | 419 | 0.065 | 0.098 | 41 |
| [0.1, 0.2) | 571 | 0.126 | 0.147 | 84 |
| [0.2, 0.4) | 305 | 0.285 | 0.331 | 101 |
| [0.4, 0.6) | 71 | 0.533 | 0.549 | 39 |
| [0.6, 0.8) | 88 | 0.710 | 0.795 | 70 |
| [0.8, 1.0) | 881 | 0.995 | 0.995 | 877 |

Calibration-in-the-large: mean predicted 0.0842 vs observed 0.0882.

## Error analysis (test)

| group | n | median_age | median_bmi | median_HbA1c | median_glucose | pct_HbA1c_ge_6.5 | pct_glucose_ge_200 | pct_hypertension | pct_heart_disease | pct_male | median_risk |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TP | 1162.000 | 63.000 | 30.760 | 6.800 | 160.000 | 65.230 | 49.140 | 25.390 | 15.490 | 49.050 | 1.000 |
| FN | 110.000 | 58.000 | 27.320 | 6.100 | 145.000 | 26.360 | 5.450 | 11.820 | 3.640 | 46.360 | 0.050 |
| FP | 649.000 | 64.000 | 31.280 | 6.100 | 155.000 | 26.960 | 11.860 | 24.810 | 15.560 | 47.300 | 0.150 |
| TN | 12499.000 | 39.000 | 27.320 | 5.700 | 140.000 | 16.350 | 7.230 | 4.830 | 2.320 | 40.590 | 0.000 |

### Recall by HbA1c band

| HbA1c_band | n | positives | recall | fn | fp |
|---|---|---|---|---|---|
| <5.7 | 5485.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 5.7-6.4 | 5930.000 | 485.000 | 0.833 | 81.000 | 474.000 |
| >=6.5 | 3005.000 | 787.000 | 0.963 | 29.000 | 175.000 |

## Subgroups (test)

| dimension | group | n | positives | prevalence | recall | specificity | precision | roc_auc | mean_predicted | observed_rate | fn | fp | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| age | 0-18 | 2594 | 11 | 0.004 | 0.727 | 1.000 | 1.000 | 0.997 | 0.004 | 0.004 | 3 | 0 | few positives (<30): wide uncertainty |
| age | 18-30 | 2199 | 35 | 0.016 | 0.829 | 0.996 | 0.763 | 0.984 | 0.016 | 0.016 | 6 | 9 |  |
| age | 30-45 | 2812 | 123 | 0.044 | 0.854 | 0.980 | 0.656 | 0.984 | 0.040 | 0.044 | 18 | 55 |  |
| age | 45-60 | 3407 | 387 | 0.114 | 0.907 | 0.931 | 0.628 | 0.981 | 0.109 | 0.114 | 36 | 208 |  |
| age | 60-75 | 2256 | 486 | 0.215 | 0.940 | 0.863 | 0.653 | 0.978 | 0.204 | 0.215 | 29 | 243 |  |
| age | 75-80 | 1152 | 230 | 0.200 | 0.922 | 0.855 | 0.613 | 0.974 | 0.194 | 0.200 | 18 | 134 |  |
| gender | Female | 8419 | 651 | 0.077 | 0.909 | 0.956 | 0.634 | 0.989 | 0.075 | 0.077 | 59 | 342 |  |
| gender | Male | 6001 | 621 | 0.103 | 0.918 | 0.943 | 0.650 | 0.986 | 0.098 | 0.103 | 51 | 307 |  |

Recall gap across age bands with >=30 positives: 0.112; between genders: 0.009.

## Feature importance

| feature | pr_auc_drop_mean | pr_auc_drop_std | impurity_importance |
|---|---|---|---|
| HbA1c_level | 0.563 | 0.005 | 0.464 |
| blood_glucose_level | 0.476 | 0.003 | 0.315 |
| age | 0.108 | 0.002 | 0.090 |
| bmi | 0.077 | 0.004 | 0.085 |
| smoking_history | 0.033 | 0.002 | 0.025 |
| hypertension | 0.017 | 0.001 | 0.007 |
| gender | 0.014 | 0.001 | 0.009 |
| heart_disease | 0.009 | 0.001 | 0.005 |

SHAP: ok (1000 rows; values are in raw Random Forest score units, before calibration)

## Limitations

- Threshold was selected on validation data, so validation recall is slightly optimistic; test recall is the unbiased estimate for this dataset.
- Data are a single, partly synthetic dataset with imputation artifacts; results may not transfer to any real population.
- Glucose appears to be non-fasting, which limits the clinical meaning of the glucose features.
- Small subgroups (very young patients, few positives) have wide uncertainty.
- This is an educational risk-prediction tool, not a medical diagnostic system.