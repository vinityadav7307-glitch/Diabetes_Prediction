# Phase 4: validation results (original-only validation set, threshold 0.5)

## All 20 runs ranked by PR-AUC

| model | train_variant | features | roc_auc | pr_auc | recall | precision | specificity | f1 | brier | fn | fit_seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| RandomForest | augmented | base | 0.9838 | 0.9101 | 0.8546 | 0.7147 | 0.967 | 0.7784 | 0.0326 | 185 | 5.56 |
| RandomForest | augmented | engineered | 0.9829 | 0.9072 | 0.8491 | 0.7119 | 0.9668 | 0.7745 | 0.033 | 192 | 5.02 |
| HistGradientBoosting | augmented | engineered | 0.9797 | 0.8924 | 0.8184 | 0.7164 | 0.9687 | 0.764 | 0.0322 | 231 | 1.06 |
| HistGradientBoosting | augmented | base | 0.9797 | 0.892 | 0.8153 | 0.7172 | 0.9689 | 0.7631 | 0.0322 | 235 | 0.97 |
| GradientBoosting | original | engineered | 0.978 | 0.8868 | 0.6887 | 0.9821 | 0.9988 | 0.8096 | 0.023 | 396 | 6.78 |
| GradientBoosting | original | base | 0.9779 | 0.8866 | 0.6895 | 0.9843 | 0.9989 | 0.8109 | 0.023 | 395 | 5.6 |
| HistGradientBoosting | original | engineered | 0.9777 | 0.8845 | 0.6934 | 0.9703 | 0.9979 | 0.8088 | 0.0233 | 390 | 0.62 |
| HistGradientBoosting | original | base | 0.9777 | 0.884 | 0.6918 | 0.9778 | 0.9985 | 0.8103 | 0.0234 | 392 | 0.45 |
| GradientBoosting | augmented | engineered | 0.9767 | 0.8831 | 0.8255 | 0.6726 | 0.9611 | 0.7413 | 0.0368 | 222 | 9.22 |
| GradientBoosting | augmented | base | 0.9768 | 0.8831 | 0.8208 | 0.6692 | 0.9608 | 0.7373 | 0.0367 | 228 | 7.75 |
| RandomForest | original | engineered | 0.973 | 0.8768 | 0.6816 | 0.9977 | 0.9998 | 0.8099 | 0.0238 | 405 | 3.73 |
| RandomForest | original | base | 0.9714 | 0.8751 | 0.6832 | 0.9966 | 0.9998 | 0.8106 | 0.0239 | 403 | 3.83 |
| DecisionTree | original | base | 0.9665 | 0.8339 | 0.6785 | 1.0 | 1.0 | 0.8084 | 0.0243 | 409 | 0.13 |
| DecisionTree | original | engineered | 0.9665 | 0.8339 | 0.6785 | 1.0 | 1.0 | 0.8084 | 0.0243 | 409 | 0.2 |
| LogisticRegression | original | engineered | 0.9619 | 0.8287 | 0.6439 | 0.901 | 0.9932 | 0.751 | 0.0313 | 453 | 0.22 |
| DecisionTree | augmented | engineered | 0.9692 | 0.8256 | 0.8208 | 0.5908 | 0.945 | 0.6871 | 0.0434 | 228 | 0.24 |
| DecisionTree | augmented | base | 0.9692 | 0.8256 | 0.8208 | 0.5908 | 0.945 | 0.6871 | 0.0434 | 228 | 0.15 |
| LogisticRegression | augmented | engineered | 0.9616 | 0.8243 | 0.8176 | 0.5298 | 0.9298 | 0.643 | 0.0546 | 232 | 0.2 |
| LogisticRegression | original | base | 0.9584 | 0.819 | 0.636 | 0.868 | 0.9906 | 0.7341 | 0.0326 | 463 | 0.09 |
| LogisticRegression | augmented | base | 0.9586 | 0.8179 | 0.8192 | 0.5357 | 0.9313 | 0.6478 | 0.0561 | 230 | 0.12 |

## Effect of adding synthetic rows to training (augmented minus original)

| model | features | d_pr_auc | d_roc_auc | d_recall | d_precision | d_brier |
|---|---|---|---|---|---|---|
| DecisionTree | base | -0.0083 | 0.0026 | 0.1423 | -0.4092 | 0.0191 |
| DecisionTree | engineered | -0.0083 | 0.0026 | 0.1423 | -0.4092 | 0.0191 |
| GradientBoosting | base | -0.0035 | -0.0011 | 0.1313 | -0.3151 | 0.0136 |
| GradientBoosting | engineered | -0.0037 | -0.0013 | 0.1368 | -0.3094 | 0.0137 |
| HistGradientBoosting | base | 0.008 | 0.002 | 0.1234 | -0.2606 | 0.0088 |
| HistGradientBoosting | engineered | 0.0079 | 0.002 | 0.125 | -0.2538 | 0.0089 |
| LogisticRegression | base | -0.0011 | 0.0002 | 0.1832 | -0.3323 | 0.0235 |
| LogisticRegression | engineered | -0.0044 | -0.0003 | 0.1737 | -0.3712 | 0.0234 |
| RandomForest | base | 0.035 | 0.0124 | 0.1714 | -0.2819 | 0.0087 |
| RandomForest | engineered | 0.0304 | 0.0099 | 0.1675 | -0.2858 | 0.0092 |

## Effect of engineered features (engineered minus base)

| model | train_variant | d_pr_auc | d_roc_auc |
|---|---|---|---|
| DecisionTree | augmented | 0.0 | 0.0 |
| DecisionTree | original | 0.0 | 0.0 |
| GradientBoosting | augmented | 0.0 | -0.0001 |
| GradientBoosting | original | 0.0002 | 0.0001 |
| HistGradientBoosting | augmented | 0.0004 | 0.0 |
| HistGradientBoosting | original | 0.0006 | 0.0001 |
| LogisticRegression | augmented | 0.0064 | 0.003 |
| LogisticRegression | original | 0.0097 | 0.0035 |
| RandomForest | augmented | -0.0029 | -0.0009 |
| RandomForest | original | 0.0017 | 0.0016 |