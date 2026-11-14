# Raw dataset location

Place the original dataset here as:

```
data/raw/diabetes_dataset.csv
```

It must have 125,234 rows and these columns: `gender, age, hypertension, heart_disease, smoking_history, bmi, HbA1c_level, blood_glucose_level, diabetes, is_synthetic`.

**Why it may be missing from a shared copy of this project:** the dataset's source and redistribution terms are not recorded in this project, so it is left out of review packages. The raw file is only needed to re-run `src/phase1_eda.py`, `src/phase2_cleaning.py` and `src/phase3_split.py`. The app, the API, the saved model and all tests run from `data/processed/` and `models/` without it.

Expected checksum: not recorded. Check `reports/phase1_eda_report.txt` (125,234 rows, 96,146 original, 29,088 synthetic) to confirm you have the right file.
