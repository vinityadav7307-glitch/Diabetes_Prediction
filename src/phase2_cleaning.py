"""Phase 2: Data cleaning and preprocessing.

Run from the project root:
    python src/phase2_cleaning.py

Input : data/raw/diabetes_dataset.csv
Output: data/processed/diabetes_clean.csv
        reports/phase2_cleaning_report.txt
        reports/phase2_cleaning_summary.json
"""
import io
import json
from pathlib import Path

import pandas as pd

from preprocessing import (BINARY_FEATURES, CATEGORICAL_FEATURES, FEATURES, FLAG,
                           NUMERIC_FEATURES, TARGET, build_preprocessor, get_xy)

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "diabetes_dataset.csv"
CLEAN_PATH = ROOT / "data" / "processed" / "diabetes_clean.csv"
REPORT_PATH = ROOT / "reports" / "phase2_cleaning_report.txt"
SUMMARY_PATH = ROOT / "reports" / "phase2_cleaning_summary.json"
CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)

buf = io.StringIO()
summary = {}


def log(*args):
    text = " ".join(str(a) for a in args)
    print(text)
    buf.write(text + "\n")


def counts(d):
    return {"rows": len(d), "original": int((d[FLAG] == 0).sum()),
            "synthetic": int((d[FLAG] == 1).sum()),
            "positives": int(d[TARGET].sum())}


df = pd.read_csv(RAW_PATH)
summary["raw"] = counts(df)
log("Raw:", summary["raw"])

# Step 1: standardize text (strip whitespace) and confirm no missing values --
for col in CATEGORICAL_FEATURES:
    df[col] = df[col].astype(str).str.strip()
assert df.isna().sum().sum() == 0, "Unexpected missing values"
log("\nStep 1: whitespace stripped in categorical columns; 0 missing values confirmed.")

# Step 2: remove gender 'Other' (18 rows, too few to model or evaluate) -----
other = df["gender"] == "Other"
summary["dropped_gender_other"] = counts(df[other])
log("\nStep 2: dropping gender == 'Other':", summary["dropped_gender_other"])
df = df[~other]

# Step 3: de-duplicate on features + target, preferring ORIGINAL rows --------
# Sorting by is_synthetic first means that when an original and a synthetic row
# are identical, the original is kept and the synthetic copy is removed.
df = df.sort_values(FLAG, kind="stable")
dup = df.duplicated(subset=FEATURES + [TARGET], keep="first")
summary["dropped_duplicates"] = counts(df[dup])
log("\nStep 3: dropping duplicates (features + target), originals kept first:",
    summary["dropped_duplicates"])
df = df[~dup].sort_index()

# Step 4: validate ranges (hard limits stop the run; soft flags are kept) ----
hard = {
    "age": (0, 120),
    "bmi": (10, 100),
    "HbA1c_level": (3, 15),
    "blood_glucose_level": (50, 600),
}
for col, (lo, hi) in hard.items():
    bad = int(((df[col] < lo) | (df[col] > hi)).sum())
    assert bad == 0, f"{col}: {bad} values outside [{lo}, {hi}]"
for col in BINARY_FEATURES + [TARGET, FLAG]:
    assert set(df[col].unique()) <= {0, 1}, f"{col} is not binary"
assert set(df["gender"].unique()) <= {"Female", "Male"}
log("\nStep 4: hard range and binary checks passed.")

soft = {
    "age < 1 year (valid infants, kept)": int((df.age < 1).sum()),
    "bmi < 12 (very low, kept)": int((df.bmi < 12).sum()),
    "bmi > 60 (very high, kept)": int((df.bmi > 60).sum()),
    "bmi == 27.32 (likely imputed, kept)": int((df.bmi.round(2) == 27.32).sum()),
    "smoking_history == 'No Info' (kept as its own category)": int((df.smoking_history == "No Info").sum()),
}
summary["soft_flags_kept"] = soft
for k, v in soft.items():
    log(f"   flag: {k}: {v}")

# Step 5: enforce dtypes and save --------------------------------------------
df = df.astype({"age": "float64", "bmi": "float64", "HbA1c_level": "float64",
                "blood_glucose_level": "int64", "hypertension": "int64",
                "heart_disease": "int64", TARGET: "int64", FLAG: "int64"})
df = df[FEATURES + [TARGET, FLAG]].reset_index(drop=True)
assert df.duplicated().sum() == 0
df.to_csv(CLEAN_PATH, index=False)
summary["clean"] = counts(df)
log("\nStep 5: saved", CLEAN_PATH)
log("Clean:", summary["clean"])
orig = df[df[FLAG] == 0]
log(f"Original-only prevalence after cleaning: {orig[TARGET].mean():.4f}")
log(f"Pooled prevalence after cleaning:        {df[TARGET].mean():.4f}")

# Step 6: smoke-test the preprocessing pipeline -----------------------------
# This fit uses a small sample only to prove the pipeline runs. It is NOT saved.
# The real fit happens on training data only (Phase 3/4).
sample = df.sample(5000, random_state=42)
X, y = get_xy(sample)
Xt = build_preprocessor(scale_numeric=True).fit_transform(X)
log("\nStep 6: pipeline smoke test (sample fit, not saved)")
log("   output shape:", Xt.shape)
log("   output columns:", list(Xt.columns))
assert FLAG not in Xt.columns and TARGET not in Xt.columns
assert Xt.isna().sum().sum() == 0

REPORT_PATH.write_text(buf.getvalue(), encoding="utf-8")
SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(f"\nSaved: {REPORT_PATH}\nSaved: {SUMMARY_PATH}")
