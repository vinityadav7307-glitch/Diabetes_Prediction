"""Phase 1: Dataset understanding and EDA.

Run from the project root:
    python src/phase1_eda.py

Outputs:
    reports/phase1_eda_report.txt   (all printed findings)
    reports/figures/*.png           (EDA plots)
"""
from pathlib import Path
import io
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # no GUI needed; works on any machine
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "diabetes_dataset.csv"
FIG_DIR = ROOT / "reports" / "figures"
REPORT_PATH = ROOT / "reports" / "phase1_eda_report.txt"
FIG_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "diabetes"
FLAG = "is_synthetic"
NUM_COLS = ["age", "bmi", "HbA1c_level", "blood_glucose_level"]
CAT_COLS = ["gender", "smoking_history", "hypertension", "heart_disease"]

sns.set_theme(style="whitegrid")
buf = io.StringIO()


def log(*args):
    """Print to console and keep a copy for the report file."""
    text = " ".join(str(a) for a in args)
    print(text)
    buf.write(text + "\n")


def section(title):
    log("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def save_fig(name):
    plt.tight_layout()
    plt.savefig(FIG_DIR / name, dpi=120)
    plt.close()


df = pd.read_csv(DATA_PATH)

# 1. Structure -------------------------------------------------------------
section("1. STRUCTURE")
log("Shape:", df.shape)
log(df.dtypes.to_string())
log("\nHead:\n" + df.head().to_string())
log("\nMissing values per column:\n" + df.isna().sum().to_string())

# 2. Duplicates ------------------------------------------------------------
section("2. DUPLICATES")
dup_mask = df.duplicated(keep="first")
log("Duplicate rows (keep first):", int(dup_mask.sum()))
log("Duplicates by is_synthetic:\n" + df.loc[dup_mask, FLAG].value_counts().to_string())
feat_cols = [c for c in df.columns if c != FLAG]
cross = df.duplicated(subset=feat_cols, keep=False) & ~df.duplicated(keep=False)
log("Rows identical on all features but differing only in is_synthetic:", int(cross.sum()))

# 3. Synthetic flag / leakage ---------------------------------------------
section("3. is_synthetic AND LEAKAGE CHECK")
log("Counts by is_synthetic:\n" + df[FLAG].value_counts().to_string())
log("\nCrosstab is_synthetic x diabetes:\n" + pd.crosstab(df[FLAG], df[TARGET]).to_string())
synth_pos_rate = df.loc[df[FLAG] == 1, TARGET].mean()
log(f"\nDiabetes rate among synthetic rows: {synth_pos_rate:.4f}")
log("=> is_synthetic perfectly predicts class 1 when it equals 1: using it as a "
    "feature is label leakage. It must be excluded from model inputs.")

orig = df[df[FLAG] == 0]
synth = df[df[FLAG] == 1]
log(f"\nOriginal rows: {len(orig):,} | Synthetic rows: {len(synth):,}")
log("Overall diabetes rate (all rows): "
    f"{df[TARGET].mean():.4f}")
log(f"Diabetes rate (original only):  {orig[TARGET].mean():.4f}")
log("=> Pooled data overstates prevalence; real-world evaluation must use original-only rows.")

# 4. Class balance ---------------------------------------------------------
section("4. CLASS BALANCE")
log("All rows:\n" + df[TARGET].value_counts().to_string())
log("\nOriginal only:\n" + orig[TARGET].value_counts().to_string())
fig, ax = plt.subplots(1, 2, figsize=(9, 4))
sns.countplot(x=TARGET, data=df, ax=ax[0])
ax[0].set_title("Target (all rows)")
sns.countplot(x=TARGET, data=orig, ax=ax[1])
ax[1].set_title("Target (original only)")
save_fig("01_class_balance.png")

# 5. Numeric / categorical summaries --------------------------------------
section("5. NUMERIC SUMMARY (all vs original vs synthetic)")
log("All:\n" + df[NUM_COLS].describe().T.to_string())
log("\nOriginal:\n" + orig[NUM_COLS].describe().T.to_string())
log("\nSynthetic:\n" + synth[NUM_COLS].describe().T.to_string())

section("6. CATEGORICAL SUMMARY")
for c in CAT_COLS:
    log(f"\n{c} (all rows):\n" + df[c].value_counts(dropna=False).to_string())
    log(f"{c} diabetes rate, original only:\n"
        + orig.groupby(c)[TARGET].mean().round(4).to_string())

# 7. Data quality / range checks ------------------------------------------
section("7. DATA QUALITY CHECKS")
log(f"Age < 1: {(df.age < 1).sum()} | age > 100: {(df.age > 100).sum()} | "
    f"non-integer ages: {(df.age % 1 != 0).sum()}")
log(f"BMI < 12: {(df.bmi < 12).sum()} | BMI > 60: {(df.bmi > 60).sum()} | "
    f"BMI == 27.32 (common imputed value?): {(df.bmi.round(2) == 27.32).sum()}")
log(f"HbA1c < 4: {(df.HbA1c_level < 4).sum()} | HbA1c > 9: {(df.HbA1c_level > 9).sum()}")
log(f"Glucose < 70: {(df.blood_glucose_level < 70).sum()} | > 300: {(df.blood_glucose_level > 300).sum()}")
log("Gender categories:", df.gender.unique().tolist())
log("smoking_history 'No Info' share (original): "
    f"{(orig.smoking_history == 'No Info').mean():.3f} | (synthetic): "
    f"{(synth.smoking_history == 'No Info').mean():.3f}")
log("Unique value counts:\n" + df[NUM_COLS].nunique().to_string())
log("\nClinical context (ADA): HbA1c >= 6.5% or fasting glucose >= 126 mg/dL suggests "
    "diabetes. HbA1c and glucose are therefore near-definitional predictors, so very "
    "high scores are expected; check how deterministic they are below.")

# 8. HbA1c / glucose separability (original only) -------------------------
section("8. HbA1c AND GLUCOSE SEPARABILITY (original only)")
log("Median by class:\n" + orig.groupby(TARGET)[["HbA1c_level", "blood_glucose_level", "bmi", "age"]]
    .median().to_string())
rule = ((orig.HbA1c_level >= 6.5) | (orig.blood_glucose_level >= 126)).astype(int)
log("\nSimple rule (HbA1c>=6.5 OR glucose>=126) vs target, original only:\n"
    + pd.crosstab(rule, orig[TARGET], rownames=["rule"]).to_string())

# 9. Correlations ----------------------------------------------------------
section("9. CORRELATIONS (original only, numeric + binary)")
corr_cols = NUM_COLS + ["hypertension", "heart_disease", TARGET]
corr = orig[corr_cols].corr()
log(corr.round(3).to_string())
plt.figure(figsize=(7, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0)
plt.title("Correlation matrix (original only)")
save_fig("02_correlation_heatmap.png")

# 10. Distribution plots ---------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for ax, col in zip(axes.ravel(), NUM_COLS):
    sns.histplot(data=df, x=col, hue=FLAG, bins=40, stat="density",
                 common_norm=False, element="step", ax=ax)
    ax.set_title(f"{col}: original (0) vs synthetic (1)")
save_fig("03_numeric_distributions_by_synthetic.png")

fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for ax, col in zip(axes.ravel(), NUM_COLS):
    sns.boxplot(data=orig, x=TARGET, y=col, ax=ax)
    ax.set_title(f"{col} by diabetes (original only)")
save_fig("04_numeric_by_target_original.png")

fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for ax, col in zip(axes.ravel(), CAT_COLS):
    rate = orig.groupby(col)[TARGET].mean().reset_index()
    sns.barplot(data=rate, x=col, y=TARGET, ax=ax)
    ax.set_title(f"Diabetes rate by {col} (original only)")
    ax.tick_params(axis="x", rotation=20)
save_fig("05_categorical_target_rate_original.png")

age_bins = pd.cut(orig.age, [0, 18, 30, 45, 60, 75, 100], include_lowest=True)
rate_age = orig.groupby(age_bins, observed=True)[TARGET].agg(["mean", "count"])
log("\nDiabetes rate by age band (original only):\n" + rate_age.round(4).to_string())

# 11. Summary --------------------------------------------------------------
section("10. PHASE 1 FINDINGS TO CARRY FORWARD")
log("- Never use is_synthetic as a feature (label leakage).")
log("- Drop duplicates before splitting (Phase 2).")
log("- Build an original-only stratified holdout; synthetic rows only in training (Phase 3).")
log("- Compare: original-only training vs original + synthetic training (Phase 4).")
log("- Pooled prevalence is inflated by synthetic positives; report original-only metrics.")
log("- Review odd categories (gender 'Other', smoking 'No Info') and BMI/age quirks above.")

REPORT_PATH.write_text(buf.getvalue(), encoding="utf-8")
print(f"\nSaved report: {REPORT_PATH}\nSaved figures in: {FIG_DIR}")
