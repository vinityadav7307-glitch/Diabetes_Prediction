"""Phase 3: Feature engineering check and leakage-safe data splitting.

Run from the project root:
    python src/phase3_split.py

Split design (fixed seed 42):
  * ORIGINAL rows only -> stratified 70% train / 15% validation / 15% test
  * SYNTHETIC rows     -> kept in a separate pool, usable ONLY for training
  * Validation set: tuning + threshold selection (Phase 5)
  * Test set: touched once, for final evaluation (Phase 6)

Outputs (data/processed/): original_train.csv, original_val.csv,
original_test.csv, synthetic_pool.csv, plus reports/phase3_split_manifest.json
and reports/phase3_split_report.txt.
"""
import io
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from features import (ENGINEERED_BINARY, add_engineered_features, build_feature_pipeline)
from preprocessing import FEATURES, FLAG, TARGET, get_xy

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
SEED = 42

buf = io.StringIO()


def log(*args):
    text = " ".join(str(a) for a in args)
    print(text)
    buf.write(text + "\n")


df = pd.read_csv(PROC / "diabetes_clean.csv")
orig = df[df[FLAG] == 0].reset_index(drop=True)
synth = df[df[FLAG] == 1].reset_index(drop=True)
log(f"Clean data: {len(df):,} | original: {len(orig):,} | synthetic: {len(synth):,}")

# Label-noise check: identical features with conflicting labels ---------------
grp = orig.groupby(FEATURES)[TARGET].nunique()
conflicts = int((grp > 1).sum())
log(f"Feature combinations (original) with BOTH labels: {conflicts:,} "
    "(irreducible label noise limits achievable accuracy)")

# Stratified 70/15/15 split of ORIGINAL rows only -----------------------------
train_val, test = train_test_split(
    orig, test_size=0.15, stratify=orig[TARGET], random_state=SEED)
train, val = train_test_split(
    train_val, test_size=0.15 / 0.85, stratify=train_val[TARGET], random_state=SEED)

splits = {"original_train": train, "original_val": val,
          "original_test": test, "synthetic_pool": synth}
for name, d in splits.items():
    d.reset_index(drop=True).to_csv(PROC / f"{name}.csv", index=False)

log("\nSplit summary:")
manifest = {"seed": SEED, "splits": {}}
for name, d in splits.items():
    info = {"rows": len(d), "positives": int(d[TARGET].sum()),
            "prevalence": round(float(d[TARGET].mean()), 4),
            "synthetic_rows": int(d[FLAG].sum())}
    manifest["splits"][name] = info
    log(f"  {name:15s} rows={info['rows']:>7,}  positives={info['positives']:>6,}  "
        f"prevalence={info['prevalence']:.4f}  synthetic={info['synthetic_rows']:,}")

# Leakage safeguards ----------------------------------------------------------
def row_hashes(d):
    return set(pd.util.hash_pandas_object(d[FEATURES + [TARGET]], index=False))


h = {k: row_hashes(v) for k, v in splits.items()}
log("\nLeakage checks:")
for a, b in [("original_train", "original_val"), ("original_train", "original_test"),
             ("original_val", "original_test"), ("original_test", "synthetic_pool"),
             ("original_val", "synthetic_pool")]:
    overlap = len(h[a] & h[b])
    log(f"  identical rows shared by {a} and {b}: {overlap}")
    assert overlap == 0, f"Overlap between {a} and {b}"
assert val[FLAG].sum() == 0 and test[FLAG].sum() == 0 and train[FLAG].sum() == 0
assert len(train) + len(val) + len(test) == len(orig)
log("  validation and test contain 0 synthetic rows: OK")

# Training-set variants for Phase 4 comparison --------------------------------
log("\nTraining variants (built in Phase 4):")
log(f"  A) original_train only            : {len(train):,} rows")
log(f"  B) original_train + synthetic_pool: {len(train) + len(synth):,} rows "
    f"(prevalence {pd.concat([train, synth])[TARGET].mean():.4f})")

# Subgroup sizes in the test set (for Phase 6 fairness analysis) --------------
test_bands = pd.cut(test.age, [0, 18, 30, 45, 60, 75, 100], include_lowest=True)
log("\nTest set subgroup sizes (rows / positives):")
log(test.groupby("gender")[TARGET].agg(["count", "sum"]).to_string())
log(test.groupby(test_bands, observed=True)[TARGET].agg(["count", "sum"]).to_string())

# Engineered features: TRAIN-ONLY look at their relationship to the target -----
log("\nEngineered features vs diabetes rate (original_train only):")
Xtr_fe = add_engineered_features(train[FEATURES])
for col in ENGINEERED_BINARY + ["bmi_category"]:
    stats = train.groupby(Xtr_fe[col])[TARGET].agg(["count", "mean"]).round(4)
    log(f"\n{col}:\n{stats.to_string()}")

# Fit pipelines on TRAINING data only (demonstration, not saved) --------------
log("\nPipeline fit on original_train only (not saved; refit in Phase 4):")
Xa, ya = get_xy(train)
for engineer in (False, True):
    pipe = build_feature_pipeline(scale_numeric=True, engineer=engineer)
    Xt = pipe.fit_transform(Xa)
    Xv = pipe.transform(get_xy(val)[0])  # transform only: no refit on val
    assert Xt.shape[1] == Xv.shape[1] and Xt.isna().sum().sum() == 0
    log(f"  engineer={engineer}: train {Xt.shape}, val {Xv.shape}")
    log(f"    columns: {list(Xt.columns)}")

(ROOT / "reports" / "phase3_split_manifest.json").write_text(
    json.dumps(manifest, indent=2), encoding="utf-8")
(ROOT / "reports" / "phase3_split_report.txt").write_text(buf.getvalue(), encoding="utf-8")
print("\nSaved split files to data/processed/ and reports to reports/")
