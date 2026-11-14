"""Phase 7: export the final deployable model and verify it.

Run from the project root:
    python src/phase7_export.py

Reads   models/best_model.joblib  (Phase 5 RiskModel: fitted pipeline + calibrator
                                   + threshold; selected on validation data)
Writes  models/final/diabetes_risk_model.joblib
        models/final/model_card.json     (metadata, input schema, metrics, SHA-256)
        reports/phase7_export_report.json

Checks performed (validation set only; the test set is not used here):
  1. Input schema derived from the data the final model was trained on
  2. The exported file, loaded through the inference module from raw dict
     records, reproduces the original training-time predictions exactly
  3. Single-request latency
"""
import datetime as dt
import hashlib
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import average_precision_score

import inference as inf
from preprocessing import FEATURES, get_xy
from risk_model import RiskModel

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
SRC_MODEL = ROOT / "models" / "best_model.joblib"
OUT_DIR = ROOT / "models" / "final"
REPORT = ROOT / "reports" / "phase7_export_report.json"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- load source
src = joblib.load(SRC_MODEL)
assert isinstance(src, RiskModel), "best_model.joblib is not a RiskModel"
meta5 = src.metadata
assert set(src.pipeline.feature_names_in_) == set(FEATURES), "Pipeline input columns changed"
print(f"Source model: {meta5['selected']} | calibrator={meta5['calibrator']} | "
      f"threshold={src.threshold:.4f}")

# ------------------------------------------- input schema from final train data
train = pd.read_csv(PROC / "original_train.csv")
synth = pd.read_csv(PROC / "synthetic_pool.csv")
fit_df = pd.concat([train, synth], ignore_index=True)  # exactly what the final model was fit on
ranges = {f: [float(fit_df[f].min()), float(fit_df[f].max())] for f in inf.NUMERIC_FIELDS}
assert set(fit_df["gender"]) == set(inf.GENDERS)
assert set(fit_df["smoking_history"]) == set(inf.SMOKING_CATEGORIES)
for f, (lo, hi) in inf.HARD_LIMITS.items():  # hard limits must not reject any training value
    assert lo <= ranges[f][0] and ranges[f][1] <= hi, f"hard limit for {f} excludes training data"

val_metrics = {k: meta5["validation"][k] for k in
               ["val_pr_auc", "val_roc_auc", "val_brier_cal", "val_ece_cal", "recall",
                "precision", "specificity", "f1"]}
test_json = json.loads((ROOT / "reports" / "phase6_test_metrics.json").read_text())
test_metrics = {k: test_json["test"][k] for k in
                ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc",
                 "brier", "ece", "tp", "fn", "fp", "tn"]}
test_metrics["bootstrap_95ci"] = test_json["test_95ci_bootstrap"]

metadata = {
    "model_name": "diabetes-risk-random-forest-calibrated",
    "model_version": "1.0.0",
    "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    "algorithm": "RandomForestClassifier on one-hot-encoded base features",
    "selected_run": meta5["selected"],
    "hyperparameters": meta5["best_params"],
    "calibration": f"{meta5['calibrator']} regression fitted on out-of-fold predictions for "
                   "original training rows",
    "decision_threshold": src.threshold,
    "threshold_rule": meta5["threshold_rule"] + " (validation data only)",
    "input_schema": {
        "features": list(FEATURES),
        "numeric_hard_limits": {k: list(v) for k, v in inf.HARD_LIMITS.items()},
        "training_ranges": ranges,
        "binary_fields": list(inf.BINARY_FIELDS),
        "gender": list(inf.GENDERS),
        "smoking_history": list(inf.SMOKING_CATEGORIES),
    },
    "training_data": {
        "original_train_rows": int(len(train)),
        "synthetic_rows": int(len(synth)),
        "original_prevalence": round(float(train["diabetes"].mean()), 4),
        "training_prevalence_incl_synthetic": round(float(fit_df["diabetes"].mean()), 4),
    },
    "validation_metrics": val_metrics,
    "test_metrics": test_metrics,
    "intended_use": "Educational demonstration of diabetes risk estimation from 8 routine "
                    "inputs. Not for diagnosis, treatment or clinical decision-making.",
    "limitations": [
        "Single, partly synthetic dataset with imputation artifacts; may not transfer to any "
        "real population.",
        "Glucose appears to be non-fasting, limiting the clinical meaning of that input.",
        "Probabilities are calibrated to ~8.8% prevalence and underestimate risk by roughly "
        "2-5 points in the 5-40% range on test data.",
        "Lower recall for younger patients and more false alarms for older patients.",
        "Only Female and Male genders are supported.",
        "Not a medical diagnostic system and not clinically validated.",
    ],
    "library_versions": {
        "python": platform.python_version(), "scikit-learn": sklearn.__version__,
        "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
        "joblib": joblib.__version__,
    },
    "disclaimer": inf.DISCLAIMER,
}

# --------------------------------------------------------------------- export
final = RiskModel(src.pipeline, src.calibrator, src.threshold, metadata)
final.pipeline.named_steps["model"].n_jobs = 1
model_path = OUT_DIR / inf.MODEL_FILE
joblib.dump(final, model_path, compress=3)
sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
card = {**metadata, "artifact": {"file": inf.MODEL_FILE, "sha256": sha,
                                 "size_bytes": model_path.stat().st_size}}
(OUT_DIR / inf.CARD_FILE).write_text(json.dumps(card, indent=2), encoding="utf-8")
print(f"Saved {model_path.relative_to(ROOT)} ({card['artifact']['size_bytes'] / 1e6:.1f} MB) "
      f"sha256={sha[:16]}...")

# --------------------------------------------- verification 1: exact parity
predictor = inf.load_predictor(OUT_DIR)  # goes through checksum + validation path
val = pd.read_csv(PROC / "original_val.csv")
X_val, y_val = get_xy(val)
baseline = joblib.load(SRC_MODEL)  # untouched training-time object
p_old = baseline.predict_risk(X_val)
records = val[list(FEATURES)].to_dict("records")  # raw dicts, as an API client would send
t0 = time.perf_counter()
results = predictor.predict_batch(records)
batch_s = time.perf_counter() - t0
p_new = np.array([r["risk_probability"] for r in results])
max_diff = float(np.abs(p_new - p_old).max())
labels_equal = bool(((p_new >= predictor.threshold) == baseline.predict_label(X_val).astype(bool)).all())
pr_auc = float(average_precision_score(y_val, p_new))
assert max_diff < 1e-12, f"Inference differs from training-time predictions (max diff {max_diff})"
assert labels_equal
assert abs(pr_auc - meta5["validation"]["val_pr_auc"]) < 1e-6
print(f"Parity on {len(val):,} validation rows: max |diff| = {max_diff:.2e}, labels identical, "
      f"PR-AUC {pr_auc:.4f} matches Phase 5")

# ------------------------------------------------ verification 2: latency
sample = inf.SAMPLE_PATIENTS["elevated_markers_with_comorbidities"]
predictor.predict(sample)  # warm-up
times = []
for _ in range(200):
    t0 = time.perf_counter()
    predictor.predict(sample)
    times.append((time.perf_counter() - t0) * 1000)
lat = {"median_ms": round(float(np.median(times)), 2),
       "p95_ms": round(float(np.percentile(times, 95)), 2)}
print(f"Single-request latency: median {lat['median_ms']} ms, p95 {lat['p95_ms']} ms "
      f"(batch of {len(val):,}: {batch_s:.1f} s)")

REPORT.write_text(json.dumps({
    "artifact": card["artifact"], "parity_rows": int(len(val)), "max_abs_diff": max_diff,
    "labels_identical": labels_equal, "validation_pr_auc_from_inference": pr_auc,
    "latency": lat, "library_versions": card["library_versions"]}, indent=2), encoding="utf-8")
print("Saved", REPORT.relative_to(ROOT))
