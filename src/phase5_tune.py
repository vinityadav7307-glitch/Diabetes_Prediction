"""Phase 5: hyperparameter optimization, calibration, threshold and model selection.

Run from the project root:
    python src/phase5_tune.py

Rules enforced here
  * original_test.csv is NEVER loaded in this script.
  * Cross-validation is stratified and runs on ORIGINAL training rows only.
    For the augmented variant the synthetic rows are added to the training side
    of every fold and never to a validation fold.
  * Hyperparameters are chosen by CV PR-AUC (threshold-free, suited to imbalance).
  * Calibration is fitted on out-of-fold predictions from the training data.
  * The operating threshold and final model choice use original_val only.

Outputs
  models/best_model.joblib             (RiskModel: pipeline + calibrator + threshold)
  models/phase5/<model>__<variant>.joblib
  reports/phase5_*.csv / .json
"""
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.base import clone
from sklearn.metrics import brier_score_loss, precision_recall_curve
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from evaluation import compute_metrics
from model_zoo import SEED, build_model_pipeline
from preprocessing import get_xy
from risk_model import RiskModel, ScoreCalibrator

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
CAND_DIR = MODEL_DIR / "phase5"
REPORT_DIR = ROOT / "reports"
CAND_DIR.mkdir(parents=True, exist_ok=True)

TARGET_RECALL = 0.90  # screening goal: catch at least 90% of diabetic cases on validation
N_SPLITS = 5
N_ITER = {"HistGradientBoosting": 20, "RandomForest": 10}
SCORING = {"pr_auc": "average_precision", "roc_auc": "roc_auc", "neg_brier": "neg_brier_score"}

# Search spaces. Pipeline step name is "model". Base features are used because
# Phase 4 showed the engineered features add ~0 for tree models.
SPACES = {
    "HistGradientBoosting": {
        "model__learning_rate": loguniform(0.02, 0.3),
        "model__max_iter": randint(150, 500),
        "model__max_leaf_nodes": randint(8, 64),
        "model__min_samples_leaf": randint(20, 200),
        "model__l2_regularization": loguniform(1e-3, 10),
    },
    "RandomForest": {
        "model__n_estimators": randint(100, 300),
        "model__max_depth": [8, 12, 16, None],
        "model__min_samples_leaf": randint(1, 20),
        "model__max_features": ["sqrt", 0.5, 1.0],
        "model__class_weight": [None, "balanced_subsample"],
    },
}

# ----------------------------------------------------------------------- data
train = pd.read_csv(PROC / "original_train.csv")
val = pd.read_csv(PROC / "original_val.csv")
synth = pd.read_csv(PROC / "synthetic_pool.csv")
X_tr, y_tr = get_xy(train)
X_syn, y_syn = get_xy(synth)
X_val, y_val = get_xy(val)
X_aug = pd.concat([X_tr, X_syn], ignore_index=True)  # first len(X_tr) rows = original
y_aug = pd.concat([y_tr, y_syn], ignore_index=True)

n_orig = len(X_tr)
folds = list(StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED).split(X_tr, y_tr))
syn_idx = np.arange(n_orig, len(X_aug))
aug_folds = [(np.concatenate([tr, syn_idx]), va) for tr, va in folds]
for tr, va in aug_folds:  # safety: validation folds must never contain synthetic rows
    assert va.max() < n_orig
DATA = {"original": (X_tr, y_tr, folds), "augmented": (X_aug, y_aug, aug_folds)}


# -------------------------------------------------------------------- helpers
def ece(y, p, bins=10):
    """Expected calibration error with equal-count bins."""
    y, p = np.asarray(y), np.asarray(p)
    b = pd.qcut(pd.Series(p).rank(method="first"), bins, labels=False)
    df = pd.DataFrame({"y": y, "p": p, "b": b})
    g = df.groupby("b").agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
    return float((g["n"] * (g["y"] - g["p"]).abs()).sum() / len(df))


def choose_calibrator(oof, y):
    """Pick sigmoid vs isotonic by Brier score of cross-validated calibration."""
    y = np.asarray(y)
    briers = {}
    for method in ("sigmoid", "isotonic"):
        pred = np.zeros(len(y))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED).split(oof, y):
            pred[b] = ScoreCalibrator(method).fit(oof[a], y[a]).predict(oof[b])
        briers[method] = brier_score_loss(y, pred)
    best = min(briers, key=briers.get)
    return ScoreCalibrator(best).fit(oof, y), best, briers


def select_threshold(y, p, target_recall):
    """Largest threshold with recall >= target (max precision at that recall),
    plus the F2-optimal threshold for reference. Uses the given (validation) data."""
    prec, rec, thr = precision_recall_curve(y, p)
    ok = np.where(rec[:-1] >= target_recall)[0]
    t_target = float(thr[ok.max()])
    f2 = 5 * prec[:-1] * rec[:-1] / (4 * prec[:-1] + rec[:-1] + 1e-12)
    return t_target, float(thr[int(np.argmax(f2))])


def jsonable(o):
    return o.item() if hasattr(o, "item") else str(o)


# ------------------------------------------------------------------ main loop
records, fitted = [], {}
for model_name in N_ITER:
    for variant, (X, y, cv) in DATA.items():
        key = f"{model_name}__{variant}"
        print(f"\n=== Tuning {key} ({N_ITER[model_name]} candidates x {N_SPLITS} folds) ===")
        search = RandomizedSearchCV(
            build_model_pipeline(model_name, engineer=False), SPACES[model_name],
            n_iter=N_ITER[model_name], scoring=SCORING, refit="pr_auc", cv=cv,
            random_state=SEED, n_jobs=1, error_score="raise")
        t0 = time.perf_counter()
        search.fit(X, y)  # refit on the full variant training set
        tune_s = time.perf_counter() - t0

        cvr = pd.DataFrame(search.cv_results_)
        keep = [c for c in cvr.columns if c.startswith("param_")] + [
            "mean_test_pr_auc", "std_test_pr_auc", "mean_test_roc_auc",
            "mean_test_neg_brier", "mean_fit_time", "rank_test_pr_auc"]
        cvr[keep].sort_values("rank_test_pr_auc").to_csv(
            REPORT_DIR / f"phase5_cv_{key}.csv", index=False)

        # Out-of-fold scores for ORIGINAL training rows -> calibrator
        oof = np.zeros(n_orig)
        for tr, va in cv:
            est = clone(search.best_estimator_).fit(X.iloc[tr], y.iloc[tr])
            oof[va] = est.predict_proba(X.iloc[va])[:, 1]
        calibrator, cal_method, cal_briers = choose_calibrator(oof, y_tr)

        # Validation (original rows only)
        best = search.best_estimator_
        raw = best.predict_proba(X_val)[:, 1]
        cal = calibrator.predict(raw)
        t_target, t_f2 = select_threshold(y_val, cal, TARGET_RECALL)
        m_t = compute_metrics(y_val, cal, t_target)
        m_f2 = compute_metrics(y_val, cal, t_f2)
        m_05 = compute_metrics(y_val, cal, 0.5)
        m_raw = compute_metrics(y_val, raw, 0.5)

        records.append({
            "model": model_name, "train_variant": variant, "tune_seconds": round(tune_s, 1),
            "cv_pr_auc": search.cv_results_["mean_test_pr_auc"][search.best_index_],
            "cv_roc_auc": search.cv_results_["mean_test_roc_auc"][search.best_index_],
            "calibrator": cal_method,
            "val_pr_auc": m_t["pr_auc"], "val_roc_auc": m_t["roc_auc"],
            "val_brier_raw": m_raw["brier"], "val_brier_cal": m_t["brier"],
            "val_ece_raw": ece(y_val, raw), "val_ece_cal": ece(y_val, cal),
            "threshold": t_target, "recall": m_t["recall"], "precision": m_t["precision"],
            "specificity": m_t["specificity"], "f1": m_t["f1"], "fn": m_t["fn"], "fp": m_t["fp"],
            "f2_threshold": t_f2, "f2_recall": m_f2["recall"], "f2_precision": m_f2["precision"],
            "recall_at_0.5": m_05["recall"], "precision_at_0.5": m_05["precision"],
            "best_params": json.dumps(search.best_params_, default=jsonable),
        })
        fitted[key] = (best, calibrator, t_target, raw, cal)
        r = records[-1]
        print(f"  best CV PR-AUC={r['cv_pr_auc']:.4f}  tune={tune_s:.0f}s  calibrator={cal_method}")
        print(f"  VAL PR-AUC={r['val_pr_auc']:.4f} ROC-AUC={r['val_roc_auc']:.4f}  "
              f"Brier raw->cal {r['val_brier_raw']:.4f}->{r['val_brier_cal']:.4f}")
        print(f"  threshold={t_target:.4f}: recall={r['recall']:.3f} precision={r['precision']:.3f} "
              f"specificity={r['specificity']:.3f} FN={r['fn']}")

res = pd.DataFrame(records)
res.to_csv(REPORT_DIR / "phase5_candidates.csv", index=False)

# ------------------------------------------------------- final model selection
# Rule: highest validation PR-AUC (calibrated scores). Recall at the chosen
# threshold, Brier and ECE are reported alongside as supporting evidence.
winner = res.sort_values("val_pr_auc", ascending=False).iloc[0]
wkey = f"{winner['model']}__{winner['train_variant']}"
pipe, calibrator, thr, raw, cal = fitted[wkey]

meta = {
    "selected": wkey,
    "feature_set": "base (8 raw features)",
    "selection_rule": "highest validation PR-AUC after calibration",
    "threshold_rule": f"largest threshold with validation recall >= {TARGET_RECALL}",
    "threshold": thr, "calibrator": winner["calibrator"],
    "best_params": json.loads(winner["best_params"]),
    "validation": {k: (float(winner[k]) if not isinstance(winner[k], str) else winner[k])
                   for k in ["val_pr_auc", "val_roc_auc", "val_brier_raw", "val_brier_cal",
                             "val_ece_raw", "val_ece_cal", "recall", "precision",
                             "specificity", "f1"]},
    "disclaimer": "Educational risk-prediction tool, not a medical diagnostic system.",
}
for key, (p, c, t, _, _) in fitted.items():
    joblib.dump(RiskModel(p, c, t, {"run": key}), CAND_DIR / f"{key}.joblib", compress=3)
joblib.dump(RiskModel(pipe, calibrator, thr, meta), MODEL_DIR / "best_model.joblib", compress=3)
(REPORT_DIR / "phase5_selected_model.json").write_text(
    json.dumps(meta, indent=2, default=jsonable), encoding="utf-8")

# Calibration curve of the selected model on validation (for Phase 6 plots)
cdf = pd.DataFrame({"y": y_val.values, "p": cal})
cdf["bin"] = pd.qcut(cdf["p"].rank(method="first"), 10, labels=False)
(cdf.groupby("bin").agg(mean_predicted=("p", "mean"), observed_rate=("y", "mean"),
                        n=("y", "size")).reset_index()
 .to_csv(REPORT_DIR / "phase5_val_calibration_curve.csv", index=False))

# Round-trip check: reload from disk and confirm identical predictions
reloaded = joblib.load(MODEL_DIR / "best_model.joblib")
assert np.allclose(reloaded.predict_risk(X_val), cal)
print("\nReload check passed: saved model reproduces validation predictions.")

pd.set_option("display.width", 250)
show = ["model", "train_variant", "cv_pr_auc", "val_pr_auc", "val_roc_auc", "val_brier_raw",
        "val_brier_cal", "val_ece_cal", "threshold", "recall", "precision", "specificity", "fn"]
print("\n=== CANDIDATES (validation, calibrated, threshold for recall >= "
      f"{TARGET_RECALL}) ===")
print(res[show].round(4).to_string(index=False))
print(f"\nSELECTED: {wkey} | calibrator={meta['calibrator']} | threshold={thr:.4f}")
print("Best params:", meta["best_params"])
