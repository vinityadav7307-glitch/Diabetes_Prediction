"""Phase 4: Train 5 models x 2 training variants x 2 feature sets.

Run from the project root:
    python src/phase4_train.py

Training variants
  original  : original_train only
  augmented : original_train + synthetic_pool (synthetic rows are all diabetic)
Feature sets
  base      : 8 raw features
  engineered: base + bmi_imputed, hba1c_ge_6_5, glucose_ge_200, bmi_category

Every model is evaluated on original_val (original rows only, 8.8% prevalence).
original_test is NOT loaded in this phase.

Outputs
  models/phase4/<model>__<variant>__<features>.joblib
  reports/phase4_validation_results.csv
  reports/phase4_model_comparison.md
"""
import time
from pathlib import Path

import joblib
import pandas as pd

from evaluation import compute_metrics
from model_zoo import MODEL_NAMES, SEED, build_model_pipeline
from preprocessing import get_xy

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models" / "phase4"
REPORT_DIR = ROOT / "reports"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(PROC / "original_train.csv")
val = pd.read_csv(PROC / "original_val.csv")
synth = pd.read_csv(PROC / "synthetic_pool.csv")
augmented = pd.concat([train, synth], ignore_index=True).sample(frac=1, random_state=SEED)

train_sets = {"original": train, "augmented": augmented}
X_val, y_val = get_xy(val)
X_train_orig, y_train_orig = get_xy(train)  # to measure train-set fit on original rows

rows = []
for variant, tdf in train_sets.items():
    X_tr, y_tr = get_xy(tdf)
    for engineer in (True, False):
        feat_name = "engineered" if engineer else "base"
        for name in MODEL_NAMES:
            pipe = build_model_pipeline(name, engineer=engineer)

            t0 = time.perf_counter()
            pipe.fit(X_tr, y_tr)
            fit_s = time.perf_counter() - t0

            t0 = time.perf_counter()
            p_val = pipe.predict_proba(X_val)[:, 1]
            pred_s = time.perf_counter() - t0

            m = compute_metrics(y_val, p_val, threshold=0.5)
            train_auc = compute_metrics(
                y_train_orig, pipe.predict_proba(X_train_orig)[:, 1])["roc_auc"]

            run_id = f"{name}__{variant}__{feat_name}"
            joblib.dump(pipe, MODEL_DIR / f"{run_id}.joblib", compress=3)
            rows.append({"model": name, "train_variant": variant, "features": feat_name,
                         "train_rows": len(tdf), "fit_seconds": round(fit_s, 2),
                         "predict_seconds": round(pred_s, 3),
                         "train_roc_auc_orig": train_auc, **m})
            print(f"{run_id:55s} fit={fit_s:6.1f}s  val ROC-AUC={m['roc_auc']:.4f}  "
                  f"PR-AUC={m['pr_auc']:.4f}  recall={m['recall']:.3f}")

res = pd.DataFrame(rows)
res.to_csv(REPORT_DIR / "phase4_validation_results.csv", index=False)

# ---------------------------------------------------------------- comparison
cols = ["model", "train_variant", "features", "roc_auc", "pr_auc", "recall", "precision",
        "specificity", "f1", "brier", "fn", "fit_seconds"]
ranked = res.sort_values("pr_auc", ascending=False)[cols].round(4)

# Effect of adding synthetic rows to training (same model + feature set)
piv = res.pivot_table(index=["model", "features"], columns="train_variant",
                      values=["pr_auc", "roc_auc", "recall", "precision", "brier"])
effect = pd.DataFrame({
    "d_pr_auc": piv["pr_auc"]["augmented"] - piv["pr_auc"]["original"],
    "d_roc_auc": piv["roc_auc"]["augmented"] - piv["roc_auc"]["original"],
    "d_recall": piv["recall"]["augmented"] - piv["recall"]["original"],
    "d_precision": piv["precision"]["augmented"] - piv["precision"]["original"],
    "d_brier": piv["brier"]["augmented"] - piv["brier"]["original"],
}).round(4)

# Effect of engineered features (same model + training variant)
piv2 = res.pivot_table(index=["model", "train_variant"], columns="features",
                       values=["pr_auc", "roc_auc"])
feat_effect = pd.DataFrame({
    "d_pr_auc": piv2["pr_auc"]["engineered"] - piv2["pr_auc"]["base"],
    "d_roc_auc": piv2["roc_auc"]["engineered"] - piv2["roc_auc"]["base"],
}).round(4)


def md(df):
    """Minimal markdown table (avoids needing the tabulate package)."""
    d = df.reset_index()
    lines = ["| " + " | ".join(map(str, d.columns)) + " |",
             "|" + "|".join(["---"] * len(d.columns)) + "|"]
    for _, r in d.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(lines)


report = ["# Phase 4: validation results (original-only validation set, threshold 0.5)\n",
          "## All 20 runs ranked by PR-AUC\n", md(ranked.set_index("model")),
          "\n## Effect of adding synthetic rows to training (augmented minus original)\n",
          md(effect),
          "\n## Effect of engineered features (engineered minus base)\n", md(feat_effect)]
(REPORT_DIR / "phase4_model_comparison.md").write_text("\n".join(report), encoding="utf-8")

pd.set_option("display.width", 220)
print("\n=== TOP 10 BY PR-AUC (validation) ===")
print(ranked.head(10).to_string(index=False))
print("\n=== SYNTHETIC EFFECT (augmented - original) ===")
print(effect.to_string())
print("\n=== ENGINEERED-FEATURE EFFECT (engineered - base) ===")
print(feat_effect.to_string())
print("\nSaved models to", MODEL_DIR, "and reports to", REPORT_DIR)
