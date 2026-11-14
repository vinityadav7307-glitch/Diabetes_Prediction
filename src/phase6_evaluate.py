"""Phase 6: final evaluation, error analysis, subgroups and explainability.

Run from the project root:
    python src/phase6_evaluate.py

This is the FIRST and ONLY phase that loads original_test.csv. The model
(pipeline, calibrator, threshold) is loaded exactly as saved in Phase 5; nothing
is re-tuned, re-calibrated or re-thresholded here.

Outputs
  reports/phase6_evaluation_report.md
  reports/phase6_*.csv / .json
  reports/figures/phase6/*.png
"""
import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (precision_recall_curve, roc_auc_score, roc_curve)

from evaluation import compute_metrics
from preprocessing import FEATURES, FLAG, TARGET, get_xy

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"
FIG = REPORT_DIR / "figures" / "phase6"
FIG.mkdir(parents=True, exist_ok=True)
SEED = 42
DISCLAIMER = ("Educational risk-prediction project. These results do not establish "
              "diagnostic accuracy or clinical validity.")


def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=130, bbox_inches="tight")
    plt.close()


def md(df, floatfmt=3):
    d = df.reset_index() if df.index.name or not isinstance(df.index, pd.RangeIndex) else df
    fmt = lambda v: f"{v:.{floatfmt}f}" if isinstance(v, (float, np.floating)) else str(v)
    lines = ["| " + " | ".join(map(str, d.columns)) + " |",
             "|" + "|".join(["---"] * len(d.columns)) + "|"]
    for _, r in d.iterrows():
        lines.append("| " + " | ".join(fmt(v) for v in r.values) + " |")
    return "\n".join(lines)


def ece(y, p, bins=10):
    b = pd.qcut(pd.Series(p).rank(method="first"), bins, labels=False)
    g = pd.DataFrame({"y": y, "p": p, "b": b}).groupby("b").agg(
        y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
    return float((g["n"] * (g["y"] - g["p"]).abs()).sum() / len(y))


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


# ----------------------------------------------------------------- load
model = joblib.load(ROOT / "models" / "best_model.joblib")
thr = model.threshold
test = pd.read_csv(PROC / "original_test.csv")
val = pd.read_csv(PROC / "original_val.csv")
assert test[FLAG].sum() == 0 and val[FLAG].sum() == 0, "Evaluation sets must be original-only"
X_test, y_test_s = get_xy(test)
X_val, y_val_s = get_xy(val)
y_test, y_val = y_test_s.values, y_val_s.values
p_test = model.predict_risk(X_test)
p_val = model.predict_risk(X_val)
pred = (p_test >= thr).astype(int)
print(f"Model: {model.metadata.get('selected')} | threshold={thr:.4f} | "
      f"test rows={len(test):,} positives={y_test.sum():,}")

# ----------------------------------------------- 1-8: metrics + bootstrap CIs
mt = compute_metrics(y_test, p_test, thr)
mv = compute_metrics(y_val, p_val, thr)
mt["ece"], mv["ece"] = ece(y_test, p_test), ece(y_val, p_val)

keys = ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc", "brier"]
rng = np.random.default_rng(SEED)
boot = {k: [] for k in keys}
for _ in range(500):
    idx = rng.integers(0, len(y_test), len(y_test))
    m = compute_metrics(y_test[idx], p_test[idx], thr)
    for k in keys:
        boot[k].append(m[k])
ci = {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in boot.items()}

rows = []
for k in keys + ["ece"]:
    lo, hi = ci.get(k, (np.nan, np.nan))
    inside = (lo <= mv[k] <= hi) if k in ci else ""
    rows.append({"metric": k, "validation": mv[k], "test": mt[k], "test_ci_low": lo,
                 "test_ci_high": hi, "test_minus_val": mt[k] - mv[k],
                 "val_inside_test_CI": inside})
for k in ["tp", "fn", "fp", "tn"]:
    rows.append({"metric": k, "validation": mv[k], "test": mt[k], "test_ci_low": np.nan,
                 "test_ci_high": np.nan, "test_minus_val": mt[k] - mv[k],
                 "val_inside_test_CI": ""})
cmp_df = pd.DataFrame(rows)
cmp_df.to_csv(REPORT_DIR / "phase6_val_vs_test.csv", index=False)
(REPORT_DIR / "phase6_test_metrics.json").write_text(json.dumps(
    {"model": model.metadata.get("selected"), "threshold": thr, "test": mt, "validation": mv,
     "test_95ci_bootstrap": ci, "disclaimer": DISCLAIMER}, indent=2, default=float))

print("\nVALIDATION vs TEST (same model, same threshold)")
print(cmp_df.round(4).to_string(index=False))

# --------------------------------------------------- 1: confusion matrix plot
cm = np.array([[mt["tn"], mt["fp"]], [mt["fn"], mt["tp"]]])
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
labels = ["Non-diabetic", "Diabetic"]
sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", cbar=False, ax=ax[0],
            xticklabels=labels, yticklabels=labels)
ax[0].set(title="Confusion matrix (counts)", xlabel="Predicted", ylabel="Actual")
sns.heatmap(cm / cm.sum(axis=1, keepdims=True), annot=True, fmt=".1%", cmap="Blues",
            cbar=False, ax=ax[1], xticklabels=labels, yticklabels=labels)
ax[1].set(title="Confusion matrix (row %)", xlabel="Predicted", ylabel="Actual")
fig.suptitle(f"Test set, threshold {thr:.4f}")
savefig("01_confusion_matrix.png")

# ------------------------------------------------------- 9: ROC curve
fpr_t, tpr_t, _ = roc_curve(y_test, p_test)
fpr_v, tpr_v, _ = roc_curve(y_val, p_val)
plt.figure(figsize=(5.5, 5))
plt.plot(fpr_t, tpr_t, label=f"Test (AUC {mt['roc_auc']:.3f})")
plt.plot(fpr_v, tpr_v, "--", alpha=0.7, label=f"Validation (AUC {mv['roc_auc']:.3f})")
plt.plot([0, 1], [0, 1], ":", color="grey", label="Chance")
plt.scatter([1 - mt["specificity"]], [mt["recall"]], color="red", zorder=5,
            label=f"Operating point (thr {thr:.3f})")
plt.xlabel("False positive rate (1 - specificity)")
plt.ylabel("True positive rate (recall)")
plt.title("ROC curve")
plt.legend(loc="lower right")
savefig("02_roc_curve.png")

# ------------------------------------------------ 10: precision-recall curve
pr_t, rc_t, _ = precision_recall_curve(y_test, p_test)
pr_v, rc_v, _ = precision_recall_curve(y_val, p_val)
plt.figure(figsize=(5.5, 5))
plt.plot(rc_t, pr_t, label=f"Test (PR-AUC {mt['pr_auc']:.3f})")
plt.plot(rc_v, pr_v, "--", alpha=0.7, label=f"Validation (PR-AUC {mv['pr_auc']:.3f})")
plt.axhline(y_test.mean(), ls=":", color="grey", label=f"Prevalence {y_test.mean():.3f}")
plt.scatter([mt["recall"]], [mt["precision"]], color="red", zorder=5,
            label=f"Operating point (thr {thr:.3f})")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-recall curve")
plt.legend(loc="upper right")
savefig("03_precision_recall_curve.png")

# ------------------------------------------------------ 11: calibration
edges = [0, 0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0001]


def cal_table(y, p):
    b = pd.cut(p, edges, right=False)
    t = pd.DataFrame({"y": y, "p": p, "bin": b}).groupby("bin", observed=True).agg(
        n=("y", "size"), mean_predicted=("p", "mean"), observed_rate=("y", "mean"),
        positives=("y", "sum")).reset_index()
    t["bin"] = t["bin"].astype(str)
    return t


cal_t, cal_v = cal_table(y_test, p_test), cal_table(y_val, p_val)
cal_t.to_csv(REPORT_DIR / "phase6_calibration_test.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
ax[0].plot([0, 1], [0, 1], ":", color="grey", label="Perfect calibration")
ax[0].plot(cal_v["mean_predicted"], cal_v["observed_rate"], "o--", alpha=0.6, label="Validation")
ax[0].plot(cal_t["mean_predicted"], cal_t["observed_rate"], "o-", label="Test")
ax[0].set(xlabel="Mean predicted risk", ylabel="Observed diabetes rate",
          title=f"Reliability (test ECE {mt['ece']:.4f}, Brier {mt['brier']:.4f})")
ax[0].legend()
ax[1].hist(p_test, bins=50)
ax[1].set_yscale("log")
ax[1].axvline(thr, color="red", ls="--", label=f"Threshold {thr:.3f}")
ax[1].set(xlabel="Predicted risk", ylabel="Rows (log scale)", title="Distribution of predicted risk")
ax[1].legend()
savefig("04_calibration.png")
print(f"\nCalibration-in-the-large (test): mean predicted {p_test.mean():.4f} "
      f"vs observed {y_test.mean():.4f}")
print(cal_t.round(4).to_string(index=False))

# -------------------------------------------- 12: false positive / negative
masks = {"TP": (y_test == 1) & (pred == 1), "FN": (y_test == 1) & (pred == 0),
         "FP": (y_test == 0) & (pred == 1), "TN": (y_test == 0) & (pred == 0)}
t_full = test.copy()
t_full["risk"] = p_test


def describe(d):
    return pd.Series({
        "n": len(d), "median_age": d.age.median(), "median_bmi": d.bmi.median(),
        "median_HbA1c": d.HbA1c_level.median(), "median_glucose": d.blood_glucose_level.median(),
        "pct_HbA1c_ge_6.5": 100 * (d.HbA1c_level >= 6.5).mean(),
        "pct_glucose_ge_200": 100 * (d.blood_glucose_level >= 200).mean(),
        "pct_hypertension": 100 * d.hypertension.mean(),
        "pct_heart_disease": 100 * d.heart_disease.mean(),
        "pct_male": 100 * (d.gender == "Male").mean(),
        "median_risk": d.risk.median()})


err = pd.DataFrame({k: describe(t_full[m]) for k, m in masks.items()}).T
err.index.name = "group"
err.to_csv(REPORT_DIR / "phase6_error_analysis.csv")
cols_out = FEATURES + ["risk"]
t_full[masks["FN"]][cols_out].sort_values("risk", ascending=False).to_csv(
    REPORT_DIR / "phase6_false_negatives.csv", index=False)
t_full[masks["FP"]][cols_out].sort_values("risk", ascending=False).to_csv(
    REPORT_DIR / "phase6_false_positives.csv", index=False)
print("\nERROR ANALYSIS (test)")
print(err.round(2).to_string())

fn_risk = t_full.loc[masks["FN"], "risk"]
near = float(((fn_risk >= thr / 2)).mean())
print(f"\nFalse negatives: {len(fn_risk)} | share with risk >= half the threshold: {near:.1%} | "
      f"share with risk < 0.01: {(fn_risk < 0.01).mean():.1%}")

t_full["HbA1c_band"] = pd.cut(t_full.HbA1c_level, [0, 5.65, 6.45, 20],
                              labels=["<5.7", "5.7-6.4", ">=6.5"])
band = t_full.groupby("HbA1c_band", observed=True).apply(
    lambda d: pd.Series({"n": len(d), "positives": int(d[TARGET].sum()),
                         "recall": ((d.risk >= thr) & (d[TARGET] == 1)).sum() / max(d[TARGET].sum(), 1),
                         "fn": int(((d.risk < thr) & (d[TARGET] == 1)).sum()),
                         "fp": int(((d.risk >= thr) & (d[TARGET] == 0)).sum())}))
band.to_csv(REPORT_DIR / "phase6_recall_by_hba1c_band.csv")
print("\nRecall by HbA1c band:\n", band.round(3).to_string())

fig, ax = plt.subplots(2, 2, figsize=(11, 8))
tpfn = t_full[masks["TP"] | masks["FN"]].assign(
    outcome=lambda d: np.where((d.risk >= thr), "Caught (TP)", "Missed (FN)"))
sns.histplot(data=tpfn, x="HbA1c_level", hue="outcome", stat="density", common_norm=False,
             bins=20, element="step", ax=ax[0, 0])
ax[0, 0].set_title("HbA1c: diabetic cases caught vs missed")
sns.histplot(data=tpfn, x="blood_glucose_level", hue="outcome", stat="density",
             common_norm=False, bins=20, element="step", ax=ax[0, 1])
ax[0, 1].set_title("Glucose: diabetic cases caught vs missed")
sns.histplot(data=tpfn, x="risk", hue="outcome", stat="density", common_norm=False, bins=30,
             element="step", ax=ax[1, 0])
ax[1, 0].axvline(thr, color="red", ls="--")
ax[1, 0].set_title("Predicted risk of diabetic cases")
sns.barplot(x=band.index.astype(str), y=band["recall"], ax=ax[1, 1], color="steelblue")
ax[1, 1].set(title="Recall by HbA1c band", xlabel="HbA1c (%)", ylabel="Recall", ylim=(0, 1.05))
savefig("07_error_analysis.png")

# ---------------------------------------------------- 13: subgroup analysis
t_full["age_band"] = pd.cut(t_full.age, [0, 18, 30, 45, 60, 75, 100], include_lowest=True,
                            labels=["0-18", "18-30", "30-45", "45-60", "60-75", "75-80"])


def subgroup_table(col, order):
    out = []
    for g in order:
        m = (t_full[col] == g).values
        yy, pp = y_test[m], p_test[m]
        pr = (pp >= thr).astype(int)
        tp = int(((pr == 1) & (yy == 1)).sum()); fn = int(((pr == 0) & (yy == 1)).sum())
        fp = int(((pr == 1) & (yy == 0)).sum()); tn = int(((pr == 0) & (yy == 0)).sum())
        pos, neg = tp + fn, tn + fp
        lo, hi = wilson(tp, pos)
        slo, shi = wilson(tn, neg)
        out.append({
            "group": g, "n": int(m.sum()), "positives": pos, "prevalence": pos / m.sum(),
            "recall": tp / pos if pos else np.nan, "recall_ci_low": lo, "recall_ci_high": hi,
            "specificity": tn / neg if neg else np.nan, "spec_ci_low": slo, "spec_ci_high": shi,
            "precision": tp / (tp + fp) if (tp + fp) else np.nan,
            "roc_auc": roc_auc_score(yy, pp) if pos >= 5 and neg >= 5 else np.nan,
            "mean_predicted": pp.mean(), "observed_rate": yy.mean(), "fn": fn, "fp": fp,
            "note": "few positives (<30): wide uncertainty" if pos < 30 else ""})
    return pd.DataFrame(out)


sg_age = subgroup_table("age_band", ["0-18", "18-30", "30-45", "45-60", "60-75", "75-80"])
sg_sex = subgroup_table("gender", ["Female", "Male"])
sg_age.insert(0, "dimension", "age")
sg_sex.insert(0, "dimension", "gender")
sg = pd.concat([sg_age, sg_sex], ignore_index=True)
sg.to_csv(REPORT_DIR / "phase6_subgroups_age_gender.csv", index=False)
print("\nSUBGROUPS (test)")
print(sg.drop(columns=["recall_ci_low", "recall_ci_high", "spec_ci_low", "spec_ci_high"])
      .round(3).to_string(index=False))

fig, ax = plt.subplots(2, 2, figsize=(11, 8))
for r, (tab, title) in enumerate([(sg_age, "age band"), (sg_sex, "gender")]):
    for c, (met, lo, hi) in enumerate([("recall", "recall_ci_low", "recall_ci_high"),
                                       ("specificity", "spec_ci_low", "spec_ci_high")]):
        a = ax[r, c]
        yerr = [np.clip(tab[met] - tab[lo], 0, None), np.clip(tab[hi] - tab[met], 0, None)]
        a.bar(tab["group"].astype(str), tab[met], yerr=yerr, capsize=4, color="steelblue")
        a.axhline(mt[met], color="red", ls="--", label=f"Overall {mt[met]:.2f}")
        a.set(ylim=(0, 1.05), title=f"{met.capitalize()} by {title} (95% Wilson CI)")
        for i, (n_pos, n_all) in enumerate(zip(tab["positives"], tab["n"])):
            a.text(i, 0.03, f"n={n_all}\n+={n_pos}", ha="center", fontsize=8, color="white")
        a.legend(loc="lower right")
savefig("05_subgroups_age_gender.png")

# ---------------------------------------------------- 14: feature importance
rng = np.random.default_rng(SEED)
base_pr = mt["pr_auc"]
perm = []
for f in FEATURES:
    drops = []
    for _ in range(5):
        Xp = X_test.copy()
        Xp[f] = rng.permutation(Xp[f].values)
        from sklearn.metrics import average_precision_score
        drops.append(base_pr - average_precision_score(y_test, model.predict_risk(Xp)))
    perm.append({"feature": f, "pr_auc_drop_mean": np.mean(drops), "pr_auc_drop_std": np.std(drops)})
perm = pd.DataFrame(perm).sort_values("pr_auc_drop_mean", ascending=False)

prep = model.pipeline.named_steps["features"]
rf = model.pipeline.named_steps["model"]
Xt_test = prep.transform(X_test)
cols = list(Xt_test.columns)


def base_feature(c):
    for f in FEATURES:
        if c == f or c.startswith(f + "_"):
            return f
    return c


imp = pd.DataFrame({"column": cols, "impurity_importance": rf.feature_importances_})
imp["feature"] = imp["column"].map(base_feature)
imp_f = imp.groupby("feature")["impurity_importance"].sum().reset_index()
fi = perm.merge(imp_f, on="feature").sort_values("pr_auc_drop_mean", ascending=False)
fi.to_csv(REPORT_DIR / "phase6_feature_importance.csv", index=False)
print("\nFEATURE IMPORTANCE\n", fi.round(4).to_string(index=False))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
ax[0].barh(perm["feature"][::-1], perm["pr_auc_drop_mean"][::-1],
           xerr=perm["pr_auc_drop_std"][::-1], color="steelblue")
ax[0].set(title="Permutation importance (drop in test PR-AUC)", xlabel="PR-AUC drop")
s = imp_f.sort_values("impurity_importance")
ax[1].barh(s["feature"], s["impurity_importance"], color="seagreen")
ax[1].set(title="Random Forest impurity importance", xlabel="Importance (one-hot columns summed)")
savefig("08_feature_importance.png")

# ------------------------------------------------------------- 15: SHAP
shap_status = "not run"
try:
    import shap

    explainer = shap.TreeExplainer(rf)

    def pos_class(sv):
        if isinstance(sv, list):
            return np.asarray(sv[1])
        sv = np.asarray(sv)
        return sv[:, :, 1] if sv.ndim == 3 else sv

    ev = np.atleast_1d(explainer.expected_value)
    base_value = float(ev[1] if len(ev) > 1 else ev[0])

    sample_idx = np.random.default_rng(SEED).choice(len(X_test), size=1000, replace=False)
    Xs_all = Xt_test.iloc[sample_idx]
    t0 = time.perf_counter()
    explainer.shap_values(Xs_all.iloc[:20], check_additivity=False)
    per_row = (time.perf_counter() - t0) / 20
    n_use = int(min(len(Xs_all), max(100, 200 / max(per_row, 1e-3))))
    print(f"\nSHAP: {per_row:.2f}s/row -> explaining {n_use} random test rows")
    Xs = Xs_all.iloc[:n_use]
    sv = pos_class(explainer.shap_values(Xs, check_additivity=False))

    plt.figure(figsize=(8, 5))
    shap.summary_plot(sv, Xs, show=False)
    plt.title("SHAP summary (Random Forest raw score)")
    savefig("09_shap_summary.png")
    plt.figure(figsize=(7, 4.5))
    shap.summary_plot(sv, Xs, plot_type="bar", show=False)
    savefig("10_shap_bar.png")

    grp = pd.DataFrame(sv, columns=Xs.columns).T.groupby(lambda c: base_feature(c)).sum().T
    shap_imp = grp.abs().mean().sort_values(ascending=False).rename("mean_abs_shap").reset_index()
    shap_imp.columns = ["feature", "mean_abs_shap"]
    shap_imp.to_csv(REPORT_DIR / "phase6_shap_importance.csv", index=False)
    print(shap_imp.round(4).to_string(index=False))

    # Local explanations: nearest-miss FN, median-risk TP, highest-risk FP
    tf = t_full.copy()
    picks = {}
    fn_df = tf[masks["FN"]].sort_values("risk", ascending=False)
    tp_df = tf[masks["TP"]].sort_values("risk")
    fp_df = tf[masks["FP"]].sort_values("risk", ascending=False)
    if len(fn_df): picks["false_negative_nearest_miss"] = fn_df.index[0]
    if len(tp_df): picks["true_positive_median_risk"] = tp_df.index[len(tp_df) // 2]
    if len(fp_df): picks["false_positive_highest_risk"] = fp_df.index[0]
    for name, ix in picks.items():
        row = Xt_test.loc[[ix]]
        sv1 = pos_class(explainer.shap_values(row, check_additivity=False))[0]
        exp = shap.Explanation(values=sv1, base_values=base_value, data=row.values[0],
                               feature_names=cols)
        plt.figure(figsize=(8, 4.5))
        shap.plots.waterfall(exp, show=False)
        plt.title(f"{name} (risk {tf.loc[ix, 'risk']:.3f}, actual {int(tf.loc[ix, TARGET])})")
        savefig(f"11_shap_waterfall_{name}.png")
    shap_status = f"ok ({n_use} rows; values are in raw Random Forest score units, before calibration)"
except Exception as e:  # SHAP is optional; report honestly if it fails
    shap_status = f"failed: {type(e).__name__}: {e}"
print("SHAP status:", shap_status)

# --------------------------------------------------------- markdown report
age_ok = sg_age[sg_age.positives >= 30]
rec_gap_age = float(age_ok.recall.max() - age_ok.recall.min())
rec_gap_sex = float(abs(sg_sex.recall.iloc[0] - sg_sex.recall.iloc[1]))
report = [
    "# Phase 6: evaluation on the untouched original-only test set\n",
    f"> {DISCLAIMER}\n",
    f"Model: `{model.metadata.get('selected')}` | operating threshold {thr:.4f} "
    f"(chosen on validation in Phase 5) | test rows {len(test):,}, positives {int(y_test.sum()):,}\n",
    "## Validation vs test\n", md(cmp_df),
    f"\nBootstrap 95% CIs use 500 resamples of the test set.\n",
    "## Calibration (test, fixed risk bins)\n", md(cal_t),
    f"\nCalibration-in-the-large: mean predicted {p_test.mean():.4f} vs observed {y_test.mean():.4f}.\n",
    "## Error analysis (test)\n", md(err.round(2)),
    "\n### Recall by HbA1c band\n", md(band.round(3)),
    "\n## Subgroups (test)\n",
    md(sg.drop(columns=["recall_ci_low", "recall_ci_high", "spec_ci_low", "spec_ci_high"])),
    f"\nRecall gap across age bands with >=30 positives: {rec_gap_age:.3f}; "
    f"between genders: {rec_gap_sex:.3f}.\n",
    "## Feature importance\n", md(fi), f"\nSHAP: {shap_status}\n",
    "## Limitations\n",
    "- Threshold was selected on validation data, so validation recall is slightly optimistic; "
    "test recall is the unbiased estimate for this dataset.",
    "- Data are a single, partly synthetic dataset with imputation artifacts; results may not "
    "transfer to any real population.",
    "- Glucose appears to be non-fasting, which limits the clinical meaning of the glucose features.",
    "- Small subgroups (very young patients, few positives) have wide uncertainty.",
    "- This is an educational risk-prediction tool, not a medical diagnostic system.",
]
(REPORT_DIR / "phase6_evaluation_report.md").write_text("\n".join(report), encoding="utf-8")
print(f"\nRecall gap across age bands (>=30 positives): {rec_gap_age:.3f}; gender gap: {rec_gap_sex:.3f}")
print("Saved report and figures.")
