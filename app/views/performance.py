import altair as alt
import pandas as pd
import streamlit as st

import ui

predictor = ui.require_predictor()
card = predictor.card
tm = card["test_metrics"]
ci = tm["bootstrap_95ci"]
n_test = tm["tp"] + tm["fn"] + tm["fp"] + tm["tn"]

st.title("How well the model performs")
st.markdown(
    f'<p class="dr-lead">Every number on this page comes from {n_test:,} original records that '
    'were held back until the model was finished. Synthetic records are never used to score the '
    'model.</p>', unsafe_allow_html=True)
ui.note("These results describe one dataset. They do not show diagnostic accuracy or clinical "
        "validity.")

tab_sum, tab_curves, tab_groups, tab_why, tab_compare = st.tabs(
    ["Summary", "Curves and calibration", "Subgroups", "What drives it", "Model comparison"])

# ------------------------------------------------------------------- summary
with tab_sum:
    def interval(key):
        lo, hi = ci[key]
        return f"95% interval {lo:.3f} to {hi:.3f}"

    row1 = st.columns(4)
    row1[0].metric("Recall", ui.pct(tm["recall"]), border=True,
                   help="Share of diabetic records the model flagged. " + interval("recall"))
    row1[1].metric("Specificity", ui.pct(tm["specificity"]), border=True,
                   help="Share of non-diabetic records correctly left unflagged. "
                        + interval("specificity"))
    row1[2].metric("Precision", ui.pct(tm["precision"]), border=True,
                   help="Share of flagged records that were diabetic. " + interval("precision"))
    row1[3].metric("F1 score", f"{tm['f1']:.3f}", border=True,
                   help="Balance of recall and precision. " + interval("f1"))
    row2 = st.columns(4)
    row2[0].metric("Accuracy", ui.pct(tm["accuracy"]), border=True,
                   help="Misleading on its own: only 9% of records are diabetic. "
                        + interval("accuracy"))
    row2[1].metric("ROC-AUC", f"{tm['roc_auc']:.3f}", border=True, help=interval("roc_auc"))
    row2[2].metric("PR-AUC", f"{tm['pr_auc']:.3f}", border=True,
                   help="Ranking score that stays informative when the outcome is rare. "
                        + interval("pr_auc"))
    row2[3].metric("Brier score", f"{tm['brier']:.4f}", border=True,
                   help="Error of the probabilities; lower is better. " + interval("brier"))

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("#### Confusion matrix")
        order_x = ["Lower risk", "Higher risk"]
        order_y = ["Not diabetic", "Diabetic"]
        cm = pd.DataFrame([
            (order_y[0], order_x[0], tm["tn"]), (order_y[0], order_x[1], tm["fp"]),
            (order_y[1], order_x[0], tm["fn"]), (order_y[1], order_x[1], tm["tp"])],
            columns=["actual", "predicted", "count"])
        cm["share"] = cm["count"] / cm.groupby("actual")["count"].transform("sum")
        cm["label"] = cm.apply(lambda r: f"{r['count']:,}\n{r['share']:.1%}", axis=1)
        base = alt.Chart(cm).encode(
            x=alt.X("predicted:N", title="Model result", sort=order_x,
                    axis=alt.Axis(labelAngle=0, orient="bottom")),
            y=alt.Y("actual:N", title="Actual", sort=order_y, axis=alt.Axis(labelLimit=200)))
        heat = base.mark_rect().encode(
            color=alt.Color("share:Q", legend=None,
                            scale=alt.Scale(range=["#eef6f5", ui.TEAL], domain=[0, 1])),
            tooltip=["actual", "predicted", "count", alt.Tooltip("share:Q", format=".1%")])
        text = base.mark_text(fontSize=15, lineBreak="\n").encode(
            text="label:N",
            color=alt.condition(alt.datum.share > 0.5, alt.value("white"), alt.value(ui.INK)))
        ui.chart((heat + text).properties(height=230))
        st.caption("Percentages are within each row, so the bottom row shows recall. "
                   "\"Higher risk\" means at or above the screening threshold.")
    with right:
        st.markdown("#### What this means")
        st.markdown(
            f"- **{tm['fn']}** diabetic records were missed ({ui.pct(1 - tm['recall'])}).\n"
            f"- **{tm['fp']}** non-diabetic records were flagged, about "
            f"{ui.pct(1 - tm['precision'], 0)} of everything flagged.\n"
            "- The threshold favours catching cases over avoiding false alarms, which suits "
            "screening but means many flags need a follow-up test.")

    st.markdown("#### Validation and test agree")
    vt = ui.read_csv("reports/phase6_val_vs_test.csv")
    names = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
             "specificity": "Specificity", "f1": "F1 score", "roc_auc": "ROC-AUC",
             "pr_auc": "PR-AUC", "brier": "Brier score"}
    vt = vt[vt["metric"].isin(names)].copy()
    vt["Metric"] = vt["metric"].map(names)
    vt["Validation"] = vt["validation"].map("{:.3f}".format)
    vt["Test"] = vt["test"].map("{:.3f}".format)
    vt["Test 95% interval"] = vt.apply(
        lambda r: f"{r['test_ci_low']:.3f} to {r['test_ci_high']:.3f}", axis=1)
    ui.table(vt[["Metric", "Validation", "Test", "Test 95% interval"]])
    st.caption("The threshold was chosen on the validation records, so the test column is the "
               "fair one. Every validation value falls inside the test interval.")

# -------------------------------------------------------------------- curves
with tab_curves:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### ROC curve")
        ui.show_image("02_roc_curve.png")
    with c2:
        st.markdown("#### Precision-recall curve")
        ui.show_image("03_precision_recall_curve.png")
    st.markdown("#### Calibration: do the probabilities mean what they say?")
    st.markdown(
        "If the model says 30%, about 30 in 100 similar people should be diabetic. The "
        "calibration curve checks that on test records. It is close at both ends and "
        "**underestimates by roughly 2 to 5 points in the 5% to 40% range**.")
    c3, c4 = st.columns([3, 2], gap="large")
    with c3:
        ui.show_image("04_calibration.png")
    with c4:
        cal = ui.read_csv("reports/phase6_calibration_test.csv").rename(columns={
            "bin": "Predicted risk", "n": "Records", "mean_predicted": "Mean predicted",
            "observed_rate": "Observed rate", "positives": "Diabetic"})
        for col in ("Mean predicted", "Observed rate"):
            cal[col] = cal[col].map("{:.1%}".format)
        ui.table(cal)

# ----------------------------------------------------------------- subgroups
with tab_groups:
    st.markdown("A model can look fine overall and still work worse for some people. These "
                "charts split the test records by age and gender. Bars show the result; the "
                "black line is a 95% confidence interval; the dashed line is the overall value.")
    c1, c2 = st.columns(2)
    dim = c1.radio("Split by", ["Age", "Gender"], horizontal=True)
    metric = c2.radio("Measure", ["Recall", "Specificity"], horizontal=True)
    sg = ui.read_csv("reports/phase6_subgroups_age_gender.csv")
    d = sg[sg["dimension"] == dim.lower()].copy()
    d["group"] = d["group"].astype(str)
    cols = {"Recall": ("recall", "recall_ci_low", "recall_ci_high"),
            "Specificity": ("specificity", "spec_ci_low", "spec_ci_high")}[metric]
    d["value"], d["lo"], d["hi"] = d[cols[0]], d[cols[1]], d[cols[2]]
    order = list(d["group"])
    x = alt.X("group:N", sort=order, title=dim + (" (years)" if dim == "Age" else ""),
              axis=alt.Axis(labelAngle=0))
    bars = alt.Chart(d).mark_bar(color=ui.TEAL, opacity=.85).encode(
        x=x, y=alt.Y("value:Q", title=metric, scale=alt.Scale(domain=[0, 1]),
                     axis=alt.Axis(format="%")),
        tooltip=[alt.Tooltip("group:N", title=dim), alt.Tooltip("n:Q", title="Records"),
                 alt.Tooltip("positives:Q", title="Diabetic"),
                 alt.Tooltip("value:Q", title=metric, format=".1%")])
    whisk = alt.Chart(d).mark_rule(color=ui.INK, strokeWidth=2).encode(x=x, y="lo:Q", y2="hi:Q")
    overall = alt.Chart(pd.DataFrame({"y": [tm[cols[0]]]})).mark_rule(
        color=ui.CORAL, strokeDash=[6, 4], strokeWidth=2).encode(y="y:Q")
    ui.chart((bars + whisk + overall).properties(height=330))

    show = d[["group", "n", "positives", "recall", "specificity", "precision", "fn", "fp"]].copy()
    show.columns = ["Group", "Records", "Diabetic", "Recall", "Specificity", "Precision",
                    "Missed", "False alarms"]
    for col in ("Recall", "Specificity", "Precision"):
        show[col] = show[col].map("{:.1%}".format)
    ui.table(show)
    st.markdown(
        "- **Gender:** recall is about the same for women and men.\n"
        "- **Age:** recall rises with age and is lowest for the youngest groups, where there are "
        "very few diabetic records, so those estimates are uncertain (see the wide line for "
        "ages 0 to 18).\n"
        "- Specificity falls with age, so older people get more false alarms.")

# -------------------------------------------------------------------- drivers
with tab_why:
    st.markdown("#### Which inputs matter most")
    st.markdown("Shuffling one input at a time and measuring how much the model's PR-AUC drops "
                "shows how much it relies on that input.")
    imp = ui.read_csv("reports/phase6_feature_importance.csv")
    imp["Input"] = imp["feature"].map(ui.FEATURE_LABELS)
    order = list(imp.sort_values("pr_auc_drop_mean", ascending=False)["Input"])
    bars = alt.Chart(imp).mark_bar(color=ui.TEAL).encode(
        y=alt.Y("Input:N", sort=order, title=None),
        x=alt.X("pr_auc_drop_mean:Q", title="Drop in PR-AUC when shuffled"),
        tooltip=["Input", alt.Tooltip("pr_auc_drop_mean:Q", format=".3f", title="PR-AUC drop")])
    ui.chart(bars.properties(height=300))
    st.markdown("HbA1c and blood glucose dominate, followed by age and BMI. Smoking history, "
                "hypertension, gender and heart disease add comparatively little.")
    st.markdown("#### How each value pushes a prediction (SHAP)")
    st.markdown("Each dot is one test record. Position shows whether that value raised or "
                "lowered the model's score; colour shows whether the value was high or low.")
    ui.show_image("09_shap_summary.png")
    with st.expander("Who gets missed and who gets false alarms"):
        ui.show_image("07_error_analysis.png")
        st.markdown(
            "Missed cases tend to have HbA1c between 5.7% and 6.4% and fewer other risk "
            "factors. False alarms look like real cases: older, higher BMI, more hypertension "
            "and heart disease. Some may be undiagnosed diabetes that the labels do not capture.")

# ----------------------------------------------------------------- comparison
with tab_compare:
    st.markdown("#### Tuned candidates")
    st.markdown("Chosen on validation PR-AUC. Thresholds were set to reach about 90% recall for "
                "each candidate, so the other columns are comparable.")
    c5 = ui.read_csv("reports/phase5_candidates.csv")
    t5 = pd.DataFrame({
        "Model": c5["model"], "Training data": c5["train_variant"].map(
            {"original": "Original only", "augmented": "Original + synthetic"}),
        "PR-AUC": c5["val_pr_auc"].map("{:.3f}".format),
        "ROC-AUC": c5["val_roc_auc"].map("{:.3f}".format),
        "Brier (calibrated)": c5["val_brier_cal"].map("{:.4f}".format),
        "Recall": c5["recall"].map("{:.1%}".format),
        "Precision": c5["precision"].map("{:.1%}".format),
        "Specificity": c5["specificity"].map("{:.1%}".format)})
    ui.table(t5)
    st.caption("Random forest with synthetic records reached the best ranking scores and "
               "precision at the same recall, so it was selected.")
    st.markdown("#### First-round baselines (untuned, threshold 0.5)")
    p4 = ui.read_csv("reports/phase4_validation_results.csv")
    p4 = p4[p4["features"] == "base"].sort_values("pr_auc", ascending=False)
    t4 = pd.DataFrame({
        "Model": p4["model"], "Training data": p4["train_variant"].map(
            {"original": "Original only", "augmented": "Original + synthetic"}),
        "PR-AUC": p4["pr_auc"].map("{:.3f}".format),
        "ROC-AUC": p4["roc_auc"].map("{:.3f}".format),
        "Recall": p4["recall"].map("{:.1%}".format),
        "Precision": p4["precision"].map("{:.1%}".format),
        "Training time (s)": p4["fit_seconds"].map("{:.1f}".format)})
    ui.table(t4)
    st.caption("At a 0.5 threshold, adding synthetic records raised recall by 12 to 18 points "
               "but cut precision sharply. The final model uses calibration and a tuned "
               "threshold instead, so the two rounds are not directly comparable.")
