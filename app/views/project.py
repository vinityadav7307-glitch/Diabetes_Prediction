import pandas as pd
import streamlit as st

import ui

predictor = ui.require_predictor()
card = predictor.card
td = card["training_data"]
tm, vm = card["test_metrics"], card["validation_metrics"]

st.title("How this project was built")
st.markdown(
    '<p class="dr-lead">The goal was an honest end-to-end machine-learning project: understand '
    'the data, avoid shortcuts that inflate scores, evaluate on records the model never saw, '
    'and say clearly what the result does and does not mean.</p>', unsafe_allow_html=True)

st.header("The data")
c = st.columns(4)
c[0].metric("Records in the file", "125,234", border=True)
c[1].metric("Original records", "96,146", border=True)
c[2].metric("Synthetic records", "29,088", border=True)
c[3].metric("Diabetic among originals", "8.8%", border=True)
st.markdown(
    "Each record has gender, age, hypertension, heart disease, smoking history, BMI, HbA1c "
    "and blood glucose, plus the label (diabetic or not). About a quarter of the records are "
    "synthetic, and **every synthetic record is labelled diabetic**. That creates two traps "
    "this project avoids:")
st.markdown(
    "- The flag marking a record as synthetic would let a model score well by recognising "
    "fakes. It is never used as an input.\n"
    "- Scoring on a mix of real and synthetic records would overstate real-world performance. "
    "All validation and test records are original.")

st.header("The method")
steps = [
    ("Audit the data", "Checked missing values, duplicates, ranges and the synthetic flag."),
    ("Clean it", "Removed 2,084 duplicates and 18 records with gender \"Other\" (too few to "
                 "model). 123,132 records remained."),
    ("Split by source", f"Original records were split 70/15/15 into training "
                        f"({td['original_train_rows']:,}), validation and test (14,420 each), "
                        "stratified by label. Synthetic records could only join training."),
    ("Compare models", "Logistic regression, decision tree, random forest, gradient boosting "
                       "and histogram gradient boosting, each trained with and without "
                       "synthetic records."),
    ("Tune and calibrate", "Cross-validated random search, then calibration so the "
                           "probabilities match observed rates in real records."),
    ("Choose a threshold", "Picked on validation data only: the highest cut-off that still "
                           "catches at least 90% of diabetic cases."),
    ("Test once", "Evaluated the finished model on the untouched test records."),
    ("Package", "Saved the preprocessing, model, calibrator and threshold as one file with a "
                "checksum, and tested that predictions match training exactly."),
]
for i, (title, text) in enumerate(steps, 1):
    st.markdown(f"**{i}. {title}.** {text}")

st.header("The chosen model")
st.markdown(
    f"A **random forest** trained on original plus synthetic records, with isotonic "
    f"calibration and a screening threshold of **{ui.pct(predictor.threshold)}**. It had the "
    "best validation PR-AUC (a ranking score suited to rare outcomes) among the tuned "
    "candidates, and the best calibration.")
rows = [("PR-AUC", vm["val_pr_auc"], tm["pr_auc"]), ("ROC-AUC", vm["val_roc_auc"], tm["roc_auc"]),
        ("Recall", vm["recall"], tm["recall"]), ("Precision", vm["precision"], tm["precision"]),
        ("Specificity", vm["specificity"], tm["specificity"])]
ui.table(pd.DataFrame(rows, columns=["Metric", "Validation", "Test"]).assign(
    Validation=lambda d: d["Validation"].map("{:.3f}".format),
    Test=lambda d: d["Test"].map("{:.3f}".format)))
st.caption("Validation and test agree closely, so the model is not tuned to the validation "
           "records. The page on model performance has the details.")

with st.expander("Why include synthetic records at all?"):
    st.markdown(
        "Adding them raised recall and ranking scores for the random forest, but they all "
        "describe diabetic people, so they also shift the model's idea of how common diabetes "
        "is (35% in training versus 8.8% in the original data). Calibration on original "
        "records corrects that shift. The comparison is on the model comparison tab of the "
        "performance page.")
with st.expander("What the data cannot tell us"):
    for item in card["limitations"]:
        st.markdown(f"- {item}")
