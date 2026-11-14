import streamlit as st

import inference as inf
import ui

predictor = ui.require_predictor()
tm = predictor.card["test_metrics"]
ci = tm["bootstrap_95ci"]

st.title("Estimate diabetes risk from eight routine inputs")
st.markdown(
    '<p class="dr-lead">An educational machine-learning project. Enter age, BMI, HbA1c, blood '
    'glucose and a few health details to see an estimated risk, where it sits on a scale, and '
    'how far the model can be trusted.</p>', unsafe_allow_html=True)
if st.button("Estimate a risk", type="primary", icon=":material/stethoscope:"):
    st.switch_page("views/predict.py")

# Live example: the same strip the prediction page uses.
example = inf.SAMPLE_PATIENTS["borderline_middle_aged"]
res = predictor.predict(example)
st.markdown("#### What a result looks like")
ui.risk_strip(res["risk_probability"], predictor.threshold, res["risk_display"])
st.markdown(
    f'<p class="dr-small">Example: a {example["age"]}-year-old man with HbA1c '
    f'{example["HbA1c_level"]}%, blood glucose {example["blood_glucose_level"]} mg/dL and BMI '
    f'{example["bmi"]}. The marker shows the model\'s estimate; it is below the screening '
    f'threshold.</p>', unsafe_allow_html=True)

st.markdown("#### How it works")
c1, c2, c3 = st.columns(3)
c1.markdown("**1. You enter eight values.**  \nGender, age, hypertension, heart disease, smoking "
            "history, BMI, HbA1c and blood glucose.")
c2.markdown("**2. The model estimates a probability.**  \nA random forest trained on about 96,000 "
            "records, with probabilities calibrated against real, non-synthetic data.")
c3.markdown("**3. The estimate is compared with a screening threshold.**  \nAt or above "
            f"{ui.pct(predictor.threshold)} the result is flagged as higher risk. That threshold "
            "was chosen so the model catches about 90% of diabetic cases.")

st.markdown("#### How well it works")
st.markdown(f'<p class="dr-small">Measured on {tm["tp"] + tm["fn"] + tm["fp"] + tm["tn"]:,} '
            'held-out original records that were never used for training, tuning or choosing the '
            'threshold. This tests the model on one dataset; it is not clinical validation.</p>',
            unsafe_allow_html=True)
m = st.columns(4)
m[0].metric("Catches diabetic cases", ui.pct(tm["recall"]), border=True,
            help=f"Recall. 95% interval {ui.pct(ci['recall'][0])} to {ui.pct(ci['recall'][1])}.")
m[1].metric("Clears non-diabetic cases", ui.pct(tm["specificity"]), border=True,
            help=f"Specificity. 95% interval {ui.pct(ci['specificity'][0])} to "
                 f"{ui.pct(ci['specificity'][1])}.")
m[2].metric("Flags that are correct", ui.pct(tm["precision"]), border=True,
            help="Precision. About one in three flags is a false alarm.")
m[3].metric("Ranking quality (ROC-AUC)", f"{tm['roc_auc']:.3f}", border=True,
            help=f"95% interval {ci['roc_auc'][0]:.3f} to {ci['roc_auc'][1]:.3f}.")

left, right = st.columns(2)
with left:
    st.markdown("#### What this tool is")
    st.markdown("- A learning project on risk modelling and honest evaluation\n"
                "- A way to see how HbA1c, glucose, age and BMI relate to diabetes in one dataset\n"
                "- Open about its limits: see the performance and project pages")
with right:
    st.markdown("#### What this tool is not")
    st.markdown("- A diagnosis, or a replacement for a blood test\n"
                "- Clinically validated, or tested on real patients\n"
                "- Suitable for decisions about treatment or medication")

ui.note(ui.SHORT_DISCLAIMER)
