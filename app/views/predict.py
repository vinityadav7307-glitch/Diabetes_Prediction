import streamlit as st

import inference as inf
import ui

predictor = ui.require_predictor()
schema = predictor.card["input_schema"]
ranges = schema["training_ranges"]

SMOKING = {
    "Never smoked": "never",
    "Former smoker": "former",
    "Current smoker": "current",
    "Not a current smoker": "not current",
    "Has smoked (current status unknown)": "ever",
    "No information": "No Info",
}
SMOKING_REVERSE = {v: k for k, v in SMOKING.items()}
EXAMPLES = {
    "Enter my own values": None,
    "Young adult, normal markers": "low_risk_young_adult",
    "Middle-aged, borderline markers": "borderline_middle_aged",
    "Older adult, raised HbA1c and glucose": "elevated_markers_with_comorbidities",
    "Older adult with several risk factors": "high_risk_older_adult",
}
DEFAULTS = {"f_gender": "Female", "f_age": 45, "f_ht": "No", "f_hd": "No",
            "f_smoke": "Never smoked", "f_bmi": 27.0, "f_hba1c": 5.5, "f_glucose": 110}
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)


def load_example() -> None:
    sample = EXAMPLES[st.session_state["example_choice"]]
    if sample is None:
        return
    st.session_state.pop("prediction", None)  # an old estimate must not sit beside new values
    p = inf.SAMPLE_PATIENTS[sample]
    st.session_state.update(
        f_gender=p["gender"], f_age=int(p["age"]), f_ht="Yes" if p["hypertension"] else "No",
        f_hd="Yes" if p["heart_disease"] else "No", f_smoke=SMOKING_REVERSE[p["smoking_history"]],
        f_bmi=float(p["bmi"]), f_hba1c=float(p["HbA1c_level"]),
        f_glucose=int(p["blood_glucose_level"]))


st.title("Check a diabetes risk estimate")
ui.note("Educational tool. The result is a statistical estimate from one dataset, not a "
        "diagnosis. Only a blood test interpreted by a healthcare professional can diagnose "
        "diabetes. Nothing you enter is stored.")

st.selectbox("Start from an example", list(EXAMPLES), key="example_choice",
             on_change=load_example,
             help="Fills the form with a made-up profile so you can see how the estimate "
                  "changes. You can edit any value afterwards.")

with st.expander("Need help with units or BMI?"):
    t1, t2, t3 = st.tabs(["BMI", "Blood glucose", "HbA1c"])
    with t1:
        c1, c2 = st.columns(2)
        h = c1.number_input("Height (cm)", 100.0, 230.0, 170.0, 1.0, key="u_h")
        w = c2.number_input("Weight (kg)", 20.0, 300.0, 70.0, 0.5, key="u_w")
        st.markdown(f"**BMI: {w / (h / 100) ** 2:.1f}**")
    with t2:
        mmol = st.number_input("Blood glucose in mmol/L", 2.0, 35.0, 6.0, 0.1, key="u_g")
        st.markdown(f"**{mmol * 18.016:.0f} mg/dL**")
    with t3:
        ifcc = st.number_input("HbA1c in mmol/mol", 15.0, 140.0, 42.0, 1.0, key="u_a")
        st.markdown(f"**{ifcc / 10.929 + 2.15:.1f} %**")

with st.form("patient_form"):
    st.markdown("**About the person**")
    c1, c2, c3 = st.columns(3)
    c1.selectbox("Gender", schema["gender"], key="f_gender",
                 help="The model was trained on Female and Male records only.")
    c2.number_input("Age (years)", 0, 120, key="f_age", step=1)
    c3.selectbox("Smoking history", list(SMOKING), key="f_smoke")
    c4, c5 = st.columns(2)
    c4.radio("Hypertension (high blood pressure)", ["No", "Yes"], key="f_ht", horizontal=True)
    c5.radio("Heart disease", ["No", "Yes"], key="f_hd", horizontal=True)

    st.markdown("**Measurements**")
    c6, c7, c8 = st.columns(3)
    c6.number_input("BMI (kg/m²)", 10.0, 100.0, key="f_bmi", step=0.1, format="%.1f",
                    help=f"Training data covered {ranges['bmi'][0]:.0f} to {ranges['bmi'][1]:.0f}.")
    c7.number_input("HbA1c (%)", 3.0, 15.0, key="f_hba1c", step=0.1, format="%.1f",
                    help=f"Training data covered {ranges['HbA1c_level'][0]:.1f}% to "
                         f"{ranges['HbA1c_level'][1]:.1f}%. Outside that, the estimate is less "
                         "reliable.")
    c8.number_input("Blood glucose (mg/dL)", 50, 600, key="f_glucose", step=1,
                    help=f"Training data covered {ranges['blood_glucose_level'][0]:.0f} to "
                         f"{ranges['blood_glucose_level'][1]:.0f} mg/dL. Fasting status was not "
                         "recorded.")
    submitted = st.form_submit_button("Estimate risk", type="primary")

if submitted:
    ss = st.session_state
    record = {
        "gender": ss.f_gender, "age": ss.f_age, "hypertension": int(ss.f_ht == "Yes"),
        "heart_disease": int(ss.f_hd == "Yes"), "smoking_history": SMOKING[ss.f_smoke],
        "bmi": ss.f_bmi, "HbA1c_level": ss.f_hba1c, "blood_glucose_level": ss.f_glucose,
    }
    try:
        st.session_state["prediction"] = {"record": record, "result": predictor.predict(record)}
    except inf.InputValidationError as exc:
        st.session_state.pop("prediction", None)
        st.error("Some values need fixing before an estimate can be made:")
        for e in exc.errors:
            st.markdown(f"- **{e['field']}**: {e['message']}")

pred = st.session_state.get("prediction")
if pred is None:
    st.info("Fill in the form and select **Estimate risk**. Your estimate will appear here.")
else:
    r, rec = pred["result"], pred["record"]
    high = r["above_threshold"]
    st.markdown("## Your estimate")
    left, right = st.columns([2, 3], gap="large", vertical_alignment="center")
    with left:
        st.markdown(
            f'<div class="dr-result {"high" if high else ""}">'
            f'<div class="dr-class">Predicted class {1 if high else 0}: '
            f'{"higher risk" if high else "lower risk"}</div>'
            f'<div class="dr-prob">{ui.escape(r["risk_display"])}</div>'
            f'<div class="dr-sub">estimated probability of diabetes<br>'
            f'risk band: {r["risk_level"].replace("_", " ")}</div></div>',
            unsafe_allow_html=True)
    with right:
        st.markdown(f"**{r['interpretation']}**")
        for w in r["warnings"]:
            st.warning(w, icon=":material/warning:")
    ui.risk_strip(r["risk_probability"], r["decision_threshold"], r["risk_display"])

    with st.expander("Where your inputs sit", expanded=True):
        band = ui.hba1c_strip(rec["HbA1c_level"])
        st.markdown(f"Your HbA1c of **{rec['HbA1c_level']:.1f}%** is {band} (American Diabetes "
                    f"Association reference ranges). Your BMI of **{rec['bmi']:.1f}** is "
                    f"{ui.bmi_category(rec['bmi'])} (WHO categories). Reference ranges describe "
                    "laboratory results and do not replace a clinician's assessment.")

    with st.expander("How to read this estimate"):
        st.markdown(
            f"- **Class 1** means the estimate is at or above the screening threshold of "
            f"{ui.pct(r['decision_threshold'])}; **class 0** means below it. Neither is a "
            "diagnosis.\n"
            "- The probability is calibrated to one partly synthetic dataset in which about "
            "9% of original records were diabetic. A real population can differ a lot.\n"
            "- In testing, the model missed about 9% of diabetic cases and about one in three "
            "flagged people were not diabetic.\n"
            "- Very high or very low values are shown as >99.9% or <0.1% because the model "
            "cannot be that certain.\n"
            "- Mid-range estimates (5% to 40%) tended to be a little too low on test data.")
    ui.note(inf.DISCLAIMER)
