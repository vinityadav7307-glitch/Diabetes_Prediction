import pandas as pd
import streamlit as st

import inference as inf
import ui

predictor = ui.require_predictor()
card = predictor.card
libs = card["library_versions"]

st.title("About this project")
st.markdown(
    '<p class="dr-lead">Diabetes Risk Explorer is a student machine-learning project that '
    'takes a dataset from exploration to a working web app, with the emphasis on honest '
    'evaluation rather than headline scores.</p>', unsafe_allow_html=True)

st.header("Important limits")
ui.note(inf.DISCLAIMER)
st.markdown(
    "- It cannot diagnose diabetes. Diagnosis needs laboratory testing interpreted by a "
    "clinician.\n"
    "- It was built and tested on a single partly synthetic dataset, never on real patients "
    "in a clinical setting.\n"
    "- Do not use it to decide about treatment, medication or whether to seek care. If you "
    "are worried about your health, or have symptoms such as extreme thirst, frequent "
    "urination or unexplained weight loss, contact a healthcare professional.")

st.header("What it is made with")
ui.table(pd.DataFrame([
    ("Data and modelling", "Python, pandas, NumPy, scikit-learn"),
    ("Explanations", "SHAP"),
    ("App", "Streamlit and Altair"),
    ("Optional API", "FastAPI, with the same validation as this app"),
    ("Model file", "Saved with Joblib, checked against a SHA-256 checksum on load"),
], columns=["Part", "Tools"]))

st.header("The model in this app")
c = st.columns(3)
c[0].metric("Version", card["model_version"], border=True)
c[1].metric("Screening threshold", ui.pct(predictor.threshold), border=True)
c[2].metric("Built with scikit-learn", libs["scikit-learn"], border=True)
st.markdown(f"- Algorithm: {card['algorithm']}\n"
            f"- Calibration: {card['calibration']}\n"
            f"- Threshold rule: {card['threshold_rule']}\n"
            f"- Intended use: {card['intended_use']}")

st.header("Run it yourself")
st.code("pip install -r requirements.txt\n"
        "streamlit run app/streamlit_app.py", language="bash")
st.caption("The project folder also holds the notebooks and scripts for each step, the "
           "evaluation reports and the model card.")
