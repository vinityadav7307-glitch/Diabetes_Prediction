import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import ui

st.title("Explore the data")
st.markdown(
    '<p class="dr-lead">The cleaned dataset behind the model. Charts default to original '
    'records only, because the synthetic records are all labelled diabetic and would make '
    'diabetes look three times as common as it is.</p>', unsafe_allow_html=True)

df_all = ui.read_csv("data/processed/diabetes_clean.csv")
scope = st.radio("Records to show", ["Original records only", "Original and synthetic"],
                 horizontal=True)
df = df_all if scope == "Original and synthetic" else df_all[df_all["is_synthetic"] == 0]
df = df.assign(label=df["diabetes"].map({0: "Not diabetic", 1: "Diabetic"}))
if scope == "Original and synthetic":
    st.warning("Synthetic records are all labelled diabetic, so prevalence and every "
               "relationship below is distorted in this view.", icon=":material/warning:")

LABEL_COLORS = alt.Scale(domain=["Not diabetic", "Diabetic"], range=[ui.TEAL, ui.CORAL])
NUMERIC = {"Age (years)": "age", "BMI": "bmi", "HbA1c (%)": "HbA1c_level",
           "Blood glucose (mg/dL)": "blood_glucose_level"}

tab_over, tab_dist, tab_factors, tab_rel, tab_quality = st.tabs(
    ["Overview", "Distributions", "Risk factors", "Relationships", "Data quality"])

# ------------------------------------------------------------------ overview
with tab_over:
    m = st.columns(4)
    m[0].metric("Records", f"{len(df):,}", border=True)
    m[1].metric("Diabetic", ui.pct(df["diabetes"].mean()), border=True)
    m[2].metric("Median age", f"{df['age'].median():.0f}", border=True)
    m[3].metric("Median BMI", f"{df['bmi'].median():.1f}", border=True)

    st.markdown("#### Where the diabetic records come from")
    comp = (df_all.assign(source=df_all["is_synthetic"].map({0: "Original", 1: "Synthetic"}),
                          label=df_all["diabetes"].map({0: "Not diabetic", 1: "Diabetic"}))
            .groupby(["source", "label"]).size().rename("records").reset_index())
    bars = alt.Chart(comp).mark_bar().encode(
        y=alt.Y("source:N", title=None, sort=["Original", "Synthetic"]),
        x=alt.X("records:Q", title="Records", stack="zero"),
        color=alt.Color("label:N", scale=LABEL_COLORS, title=None),
        tooltip=["source", "label", alt.Tooltip("records:Q", format=",")])
    ui.chart(bars.properties(height=150))
    st.caption("Every synthetic record is diabetic. Original records are about 9% diabetic. "
               "That is why the synthetic flag is never given to the model and why all "
               "scoring uses original records.")

# -------------------------------------------------------------- distributions
with tab_dist:
    choice = st.selectbox("Measurement", list(NUMERIC))
    col = NUMERIC[choice]
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("#### How values are spread")
        edges = np.linspace(df[col].min(), df[col].max(), 41)
        rows = []
        for lab, g in df.groupby("label"):
            dens, _ = np.histogram(g[col], bins=edges, density=True)
            rows += [{"label": lab, "x0": edges[i], "x1": edges[i + 1], "density": dens[i]}
                     for i in range(len(dens))]
        hist = alt.Chart(pd.DataFrame(rows)).mark_bar(opacity=.6).encode(
            x=alt.X("x0:Q", title=choice), x2="x1:Q",
            y=alt.Y("density:Q", title="Share of group", axis=alt.Axis(labels=False)),
            color=alt.Color("label:N", scale=LABEL_COLORS, title=None),
            tooltip=["label", alt.Tooltip("x0:Q", format=".1f", title="From"),
                     alt.Tooltip("x1:Q", format=".1f", title="To")])
        ui.chart(hist.properties(height=300))
        st.caption("Each group is scaled to the same total so the shapes can be compared.")
    with c2:
        st.markdown("#### Diabetes rate by value")
        binned = pd.qcut(df[col], 10, duplicates="drop")
        rate = (df.groupby(binned, observed=True)["diabetes"].agg(["mean", "size"])
                .reset_index().rename(columns={col: "range", "mean": "rate", "size": "records"}))
        rate["from_"] = rate["range"].map(lambda i: i.left)
        rate["range"] = rate["range"].map(lambda i: f"{i.left:.1f} to {i.right:.1f}")
        bars = alt.Chart(rate).mark_bar(color=ui.CORAL, opacity=.85).encode(
            x=alt.X("range:N", sort=alt.EncodingSortField("from_"), title=choice,
                    axis=alt.Axis(labelAngle=-40)),
            y=alt.Y("rate:Q", title="Diabetic share", axis=alt.Axis(format="%")),
            tooltip=["range", alt.Tooltip("rate:Q", format=".1%"),
                     alt.Tooltip("records:Q", format=",")])
        ui.chart(bars.properties(height=300))
        st.caption("Ten groups with equal numbers of records.")

# ------------------------------------------------------------------- factors
with tab_factors:
    st.markdown("#### Diabetes rate by group")
    age_band = pd.cut(df["age"], [0, 18, 30, 45, 60, 75, 100], include_lowest=True,
                      labels=["0-18", "18-30", "30-45", "45-60", "60-75", "75-80"])
    groups = {
        "Age band": age_band.astype(str),
        "Gender": df["gender"],
        "Smoking history": df["smoking_history"],
        "Hypertension": df["hypertension"].map({0: "No", 1: "Yes"}),
        "Heart disease": df["heart_disease"].map({0: "No", 1: "Yes"}),
    }
    items = list(groups.items())
    for i in range(0, len(items), 2):
        cols = st.columns(2, gap="large")
        for slot, (name, series) in zip(cols, items[i:i + 2]):
            with slot:
                agg = (df.groupby(series.values)["diabetes"].agg(["mean", "size"])
                       .reset_index().rename(columns={"index": "group", "mean": "rate",
                                                      "size": "records"}))
                agg.columns = ["group", "rate", "records"]
                bars = alt.Chart(agg).mark_bar(color=ui.TEAL, opacity=.85).encode(
                    x=alt.X("group:N", title=name, axis=alt.Axis(labelAngle=-25)),
                    y=alt.Y("rate:Q", title="Diabetic share", axis=alt.Axis(format="%")),
                    tooltip=["group", alt.Tooltip("rate:Q", format=".1%"),
                             alt.Tooltip("records:Q", format=",")])
                ui.chart(bars.properties(height=220))
    st.caption("Rates rise sharply with age, hypertension and heart disease. \"No Info\" for "
               "smoking has a low rate, so missing smoking information is itself a signal in "
               "this dataset.")

# -------------------------------------------------------------- relationships
with tab_rel:
    st.markdown("#### HbA1c and blood glucose together")
    per_class = 1500
    sample = pd.concat([g.sample(min(per_class, len(g)), random_state=42)
                        for _, g in df.groupby("label")])
    jitter = np.random.default_rng(1)
    sample = sample.assign(HbA1c_jitter=sample["HbA1c_level"] + jitter.normal(0, 0.04, len(sample)))
    scatter = alt.Chart(sample).mark_circle(size=26, opacity=.45).encode(
        x=alt.X("HbA1c_jitter:Q", title="HbA1c (%)", scale=alt.Scale(zero=False)),
        y=alt.Y("blood_glucose_level:Q", title="Blood glucose (mg/dL)", scale=alt.Scale(zero=False)),
        color=alt.Color("label:N", scale=LABEL_COLORS, title=None),
        tooltip=["label", "age", "bmi", "HbA1c_level", "blood_glucose_level"])
    ui.chart(scatter.properties(height=360))
    st.caption("A sample of up to 1,500 records per group, so the rarer diabetic group stays "
               "visible. HbA1c is nudged slightly sideways because it takes only 39 distinct "
               "values.")

    st.markdown("#### Correlations")
    cols = ["age", "bmi", "HbA1c_level", "blood_glucose_level", "hypertension",
            "heart_disease", "diabetes"]
    names = {"age": "Age", "bmi": "BMI", "HbA1c_level": "HbA1c", "blood_glucose_level": "Glucose",
             "hypertension": "Hypertension", "heart_disease": "Heart disease",
             "diabetes": "Diabetes"}
    corr = df[cols].corr().rename(index=names, columns=names)
    long = corr.reset_index().melt("index", var_name="other", value_name="r")
    long["label"] = long["r"].map("{:.2f}".format)
    base = alt.Chart(long).encode(
        x=alt.X("other:N", title=None, sort=list(names.values()), axis=alt.Axis(labelAngle=-35)),
        y=alt.Y("index:N", title=None, sort=list(names.values())))
    heat = base.mark_rect().encode(
        color=alt.Color("r:Q", legend=None, scale=alt.Scale(domain=[-1, 0, 1],
                        range=[ui.CORAL, "#f4f6f7", ui.TEAL])),
        tooltip=["index", "other", alt.Tooltip("r:Q", format=".2f")])
    text = base.mark_text(fontSize=12).encode(
        text="label:N", color=alt.condition(alt.datum.r > 0.6, alt.value("white"),
                                            alt.value(ui.INK)))
    ui.chart((heat + text).properties(height=380))
    st.caption("Correlation measures straight-line association only. Blood glucose and HbA1c "
               "relate most strongly to diabetes here, as expected.")

# -------------------------------------------------------------------- quality
with tab_quality:
    st.markdown("Problems found in the data and what was done about them.")
    orig = df_all[df_all["is_synthetic"] == 0]
    low_a1c = int(((orig["diabetes"] == 1) & (orig["HbA1c_level"] < 5.7)).sum())
    issues = pd.DataFrame([
        ("Synthetic records", "29,088 in the file, 27,004 after cleaning",
         "All labelled diabetic. Never a model input; used for training only, never for scoring."),
        ("Duplicate records", "1,049 exact; 2,084 removed in total",
         "Removed, keeping real records. The extra 1,035 were synthetic copies of real diabetic "
         "records apart from the flag."),
        ("Gender \"Other\"", "18 records",
         "Removed. Too few to learn from or test, so the app supports Female and Male only."),
        ("BMI exactly 27.32", f"{int((df_all['bmi'].round(2) == 27.32).sum()):,} records",
         "Looks like a filled-in average. Kept as an ordinary value."),
        ("Smoking history \"No Info\"", f"{int((df_all['smoking_history'] == 'No Info').sum()):,} records",
         "Kept as its own category because its diabetes rate differs from the others."),
        ("Age under 1 year", f"{int((df_all['age'] < 1).sum()):,} records",
         "Valid infant records, kept."),
        ("Glucose timing", "Fasting status not recorded",
         "Many non-diabetic records have glucose above 125 mg/dL, so glucose alone is not a "
         "clean marker here."),
        ("Labels follow HbA1c closely", f"{low_a1c} diabetic original records with HbA1c below 5.7%",
         "Helps scores in this dataset, but real-world labels are messier."),
    ], columns=["Issue", "How much", "What was done"])
    ui.table(issues)
