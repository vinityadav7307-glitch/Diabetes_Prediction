"""Shared UI helpers: styling, cached loaders and the reference-range strip.

The app calls the saved model directly through src/inference.py (no HTTP hop),
so it deploys as a single Streamlit Community Cloud app. The FastAPI backend
from Phase 7 is optional and not required here.
"""
from __future__ import annotations

import math
import sys
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import inference as inf  # noqa: E402

APP_NAME = "Diabetes Risk Explorer"
FIG_DIR = ROOT / "reports" / "figures" / "phase6"

INK = "#1b2a33"
TEAL, TEAL_SOFT = "#0e7c7b", "#cfe8e5"
AMBER_SOFT = "#f3e0ae"
CORAL, CORAL_MID = "#c8452f", "#efb3a5"

FEATURE_LABELS = {
    "HbA1c_level": "HbA1c", "blood_glucose_level": "Blood glucose", "age": "Age",
    "bmi": "BMI", "smoking_history": "Smoking history", "hypertension": "Hypertension",
    "gender": "Gender", "heart_disease": "Heart disease",
}

SHORT_DISCLAIMER = ("Educational tool, not a medical diagnosis. It cannot tell you whether you "
                    "have diabetes. Talk to a healthcare professional about your health.")

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,500;6..72,600&display=swap');

[data-testid="stMainBlockContainer"], .block-container {{ max-width: 1100px; padding-top: 2rem; }}
[data-testid="stMain"] h1, [data-testid="stMain"] h2, [data-testid="stMain"] h3 {{
  font-family: 'Newsreader', Georgia, 'Times New Roman', serif; letter-spacing: -0.01em; }}
[data-testid="stMain"] h1 {{ font-size: clamp(1.85rem, 4.4vw, 2.8rem); line-height: 1.14;
  font-weight: 600; max-width: 30ch; padding-bottom: .5rem; }}
[data-testid="stMain"] h2 {{ font-weight: 600; margin-top: 1.2rem; }}

.dr-lead {{ font-size: 1.12rem; line-height: 1.55; max-width: 64ch; opacity: .9; }}
.dr-note {{ border-left: 4px solid #e0a526; background: rgba(224,165,38,.13);
  padding: .7rem 1rem; border-radius: 0 6px 6px 0; font-size: .93rem; line-height: 1.5; }}
.dr-small {{ font-size: .88rem; opacity: .78; line-height: 1.5; margin-bottom: .8rem; }}
.dr-footer {{ margin-top: 3rem; padding-top: 1rem; border-top: 1px solid rgba(128,128,128,.3);
  font-size: .82rem; opacity: .75; }}

.dr-result {{ border: 1px solid rgba(128,128,128,.32); border-top: 6px solid {TEAL};
  border-radius: 8px; padding: 1.1rem 1.3rem; }}
.dr-result.high {{ border-top-color: {CORAL}; }}
.dr-class {{ font-weight: 600; font-size: 1.05rem; }}
.dr-prob {{ font-family: 'Newsreader', Georgia, serif; font-weight: 600; line-height: 1.05;
  font-size: clamp(2.5rem, 8vw, 3.6rem); margin: .35rem 0 .2rem; }}
.dr-sub {{ font-size: .9rem; opacity: .78; }}

.dr-strip {{ position: relative; margin: 2.8rem .2rem 2.6rem; }}
.dr-bar {{ display: flex; height: 26px; border-radius: 6px; overflow: hidden; }}
.dr-zone {{ display: flex; align-items: center; justify-content: center; overflow: hidden;
  font-size: .74rem; color: {INK}; white-space: nowrap; }}
.dr-zone span {{ overflow: hidden; text-overflow: ellipsis; padding: 0 3px; }}
.dr-zone.dark {{ color: #fff; }}
.dr-zone .short {{ display: none; }}
.dr-tick {{ position: absolute; top: calc(100% + 5px); font-size: .76rem; opacity: .8;
  white-space: nowrap; }}
.dr-pin {{ position: absolute; top: -13px; width: 0; height: 0; }}
.dr-pin::after {{ content: ""; position: absolute; left: -7px; top: 0; border-left: 7px solid transparent;
  border-right: 7px solid transparent; border-top: 11px solid currentColor; }}
.dr-flag {{ position: absolute; left: 0; bottom: 5px; white-space: nowrap; font-weight: 600;
  font-size: .92rem; }}
@media (max-width: 640px) {{
  .dr-zone {{ font-size: .66rem; }} .dr-tick {{ font-size: .68rem; }}
  .dr-zone .full {{ display: none; }} .dr-zone .short {{ display: inline; }}
}}
</style>
"""


# ------------------------------------------------------------------- plumbing
def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading model...")
def get_predictor() -> inf.DiabetesRiskPredictor:
    return inf.load_predictor()


def require_predictor() -> inf.DiabetesRiskPredictor:
    """Return the cached predictor or show a clear error and stop the page."""
    try:
        return get_predictor()
    except inf.ModelLoadError as exc:
        st.error("The model could not be loaded, so predictions are unavailable.")
        st.caption(f"Details: {exc}")
        st.stop()


@st.cache_data(show_spinner=False)
def read_csv(rel_path: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / rel_path)


def chart(c: alt.Chart | alt.LayerChart) -> None:
    """Render an Altair chart at full width (works across Streamlit versions)."""
    c = c.configure_axis(labelFontSize=12, titleFontSize=12, gridColor="rgba(128,128,128,.22)"
                         ).configure_view(strokeWidth=0).configure_legend(labelFontSize=12)
    try:
        st.altair_chart(c, width="stretch")
    except TypeError:
        st.altair_chart(c, use_container_width=True)


def show_image(name: str, caption: str | None = None) -> None:
    path = FIG_DIR / name
    if not path.exists():
        st.caption(f"Figure {name} is not available.")
        return
    try:
        st.image(str(path), caption=caption, width="stretch")
    except TypeError:
        st.image(str(path), caption=caption, use_column_width=True)


def table(df: pd.DataFrame, **kwargs) -> None:
    try:
        st.dataframe(df, hide_index=True, width="stretch", **kwargs)
    except TypeError:
        st.dataframe(df, hide_index=True, use_container_width=True, **kwargs)


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def note(text: str) -> None:
    st.markdown(f'<div class="dr-note">{escape(text)}</div>', unsafe_allow_html=True)


def sidebar_note() -> None:
    st.caption(SHORT_DISCLAIMER)
    try:
        st.caption(f"Model version {get_predictor().model_version}")
    except inf.ModelLoadError:
        st.caption("Model not loaded")


def footer() -> None:
    st.markdown('<div class="dr-footer">Diabetes Risk Explorer is an educational project and '
                'does not provide medical advice.</div>', unsafe_allow_html=True)


# ------------------------------------------------------ reference-range strip
def _strip(zones, ticks, pos, flag, aria) -> str:
    z = "".join(
        f'<div class="dr-zone{" dark" if dark else ""}" style="flex:{max(b - a, 1e-6):.5f};'
        f'background:{bg}"><span class="full">{escape(name)}</span>'
        f'<span class="short">{escape(short)}</span></div>'
        for a, b, name, bg, dark, short in zones)
    t = "".join(
        f'<span class="dr-tick" style="left:{p * 100:.2f}%;transform:translateX(-{p * 100:.2f}%)">'
        f'{escape(label)}</span>' for p, label in ticks)
    pin = (f'<div class="dr-pin" style="left:{pos * 100:.2f}%"><span class="dr-flag" '
           f'style="transform:translateX(-{pos * 100:.2f}%)">{escape(flag)}</span></div>')
    return (f'<div class="dr-strip" role="img" aria-label="{escape(aria)}">'
            f'<div class="dr-bar">{z}</div>{t}{pin}</div>')


def risk_strip(probability: float, threshold: float, display: str) -> None:
    """Lab-report style scale for the calibrated probability.

    The axis uses a square-root scale so the low-risk bands stay visible.
    """
    s = math.sqrt
    p = min(max(probability, 0.0), 1.0)
    zones = [(0, s(.05), "low", TEAL_SOFT, False, "low"),
             (s(.05), s(threshold), "moderate", AMBER_SOFT, False, "mod."),
             (s(threshold), s(.5), "high", CORAL_MID, False, "high"),
             (s(.5), 1, "very high", CORAL, True, "v. high")]
    ticks = [(0, "0%"), (s(.05), "5%"), (s(threshold), pct(threshold)), (s(.5), "50%"), (1, "100%")]
    html = _strip(zones, ticks, s(p), display,
                  f"Estimated risk {display} on a scale from 0 to 100 percent; "
                  f"screening threshold {pct(threshold)}")
    st.markdown(html, unsafe_allow_html=True)
    st.markdown('<div class="dr-small">The scale is compressed toward low values. The tick at '
                f'{escape(pct(threshold))} is the model\'s screening threshold.</div>',
                unsafe_allow_html=True)


def hba1c_strip(value: float) -> str:
    """Return a one-line plain-language HbA1c reference range and draw the strip."""
    lo, hi = 4.0, 10.0
    pos = (min(max(value, lo), hi) - lo) / (hi - lo)
    f = lambda v: (v - lo) / (hi - lo)  # noqa: E731
    zones = [(0, f(5.7), "normal", TEAL_SOFT, False, "normal"),
             (f(5.7), f(6.5), "prediabetes range", AMBER_SOFT, False, "pre"),
             (f(6.5), 1, "diabetes range", CORAL_MID, False, "diabetes")]
    ticks = [(0, "4%"), (f(5.7), "5.7%"), (f(6.5), "6.5%"), (1, "10%")]
    st.markdown(_strip(zones, ticks, pos, f"{value:.1f}%",
                       f"HbA1c {value:.1f} percent on the ADA reference scale"),
                unsafe_allow_html=True)
    if value < 5.7:
        return "below 5.7%, the normal range"
    if value < 6.5:
        return "5.7% to 6.4%, the prediabetes range"
    return "6.5% or higher, the diabetes range"


def bmi_category(bmi: float) -> str:
    if bmi < 18.5:
        return "underweight"
    if bmi < 25:
        return "in the healthy weight range"
    if bmi < 30:
        return "in the overweight range"
    return "in the obesity range"
