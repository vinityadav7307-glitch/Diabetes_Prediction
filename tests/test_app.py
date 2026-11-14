"""Headless tests for the Streamlit pages. Run from the project root:  pytest tests -q"""
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "streamlit_app.py"
sys.path.insert(0, str(ROOT / "app"))

PAGES = ["views/home.py", "views/project.py", "views/predict.py", "views/performance.py",
         "views/explorer.py", "views/about.py"]


def run(page: str) -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=90).run()
    if page != "views/home.py":
        at = at.switch_page(page).run()
    return at


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_error(page):
    at = run(page)
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.title) == 1


def test_predict_default_submission_shows_result():
    at = run("views/predict.py")
    assert not any("Your estimate" in m.value for m in at.markdown)
    at.button[0].click().run()
    assert not at.exception
    assert any("Your estimate" in m.value for m in at.markdown)
    html = " ".join(m.value for m in at.markdown)
    assert "Predicted class" in html and "estimated probability of diabetes" in html
    assert "not a medical diagnostic system" in html  # disclaimer is shown with the result


def test_predict_high_risk_example_is_flagged():
    at = run("views/predict.py")
    at.selectbox(key="example_choice").select("Older adult with several risk factors").run()
    assert at.session_state["f_age"] == 70 and at.session_state["f_ht"] == "Yes"
    at.button[0].click().run()
    html = " ".join(m.value for m in at.markdown)
    assert "Predicted class 1: higher risk" in html and "&gt;99.9%" in html


def test_predict_low_risk_example_is_not_flagged():
    at = run("views/predict.py")
    at.selectbox(key="example_choice").select("Young adult, normal markers").run()
    at.button[0].click().run()
    html = " ".join(m.value for m in at.markdown)
    assert "Predicted class 0: lower risk" in html


def test_out_of_training_range_shows_warning():
    at = run("views/predict.py")
    at.number_input(key="f_hba1c").set_value(12.0)
    at.button[0].click().run()
    assert not at.exception
    assert any("outside the range seen in training" in w.value for w in at.warning)


def test_explorer_synthetic_scope_shows_warning():
    at = run("views/explorer.py")
    at.radio[0].set_value("Original and synthetic").run()
    assert not at.exception
    assert any("Synthetic records are all labelled diabetic" in w.value for w in at.warning)
