"""Integration: the Streamlit app, FastAPI backend and inference module must agree."""
import html
import re
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

import inference as inf
import run_app
from api.main import create_app

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "streamlit_app.py"

SMOKING_LABEL = {"never": "Never smoked", "former": "Former smoker", "current": "Current smoker",
                 "not current": "Not a current smoker",
                 "ever": "Has smoked (current status unknown)", "No Info": "No information"}

GRID = list(inf.SAMPLE_PATIENTS.values()) + [
    {"gender": "Female", "age": 3, "hypertension": 0, "heart_disease": 0,
     "smoking_history": "No Info", "bmi": 16.0, "HbA1c_level": 4.8, "blood_glucose_level": 85},
    {"gender": "Male", "age": 80, "hypertension": 1, "heart_disease": 1,
     "smoking_history": "current", "bmi": 41.5, "HbA1c_level": 8.2, "blood_glucose_level": 290},
    {"gender": "Female", "age": 38, "hypertension": 0, "heart_disease": 0,
     "smoking_history": "ever", "bmi": 31.2, "HbA1c_level": 6.2, "blood_glucose_level": 150},
    {"gender": "Male", "age": 47, "hypertension": 1, "heart_disease": 0,
     "smoking_history": "not current", "bmi": 27.3, "HbA1c_level": 5.7,
     "blood_glucose_level": 126},
]

MODEL_PAGES = ["views/home.py", "views/project.py", "views/predict.py", "views/performance.py",
               "views/about.py"]


def open_page(page="views/home.py"):
    at = AppTest.from_file(str(APP), default_timeout=90).run()
    return at if page == "views/home.py" else at.switch_page(page).run()


def submit(at, rec):
    at.selectbox(key="f_gender").select(rec["gender"])
    at.number_input(key="f_age").set_value(int(rec["age"]))
    at.radio(key="f_ht").set_value("Yes" if rec["hypertension"] else "No")
    at.radio(key="f_hd").set_value("Yes" if rec["heart_disease"] else "No")
    at.selectbox(key="f_smoke").select(SMOKING_LABEL[rec["smoking_history"]])
    at.number_input(key="f_bmi").set_value(float(rec["bmi"]))
    at.number_input(key="f_hba1c").set_value(float(rec["HbA1c_level"]))
    at.number_input(key="f_glucose").set_value(int(rec["blood_glucose_level"]))
    return at.button[0].click().run()


def shown(at):
    page = " ".join(m.value for m in at.markdown)
    prob = re.search(r'dr-prob">([^<]+)</div>', page)
    cls = re.search(r"Predicted class (\d): (higher|lower) risk", page)
    band = re.search(r"risk band: ([a-z ]+)<", page)
    return (html.unescape(prob.group(1)) if prob else None, int(cls.group(1)) if cls else None,
            band.group(1) if band else None)


# ---------------------------------------------- frontend <-> backend communication
def test_app_api_and_module_agree_on_every_grid_input(predictor):
    at = open_page("views/predict.py")
    with TestClient(create_app()) as client:
        for rec in GRID:
            expected = predictor.predict(rec)
            api = client.post("/predict", json=rec)
            assert api.status_code == 200 and api.json() == expected      # API == module, exactly
            at = submit(at, rec)
            assert not at.exception, [e.value for e in at.exception]
            display, cls, band = shown(at)                                 # app == module
            assert display == expected["risk_display"], rec
            assert cls == int(expected["above_threshold"]), rec
            assert band == expected["risk_level"].replace("_", " "), rec


def test_batch_endpoint_matches_the_module(predictor):
    with TestClient(create_app()) as client:
        r = client.post("/predict/batch", json={"patients": GRID})
    assert r.status_code == 200 and r.json()["predictions"] == predictor.predict_batch(GRID)


def test_app_and_api_report_the_same_model(predictor):
    with TestClient(create_app()) as client:
        assert client.get("/health").json()["model_version"] == predictor.model_version
        assert client.get("/model-info").json()["decision_threshold"] == predictor.threshold
    at = open_page("views/about.py")
    assert any(predictor.model_version == m.value for m in at.metric)


def test_app_shows_the_same_warnings_the_module_produces(predictor):
    rec = {**GRID[1], "HbA1c_level": 12.0, "blood_glucose_level": 400}
    at = submit(open_page("views/predict.py"), rec)
    shown_warnings = {w.value for w in at.warning}
    assert set(predictor.predict(rec)["warnings"]) <= shown_warnings


# --------------------------------------------------------------- user-flow checks
def test_loading_an_example_clears_an_old_estimate():
    at = submit(open_page("views/predict.py"), GRID[0])
    assert shown(at)[0] is not None
    at.selectbox(key="example_choice").select("Older adult with several risk factors").run()
    assert shown(at)[0] is None  # old result must not sit beside the new form values
    assert at.session_state["f_age"] == 70
    assert shown(at.button[0].click().run())[1] == 1


def test_estimate_survives_unrelated_interaction():
    at = submit(open_page("views/predict.py"), GRID[0])
    before = shown(at)
    at.tabs  # touching widgets must not raise
    at.run()
    assert shown(at) == before


@pytest.mark.parametrize("page", MODEL_PAGES)
def test_pages_fail_gracefully_when_the_model_cannot_load(monkeypatch, page):
    import ui

    def broken():
        raise inf.ModelLoadError("simulated: model file missing")
    monkeypatch.setattr(ui, "get_predictor", broken)
    at = open_page(page)
    assert not at.exception, [e.value for e in at.exception]
    assert any("model could not be loaded" in e.value for e in at.error)


def test_explorer_does_not_need_the_model(monkeypatch):
    import ui
    monkeypatch.setattr(ui, "get_predictor",
                        lambda: (_ for _ in ()).throw(inf.ModelLoadError("simulated")))
    at = open_page("views/explorer.py")
    assert not at.exception and len(at.tabs) == 5


def test_disclaimers_appear_where_users_see_results():
    at = submit(open_page("views/predict.py"), GRID[1])
    page = " ".join(m.value for m in at.markdown)
    assert "not a medical diagnostic system" in page and "not a diagnosis" in page
    assert "Nothing you enter is stored" in page


def test_no_page_calls_a_result_a_diagnosis():
    for py in (ROOT / "app").rglob("*.py"):
        text = py.read_text(encoding="utf-8").lower()
        for phrase in ("you have diabetes", "you are diabetic", "diagnosed with diabetes",
                       "you do not have diabetes"):
            assert phrase not in text.replace("cannot tell you whether you have diabetes", ""), \
                f"{py.name}: {phrase}"


# ------------------------------------------------------ packaging / launcher checks
def test_every_file_the_app_reads_exists():
    assets = run_app.referenced_assets()
    assert len(assets) >= 10  # sanity floor: the scanner must actually find the app's files
    assert [str(a.relative_to(ROOT)) for a in assets if not a.exists()] == []


def test_preflight_passes_on_a_complete_checkout():
    results = run_app.preflight(with_api=True)
    assert all(ok for _, ok, _ in results), [r for r in results if not r[1]]


def test_preflight_reports_problems_instead_of_crashing(tmp_path, monkeypatch):
    monkeypatch.setattr(run_app, "ROOT", tmp_path)
    results = run_app.preflight()
    failed = [name for name, ok, _ in results if not ok]
    assert any("models/final" in n for n in failed) and any("used by the app" in n for n in failed)


def test_run_app_check_command_exits_zero():
    out = subprocess.run([sys.executable, str(ROOT / "run_app.py"), "--check"], cwd=ROOT,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "All checks passed" in out.stdout and "FAIL" not in out.stdout
