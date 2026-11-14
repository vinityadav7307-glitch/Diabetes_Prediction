"""Tests for src/inference.py. Run from the project root:  pytest tests -q"""
import shutil
from pathlib import Path

import joblib
import pandas as pd
import pytest

import inference as inf
from preprocessing import FEATURES, get_xy

ROOT = Path(__file__).resolve().parents[1]
S = inf.SAMPLE_PATIENTS
BASE = S["low_risk_young_adult"]


@pytest.fixture(scope="module")
def predictor():
    return inf.load_predictor()


def with_(**kw):
    d = dict(BASE)
    d.update(kw)
    return d


# ------------------------------------------------------------------ prediction
def test_prediction_shape_and_ranges(predictor):
    r = predictor.predict(BASE)
    assert set(r) == {"risk_probability", "risk_percent", "risk_display", "risk_level",
                      "above_threshold", "decision_threshold", "interpretation", "warnings",
                      "model_version", "disclaimer"}
    assert 0.0 <= r["risk_probability"] <= 1.0
    assert r["above_threshold"] == (r["risk_probability"] >= r["decision_threshold"])
    assert "not a medical diagnostic system" in r["disclaimer"]
    assert r["warnings"] == []


def test_samples_are_ordered_sensibly(predictor):
    p = {k: predictor.predict(v)["risk_probability"] for k, v in S.items()}
    assert p["low_risk_young_adult"] < p["borderline_middle_aged"] < p["high_risk_older_adult"]
    assert predictor.predict(S["low_risk_young_adult"])["risk_level"] == "low"
    assert predictor.predict(S["high_risk_older_adult"])["above_threshold"] is True


def test_deterministic(predictor):
    a, b = predictor.predict(S["borderline_middle_aged"]), predictor.predict(S["borderline_middle_aged"])
    assert a == b


def test_batch_equals_single(predictor):
    batch = predictor.predict_batch(S.values())
    for rec, res in zip(S.values(), batch):
        assert predictor.predict(rec) == res


def test_normalization_and_int_float_equivalence(predictor):
    ref = predictor.predict(BASE)["risk_probability"]
    messy = with_(gender="  FEMALE ", smoking_history="Never", age=25.0, bmi=22.5,
                  blood_glucose_level=90.0, hypertension=False, heart_disease="0")
    assert predictor.predict(messy)["risk_probability"] == ref
    assert predictor.predict(with_(smoking_history="NO_INFO"))["risk_level"] in {
        "low", "moderate", "high", "very_high"}


def test_n_jobs_is_one(predictor):
    assert predictor.model.pipeline.named_steps["model"].n_jobs == 1


def test_risk_display_never_implies_certainty():
    assert inf.risk_display(0.0) == "<0.1%"
    assert inf.risk_display(1.0) == ">99.9%"
    assert inf.risk_display(0.1234) == "12.3%"
    assert inf.risk_display(0.001) == "0.1%"


def test_risk_level_bands(predictor):
    t = predictor.threshold
    assert inf.risk_level(0.0, t) == "low"
    assert inf.risk_level(inf.LOW_BAND_MAX, t) == "moderate"
    assert inf.risk_level(t - 1e-9, t) == "moderate"
    assert inf.risk_level(t, t) == "high"
    assert inf.risk_level(inf.VERY_HIGH_MIN, t) == "very_high"


# ----------------------------------------------- training / inference parity
def test_matches_training_time_predictions():
    """Exported model fed raw dicts == original Phase 5 object fed the training frame."""
    src = ROOT / "models" / "best_model.joblib"
    if not src.exists():
        pytest.skip("training-time model not present (deployment checkout)")
    baseline = joblib.load(src)
    val = pd.read_csv(ROOT / "data" / "processed" / "original_val.csv")
    X_val, _ = get_xy(val)
    pred = inf.load_predictor()
    got = [r["risk_probability"] for r in pred.predict_batch(val[list(FEATURES)].to_dict("records"))]
    assert max(abs(a - b) for a, b in zip(got, baseline.predict_risk(X_val))) < 1e-12


def test_validation_accepts_all_training_data():
    train = pd.read_csv(ROOT / "data" / "processed" / "original_train.csv")
    for rec in train[list(FEATURES)].head(2000).to_dict("records"):
        inf.validate_record(rec)  # must not raise


# ----------------------------------------------------------------- validation
INVALID = [
    ("age", with_(age=-1)), ("age", with_(age=121)), ("age", with_(age=float("nan"))),
    ("age", with_(age=float("inf"))), ("age", with_(age=True)),
    ("bmi", with_(bmi="abc")), ("bmi", with_(bmi=9.9)),
    ("HbA1c_level", with_(HbA1c_level=2.9)),
    ("blood_glucose_level", with_(blood_glucose_level=601)),
    ("blood_glucose_level", with_(blood_glucose_level=None)),
    ("gender", with_(gender="Other")), ("gender", with_(gender=1)),
    ("smoking_history", with_(smoking_history="vapes")),
    ("hypertension", with_(hypertension=2)), ("hypertension", with_(hypertension="maybe")),
    ("heart_disease", with_(heart_disease=-1)),
]


@pytest.mark.parametrize("field,record", INVALID)
def test_invalid_values_rejected(predictor, field, record):
    with pytest.raises(inf.InputValidationError) as exc:
        predictor.predict(record)
    assert field in [e["field"] for e in exc.value.errors]


def test_missing_and_unexpected_fields(predictor):
    rec = dict(BASE)
    del rec["bmi"]
    rec["glucose"] = 100
    with pytest.raises(inf.InputValidationError) as exc:
        predictor.predict(rec)
    fields = {e["field"]: e["message"] for e in exc.value.errors}
    assert "required" in fields["bmi"] and "unexpected" in fields["glucose"]


def test_all_errors_reported_together(predictor):
    with pytest.raises(inf.InputValidationError) as exc:
        predictor.predict(with_(age=-5, gender="Other", bmi="x"))
    assert {e["field"] for e in exc.value.errors} == {"age", "gender", "bmi"}


def test_non_dict_and_empty_batch(predictor):
    with pytest.raises(inf.InputValidationError):
        predictor.predict("not a dict")
    with pytest.raises(inf.InputValidationError):
        predictor.predict_batch([])


def test_batch_errors_name_the_row(predictor):
    with pytest.raises(inf.InputValidationError) as exc:
        predictor.predict_batch([BASE, with_(age=-1)])
    assert exc.value.errors[0]["field"] == "[1].age"


def test_out_of_training_range_warns_but_predicts(predictor):
    r = predictor.predict(with_(HbA1c_level=12.0))
    assert any("HbA1c_level" in w for w in r["warnings"])
    assert 0 <= r["risk_probability"] <= 1


# --------------------------------------------------------------- model loading
def test_missing_model_dir(tmp_path):
    with pytest.raises(inf.ModelLoadError, match="not found"):
        inf.load_predictor(tmp_path / "nope")


def test_tampered_model_is_rejected(tmp_path):
    for name in (inf.MODEL_FILE, inf.CARD_FILE):
        shutil.copy(inf.DEFAULT_MODEL_DIR / name, tmp_path / name)
    with open(tmp_path / inf.MODEL_FILE, "ab") as fh:
        fh.write(b"x")
    with pytest.raises(inf.ModelLoadError, match="Checksum mismatch"):
        inf.load_predictor(tmp_path)


def test_card_has_required_metadata(predictor):
    info = predictor.info()
    for key in ("model_version", "decision_threshold", "input_schema", "test_metrics",
                "limitations", "disclaimer"):
        assert key in info
    assert info["input_schema"]["features"] == list(FEATURES)
