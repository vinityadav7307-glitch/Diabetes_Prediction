"""Prediction and preprocessing consistency checks."""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

import inference as inf
from features import build_feature_pipeline
from preprocessing import FEATURES, get_xy

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
S = inf.SAMPLE_PATIENTS
BASE = S["borderline_middle_aged"]

needs_data = pytest.mark.skipif(not (PROC / "original_test.csv").exists(),
                                reason="processed data not present")


# ------------------------------------------------------ preprocessing consistency
@needs_data
def test_exported_preprocessing_equals_code_definition(predictor):
    """Refit the preprocessing from source code on the final training data; it must match."""
    train = pd.read_csv(PROC / "original_train.csv")
    synth = pd.read_csv(PROC / "synthetic_pool.csv")
    val = pd.read_csv(PROC / "original_val.csv")
    X_fit, _ = get_xy(pd.concat([train, synth], ignore_index=True))
    X_val, _ = get_xy(val)
    fresh = build_feature_pipeline(scale_numeric=False, engineer=False).fit(X_fit)
    exported = predictor.model.pipeline.named_steps["features"]
    a, b = fresh.transform(X_val), exported.transform(X_val)
    assert list(a.columns) == list(b.columns) and a.shape[1] == 13
    np.testing.assert_array_equal(a.to_numpy(), b.to_numpy())


def test_exported_pipeline_schema_matches_inference_constants(predictor):
    pipe = predictor.model.pipeline
    assert list(pipe.feature_names_in_) == list(FEATURES)
    encoder = pipe.named_steps["features"].named_steps["encode"]
    cats = dict(zip(["gender", "smoking_history"],
                    encoder.named_transformers_["cat"].categories_))
    assert set(cats["gender"]) == set(inf.GENDERS)
    assert set(cats["smoking_history"]) == set(inf.SMOKING_CATEGORIES)
    # no scaling or engineered features sneaked into the deployed (random forest) pipeline
    assert "engineer" not in pipe.named_steps["features"].named_steps
    from sklearn.preprocessing import StandardScaler  # passthrough becomes an identity transformer
    assert not isinstance(encoder.named_transformers_["num"], StandardScaler)


def test_unseen_categories_cannot_reach_the_pipeline(predictor):
    """The encoder would silently zero unknown categories; validation must stop them first."""
    with pytest.raises(inf.InputValidationError):
        predictor.predict({**BASE, "smoking_history": "vaping"})


# ------------------------------------------------- consistency with reported metrics
@needs_data
def test_inference_reproduces_the_reported_test_metrics(predictor):
    """Re-score the held-out records from raw dicts (verification only, nothing is tuned)."""
    test = pd.read_csv(PROC / "original_test.csv")
    results = predictor.predict_batch(test[list(FEATURES)].to_dict("records"))
    p = np.array([r["risk_probability"] for r in results])
    y = test["diabetes"].to_numpy()
    flagged = np.array([r["above_threshold"] for r in results])
    tm = predictor.card["test_metrics"]
    assert (int(((flagged == 1) & (y == 1)).sum()), int(((flagged == 0) & (y == 1)).sum()),
            int(((flagged == 1) & (y == 0)).sum()), int(((flagged == 0) & (y == 0)).sum())) == \
           (tm["tp"], tm["fn"], tm["fp"], tm["tn"])
    assert average_precision_score(y, p) == pytest.approx(tm["pr_auc"], abs=1e-9)
    assert roc_auc_score(y, p) == pytest.approx(tm["roc_auc"], abs=1e-9)


# ------------------------------------------------------------ prediction consistency
def test_repeated_loads_give_identical_predictions(predictor):
    other = inf.load_predictor()
    assert [other.predict(r) for r in S.values()] == [predictor.predict(r) for r in S.values()]


def test_prediction_is_identical_in_a_fresh_process_and_directory(predictor, tmp_path):
    code = ("import sys, json; sys.path.insert(0, %r); import inference as inf; "
            "p = inf.load_predictor(); "
            "print(json.dumps([p.predict(r)['risk_probability'] for r in inf.SAMPLE_PATIENTS.values()]))"
            % str(ROOT / "src"))
    out = subprocess.run([sys.executable, "-I", "-c", code], cwd=tmp_path, capture_output=True,
                         text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout) == [predictor.predict(r)["risk_probability"] for r in S.values()]


def test_a_record_scores_the_same_alone_and_inside_any_batch(predictor):
    rng = random.Random(3)
    noise = [{**BASE, "age": rng.uniform(1, 90), "bmi": rng.uniform(15, 50),
              "HbA1c_level": rng.uniform(4, 9), "blood_glucose_level": rng.randint(80, 300)}
             for _ in range(400)]
    alone = predictor.predict(BASE)["risk_probability"]
    batch = noise[:200] + [BASE] + noise[200:]
    shuffled = list(batch)
    rng.shuffle(shuffled)
    for b in (batch, shuffled):
        res = predictor.predict_batch(b)
        assert res[b.index(BASE)]["risk_probability"] == alone


def test_batch_is_order_invariant(predictor):
    rng = random.Random(5)
    records = [{**BASE, "age": rng.uniform(1, 90), "HbA1c_level": rng.uniform(4, 9)}
               for _ in range(300)]
    base = {i: r["risk_probability"] for i, r in enumerate(predictor.predict_batch(records))}
    order = list(range(len(records)))
    rng.shuffle(order)
    again = predictor.predict_batch([records[i] for i in order])
    assert all(again[pos]["risk_probability"] == base[i] for pos, i in enumerate(order))


def test_predictions_are_thread_safe(predictor):
    inputs = list(S.values()) * 60
    serial = [predictor.predict(r)["risk_probability"] for r in inputs]
    with ThreadPoolExecutor(max_workers=8) as pool:
        parallel = list(pool.map(lambda r: predictor.predict(r)["risk_probability"], inputs))
    assert parallel == serial


def test_calibrator_is_monotone_and_bounded(predictor):
    out = predictor.model.calibrator.predict(np.linspace(0, 1, 2001))
    assert (np.diff(out) >= -1e-12).all() and out.min() >= 0 and out.max() <= 1


@pytest.mark.parametrize("field,low,high", [("HbA1c_level", 4.5, 8.5),
                                            ("blood_glucose_level", 90, 260), ("age", 25, 70)])
def test_main_risk_drivers_point_the_right_way(predictor, field, low, high):
    base = {**BASE, "age": 45, "HbA1c_level": 5.9, "blood_glucose_level": 130}
    assert predictor.predict({**base, field: high})["risk_probability"] > \
           predictor.predict({**base, field: low})["risk_probability"]


def test_threshold_card_and_model_agree(predictor):
    assert predictor.card["decision_threshold"] == predictor.threshold == predictor.model.threshold
    for r in predictor.predict_batch(S.values()):
        assert r["decision_threshold"] == predictor.threshold
        assert r["above_threshold"] == (r["risk_probability"] >= predictor.threshold)
        assert r["risk_level"] == inf.risk_level(r["risk_probability"], predictor.threshold)
