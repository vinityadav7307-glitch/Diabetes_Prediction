"""Tests for api/main.py. Run from the project root:  pytest tests -q"""
import pytest
from fastapi.testclient import TestClient

import inference as inf
from api.main import MAX_BATCH, create_app

S = inf.SAMPLE_PATIENTS
OK = S["elevated_markers_with_comorbidities"]


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as c:  # context manager runs the lifespan (loads model)
        yield c


def fields(resp):
    return {d["field"] for d in resp.json()["details"]}


def test_health_and_root(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok" and r.json()["model_loaded"]
    assert client.get("/").json()["docs"] == "/docs"


def test_model_info(client):
    r = client.get("/model-info")
    assert r.status_code == 200
    body = r.json()
    assert body["decision_threshold"] == pytest.approx(0.1129, abs=1e-3)
    assert "limitations" in body and "disclaimer" in body


def test_predict_matches_inference_module(client):
    r = client.post("/predict", json=OK)
    assert r.status_code == 200
    assert r.json()["risk_probability"] == inf.load_predictor().predict(OK)["risk_probability"]
    assert "disclaimer" in r.json()


@pytest.mark.parametrize("patch,field", [
    ({"age": -1}, "age"), ({"age": 200}, "age"), ({"age": "abc"}, "age"),
    ({"gender": "Other"}, "gender"), ({"smoking_history": "vapes"}, "smoking_history"),
    ({"hypertension": 2}, "hypertension"), ({"bmi": 5}, "bmi"),
    ({"HbA1c_level": 20}, "HbA1c_level"), ({"blood_glucose_level": 0}, "blood_glucose_level"),
    ({"extra_field": 1}, "extra_field"),
])
def test_predict_rejects_bad_input(client, patch, field):
    r = client.post("/predict", json={**OK, **patch})
    assert r.status_code == 422
    assert r.json()["error"] == "validation_error"
    assert field in fields(r)


def test_predict_missing_field_and_empty_body(client):
    body = dict(OK)
    del body["bmi"]
    assert "bmi" in fields(client.post("/predict", json=body))
    assert client.post("/predict", json={}).status_code == 422
    bad = client.post("/predict", content=b"{oops", headers={"content-type": "application/json"})
    assert bad.status_code == 422 and fields(bad) == {"body"}


def test_batch(client):
    r = client.post("/predict/batch", json={"patients": list(S.values())})
    assert r.status_code == 200 and r.json()["count"] == len(S)
    probs = [p["risk_probability"] for p in r.json()["predictions"]]
    assert probs == sorted(probs)  # sample dict is ordered from low to high risk


def test_batch_limits_and_row_errors(client):
    assert client.post("/predict/batch", json={"patients": []}).status_code == 422
    assert client.post("/predict/batch",
                       json={"patients": [OK] * (MAX_BATCH + 1)}).status_code == 422
    r = client.post("/predict/batch", json={"patients": [OK, {**OK, "age": -1}]})
    assert r.status_code == 422 and "patients[1].age" in fields(r)


def test_unknown_route_and_method(client):
    assert client.get("/nope").status_code == 404
    assert client.get("/predict").status_code == 405


def test_openapi_documents_endpoints(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/health", "/model-info", "/predict", "/predict/batch"} <= set(paths)


def test_service_unavailable_when_model_missing(tmp_path):
    with TestClient(create_app(tmp_path / "missing")) as c:
        h = c.get("/health")
        assert h.status_code == 503 and h.json()["model_loaded"] is False
        r = c.post("/predict", json=OK)
        assert r.status_code == 503 and r.json()["error"] == "model_unavailable"
        assert c.get("/model-info").status_code == 503
