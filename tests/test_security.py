"""Security and error-handling checks for the model loader, API and Streamlit app."""
import ast
import json
import logging
import re
import shutil
import tomllib
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient

import inference as inf
from api.main import MAX_BATCH, MAX_BODY_BYTES, create_app

ROOT = Path(__file__).resolve().parents[1]
S = inf.SAMPLE_PATIENTS
OK = S["elevated_markers_with_comorbidities"]
JSON = {"content-type": "application/json"}


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(), raise_server_exceptions=False) as c:
        yield c


def assert_uniform_error(resp, status, error):
    assert resp.status_code == status
    assert resp.headers["content-type"].startswith("application/json")
    body = resp.json()
    assert body["error"] == error and isinstance(body["message"], str)
    assert "Traceback" not in resp.text and "File \"" not in resp.text


# ------------------------------------------------------------------ request size
def test_oversized_body_with_content_length_is_rejected(client):
    r = client.post("/predict", content=b"x" * (MAX_BODY_BYTES + 1), headers=JSON)
    assert_uniform_error(r, 413, "payload_too_large")


def test_oversized_chunked_body_without_content_length_is_rejected(client):
    chunks = (b"x" * 20_000 for _ in range(10))
    r = client.post("/predict", content=chunks, headers=JSON)
    assert_uniform_error(r, 413, "payload_too_large")


def test_a_maximum_legitimate_batch_fits_under_the_limit(client):
    body = json.dumps({"patients": [OK] * MAX_BATCH})
    assert len(body) < MAX_BODY_BYTES / 2
    assert client.post("/predict/batch", content=body, headers=JSON).status_code == 200


# -------------------------------------------------------------- headers and errors
@pytest.mark.parametrize("method,path,kwargs,status", [
    ("get", "/health", {}, 200), ("post", "/predict", {"json": OK}, 200),
    ("post", "/predict", {"json": {}}, 422), ("get", "/nope", {}, 404),
    ("get", "/predict", {}, 405)])
def test_security_headers_on_every_response(client, method, path, kwargs, status):
    r = getattr(client, method)(path, **kwargs)
    assert r.status_code == status
    assert r.headers["cache-control"] == "no-store"
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["referrer-policy"] == "no-referrer"


def test_all_error_responses_share_one_format(client):
    assert_uniform_error(client.get("/nope"), 404, "http_error")
    r = client.get("/predict")
    assert_uniform_error(r, 405, "http_error") and "POST" in r.headers.get("allow", "")
    assert_uniform_error(client.post("/predict", json={}), 422, "validation_error")
    assert_uniform_error(client.post("/predict", content=b"{oops", headers=JSON), 422,
                         "validation_error")
    assert_uniform_error(client.post("/predict/batch", json={"patients": []}), 422,
                         "validation_error")


def test_unexpected_exception_returns_generic_500_without_leaking(client):
    predictor = client.app.state.predictor
    original = predictor.predict
    predictor.predict = lambda rec: (_ for _ in ()).throw(RuntimeError("secret-internal HbA1c=6.8"))
    try:
        r = client.post("/predict", json=OK)
    finally:
        predictor.predict = original
    assert_uniform_error(r, 500, "internal_error")
    assert "secret" not in r.text and "6.8" not in r.text
    assert client.post("/predict", json=OK).status_code == 200  # server keeps working


def test_server_logs_contain_no_patient_values(client, caplog):
    predictor = client.app.state.predictor
    original = predictor.predict
    predictor.predict = lambda rec: (_ for _ in ()).throw(RuntimeError("boom"))
    marker = {**OK, "age": 61.3719, "bmi": 33.1234}
    try:
        with caplog.at_level(logging.DEBUG):
            client.post("/predict", json=marker)
            client.post("/predict", json={**marker, "gender": "Other"})
    finally:
        predictor.predict = original
    assert "61.3719" not in caplog.text and "33.1234" not in caplog.text


def test_no_cors_headers_are_sent(client):
    r = client.post("/predict", json=OK, headers={"origin": "https://evil.example"})
    assert not any(k.lower().startswith("access-control-") for k in r.headers)
    pre = client.options("/predict", headers={"origin": "https://evil.example",
                                              "access-control-request-method": "POST"})
    assert "access-control-allow-origin" not in {k.lower() for k in pre.headers}


def test_hostile_values_over_http_are_rejected_not_executed(client):
    for payload in ("<script>alert(1)</script>", "'; DROP TABLE x;--", "{{7*7}}", "\x00"):
        r = client.post("/predict", json={**OK, "gender": payload, "smoking_history": payload})
        assert r.status_code == 422 and r.headers["content-type"].startswith("application/json")
    assert client.post("/predict", json={**OK, "age": 10 ** 400}).status_code == 422


def test_pydantic_and_inference_limits_agree(client):
    """The API must never accept something the inference layer rejects, or vice versa."""
    for field, (lo, hi) in inf.HARD_LIMITS.items():
        for value, expected in ((lo, 200), (hi, 200), (lo - 0.5, 422), (hi + 0.5, 422)):
            assert client.post("/predict", json={**OK, field: value}).status_code == expected


# ------------------------------------------------------------------ model integrity
def _copy_model(tmp_path):
    for name in (inf.MODEL_FILE, inf.CARD_FILE):
        shutil.copy(inf.DEFAULT_MODEL_DIR / name, tmp_path / name)
    return tmp_path


def test_no_unpickling_happens_before_the_checksum_passes(tmp_path, monkeypatch):
    d = _copy_model(tmp_path)
    with open(d / inf.MODEL_FILE, "ab") as fh:
        fh.write(b"tamper")

    def boom(*a, **k):
        raise AssertionError("joblib.load must not run on a tampered file")
    monkeypatch.setattr(joblib, "load", boom)
    with pytest.raises(inf.ModelLoadError, match="Checksum"):
        inf.load_predictor(d)


def test_card_tampering_and_missing_checksum_are_rejected(tmp_path):
    d = _copy_model(tmp_path)
    card = json.loads((d / inf.CARD_FILE).read_text())
    card["artifact"]["sha256"] = "0" * 64
    (d / inf.CARD_FILE).write_text(json.dumps(card))
    with pytest.raises(inf.ModelLoadError, match="Checksum"):
        inf.load_predictor(d)
    del card["artifact"]
    (d / inf.CARD_FILE).write_text(json.dumps(card))
    with pytest.raises(inf.ModelLoadError, match="Checksum"):
        inf.load_predictor(d)


def test_corrupt_card_wrong_object_and_empty_dir(tmp_path):
    d = _copy_model(tmp_path / "a") if (tmp_path / "a").mkdir() is None else None
    (d / inf.CARD_FILE).write_text("{not json")
    with pytest.raises(inf.ModelLoadError, match="not valid JSON"):
        inf.load_predictor(d)

    e = tmp_path / "b"
    e.mkdir()
    joblib.dump({"not": "a model"}, e / inf.MODEL_FILE)
    import hashlib
    sha = hashlib.sha256((e / inf.MODEL_FILE).read_bytes()).hexdigest()
    (e / inf.CARD_FILE).write_text(json.dumps({"artifact": {"sha256": sha}}))
    with pytest.raises(inf.ModelLoadError, match="Unexpected object"):
        inf.load_predictor(e)

    empty = tmp_path / "c"
    empty.mkdir()
    with pytest.raises(inf.ModelLoadError, match="not found"):
        inf.load_predictor(empty)


def test_environment_variable_selects_the_model_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("DIABETES_MODEL_DIR", str(tmp_path))
    with pytest.raises(inf.ModelLoadError, match="not found"):
        inf.load_predictor()
    monkeypatch.delenv("DIABETES_MODEL_DIR")
    assert inf.load_predictor().model_version


def test_api_stays_up_but_reports_unavailable_when_the_model_is_tampered(tmp_path):
    d = _copy_model(tmp_path)
    with open(d / inf.MODEL_FILE, "ab") as fh:
        fh.write(b"tamper")
    with TestClient(create_app(d)) as c:
        h = c.get("/health")
        assert h.status_code == 503 and h.json()["model_loaded"] is False
        assert_uniform_error(c.post("/predict", json=OK), 503, "model_unavailable")
        assert_uniform_error(c.post("/predict/batch", json={"patients": [OK]}), 503,
                             "model_unavailable")


# ------------------------------------------------------- static audits of the code
def test_streamlit_html_never_includes_unescaped_user_values():
    """Every unsafe_allow_html f-string must escape anything derived from form input."""
    tainted = {"ss", "record", "rec", "pred", "session_state"}
    problems = []
    for py in (ROOT / "app").rglob("*.py"):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call)):
            if not any(k.arg == "unsafe_allow_html" for k in call.keywords):
                continue
            for arg in call.args:
                for fv in (n for n in ast.walk(arg) if isinstance(n, ast.FormattedValue)):
                    expr = ast.unparse(fv.value)
                    names = {n.id for n in ast.walk(fv.value) if isinstance(n, ast.Name)}
                    if names & tainted and "escape(" not in expr:
                        problems.append(f"{py.name}: {expr}")
    assert not problems, problems


def test_there_are_no_free_text_inputs_in_the_app():
    for py in (ROOT / "app").rglob("*.py"):
        text = py.read_text(encoding="utf-8")
        assert "text_input(" not in text and "text_area(" not in text and "file_uploader(" not in text


def test_streamlit_config_keeps_default_protections():
    cfg = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text())
    server = cfg.get("server", {})
    assert server.get("enableXsrfProtection", True) is True
    assert server.get("enableCORS", True) is True
    assert cfg.get("browser", {}).get("gatherUsageStats") is False


def test_no_secrets_or_dangerous_calls_in_the_source():
    pattern = re.compile(r"(api[_-]?key|secret|passwd|password|token)\s*=\s*[\"'][^\"']+[\"']", re.I)
    dangerous = re.compile(r"\b(eval|exec|os\.system|subprocess\.(run|Popen|call)|pickle\.loads?)\(")
    for folder in ("src", "app", "api"):
        for py in (ROOT / folder).rglob("*.py"):
            text = py.read_text(encoding="utf-8")
            if py.name.startswith("phase"):
                continue  # one-off training scripts, not part of the deployed app
            assert not pattern.search(text), f"possible secret in {py}"
            assert not dangerous.search(text), f"dangerous call in {py}"
