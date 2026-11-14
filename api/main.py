"""FastAPI backend: thin HTTP wrapper over src/inference.py.

Run from the project root:
    uvicorn api.main:app --port 8000
Interactive docs:  http://127.0.0.1:8000/docs   (OpenAPI JSON at /openapi.json)

Why this exists: the Streamlit app can import src/inference.py directly, so the
API is OPTIONAL. It is useful when another client (a script, a mobile app, a
different service) needs the model without importing Python code. It adds no
logic of its own: validation limits and prediction come from `inference`.

Privacy: patient inputs are never logged. No authentication is included, so do
not expose this educational service publicly without adding it.
"""
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal, get_args

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

import inference as inf

from .middleware import SecurityMiddleware

logger = logging.getLogger("diabetes_api")
MAX_BATCH = 100
MAX_BODY_BYTES = 64 * 1024  # a full batch of 100 patients is about 20 KB

Gender = Literal["Female", "Male"]
Smoking = Literal["No Info", "current", "ever", "former", "never", "not current"]
assert get_args(Gender) == inf.GENDERS and get_args(Smoking) == inf.SMOKING_CATEGORIES, \
    "API enums are out of sync with src/inference.py"


def _limits(name: str) -> dict[str, float]:
    lo, hi = inf.HARD_LIMITS[name]
    return {"ge": lo, "le": hi}


EXAMPLE = inf.SAMPLE_PATIENTS["elevated_markers_with_comorbidities"]


class PatientInput(BaseModel):
    """One patient. Unknown fields are rejected."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [EXAMPLE]})

    gender: Gender = Field(description="Only Female and Male are supported.")
    age: float = Field(description="Age in years.", **_limits("age"))
    hypertension: Literal[0, 1] = Field(description="1 if the patient has hypertension.")
    heart_disease: Literal[0, 1] = Field(description="1 if the patient has heart disease.")
    smoking_history: Smoking
    bmi: float = Field(description="Body mass index (kg/m^2).", **_limits("bmi"))
    HbA1c_level: float = Field(description="HbA1c (%).", **_limits("HbA1c_level"))
    blood_glucose_level: float = Field(description="Blood glucose (mg/dL).",
                                       **_limits("blood_glucose_level"))


class PredictionResponse(BaseModel):
    risk_probability: float = Field(description="Calibrated probability of diabetes (0-1).")
    risk_percent: float = Field(description="risk_probability x 100, rounded to 1 decimal.")
    risk_display: str = Field(description='Display string that never implies certainty, '
                                          'e.g. "12.3%", "<0.1%" or ">99.9%".')
    risk_level: Literal["low", "moderate", "high", "very_high"]
    above_threshold: bool = Field(description="True if risk_probability >= decision_threshold.")
    decision_threshold: float
    interpretation: str
    warnings: list[str] = Field(description="Non-fatal notes, e.g. inputs outside training range.")
    model_version: str
    disclaimer: str


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    patients: list[PatientInput] = Field(min_length=1, max_length=MAX_BATCH)


class BatchResponse(BaseModel):
    count: int
    predictions: list[PredictionResponse]


class ModelUnavailable(Exception):
    """The model artifact failed to load at startup."""


def _error(status: int, error: str, message: str, details: list[dict[str, str]] | None = None,
           headers: dict[str, str] | None = None):
    body: dict[str, Any] = {"error": error, "message": message}
    if details is not None:
        body["details"] = details
    return JSONResponse(status_code=status, content=body, headers=headers)


def _loc_to_field(loc: tuple) -> str:
    out = ""
    for part in (p for p in loc if p != "body"):
        out += f"[{part}]" if isinstance(part, int) else (("." if out else "") + str(part))
    return out or "body"


def create_app(model_dir: str | Path | None = None) -> FastAPI:
    model_dir = Path(model_dir or os.getenv("DIABETES_MODEL_DIR", inf.DEFAULT_MODEL_DIR))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.predictor, app.state.load_error = None, None
        try:
            app.state.predictor = inf.load_predictor(model_dir)
            logger.info("Model %s loaded", app.state.predictor.model_version)
        except inf.ModelLoadError as exc:
            app.state.load_error = str(exc)
            logger.error("Model failed to load: %s", exc)
        yield

    app = FastAPI(
        title="Diabetes Risk Prediction API",
        version="1.0.0",
        description=("Educational diabetes risk-estimation service. **" + inf.DISCLAIMER + "**"),
        lifespan=lifespan,
    )

    app.add_middleware(SecurityMiddleware, max_body_bytes=MAX_BODY_BYTES)

    def predictor_of(request: Request) -> inf.DiabetesRiskPredictor:
        if request.app.state.predictor is None:
            raise ModelUnavailable
        return request.app.state.predictor

    # ----------------------------------------------------------- error handling
    @app.exception_handler(RequestValidationError)
    async def on_request_validation(_: Request, exc: RequestValidationError):
        details = [{"field": "body" if e["type"] == "json_invalid" else _loc_to_field(e["loc"]),
                    "message": e["msg"]} for e in exc.errors()]
        return _error(422, "validation_error", "The request body is invalid.", details)

    @app.exception_handler(inf.InputValidationError)
    async def on_input_validation(_: Request, exc: inf.InputValidationError):
        return _error(422, "validation_error", "The request body is invalid.", exc.errors)

    @app.exception_handler(ModelUnavailable)
    async def on_model_unavailable(request: Request, _: ModelUnavailable):
        return _error(503, "model_unavailable",
                      "The model is not loaded; check the server logs.")

    @app.exception_handler(Exception)
    async def on_unexpected(_: Request, exc: Exception):
        logger.exception("Unhandled error: %s", type(exc).__name__)  # no patient data logged
        return _error(500, "internal_error", "An unexpected error occurred.")

    @app.exception_handler(StarletteHTTPException)
    async def on_http_error(_: Request, exc: StarletteHTTPException):
        messages = {404: "Not found.", 405: "Method not allowed."}
        return _error(exc.status_code, "http_error", messages.get(exc.status_code, "Request failed."),
                      headers=exc.headers)

    # ---------------------------------------------------------------- endpoints
    @app.get("/", include_in_schema=False)
    def root():
        return {"service": "Diabetes Risk Prediction API", "docs": "/docs", "health": "/health"}

    @app.get("/health", tags=["service"], summary="Liveness and model status")
    def health(request: Request):
        p = request.app.state.predictor
        if p is None:
            return JSONResponse(status_code=503, content={
                "status": "unavailable", "model_loaded": False,
                "detail": request.app.state.load_error})
        return {"status": "ok", "model_loaded": True, "model_version": p.model_version}

    @app.get("/model-info", tags=["service"], summary="Model card: schema, metrics, limitations")
    def model_info(request: Request):
        return predictor_of(request).info()

    @app.post("/predict", response_model=PredictionResponse, tags=["prediction"],
              summary="Estimate diabetes risk for one patient")
    def predict(patient: PatientInput, request: Request):
        return predictor_of(request).predict(patient.model_dump())

    @app.post("/predict/batch", response_model=BatchResponse, tags=["prediction"],
              summary=f"Estimate risk for up to {MAX_BATCH} patients")
    def predict_batch(body: BatchRequest, request: Request):
        results = predictor_of(request).predict_batch([p.model_dump() for p in body.patients])
        return {"count": len(results), "predictions": results}

    return app


app = create_app()
