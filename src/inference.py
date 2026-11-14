"""Inference module: load the exported model, validate inputs, predict risk.

Single entry point used by both the FastAPI backend and the Streamlit app, so
validation and prediction logic exist in exactly one place.

    from inference import get_predictor
    predictor = get_predictor()
    result = predictor.predict({"gender": "Female", "age": 54, ...})

Training/inference consistency: the exported object bundles the FITTED
preprocessing pipeline, the classifier, the probability calibrator and the
decision threshold. Inference only builds a DataFrame with the training column
names and calls the same `RiskModel.predict_risk` used in Phases 5 and 6, so
there is no second copy of the preprocessing to drift out of sync.

Security note: joblib files are pickles and can execute code when loaded. The
loader verifies a SHA-256 checksum against model_card.json before unpickling.
Only load artifacts you produced yourself.

Educational risk-prediction tool, not a medical diagnostic system.

Run a demo:   python src/inference.py
Predict file: python src/inference.py --input patient.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:  # lets joblib resolve risk_model.RiskModel when unpickling
    sys.path.insert(0, str(_SRC))

import joblib
import numpy as np
import pandas as pd
import sklearn

import risk_model  # noqa: F401  (must be imported so the pickle can be restored)
from preprocessing import FEATURES

ROOT = _SRC.parent
DEFAULT_MODEL_DIR = ROOT / "models" / "final"
MODEL_FILE = "diabetes_risk_model.joblib"
CARD_FILE = "model_card.json"

# ------------------------------------------------------------- input schema
NUMERIC_FIELDS = ("age", "bmi", "HbA1c_level", "blood_glucose_level")
BINARY_FIELDS = ("hypertension", "heart_disease")
GENDERS = ("Female", "Male")  # "Other" (18 rows) was removed in Phase 2
SMOKING_CATEGORIES = ("No Info", "current", "ever", "former", "never", "not current")

# Hard limits: physically/clinically implausible values are rejected outright.
HARD_LIMITS = {
    "age": (0.0, 120.0),
    "bmi": (10.0, 100.0),
    "HbA1c_level": (3.0, 15.0),
    "blood_glucose_level": (50.0, 600.0),
}

# Presentation bands for the calibrated probability (the screening threshold
# itself comes from the model: it was chosen on validation data in Phase 5).
LOW_BAND_MAX = 0.05
VERY_HIGH_MIN = 0.50

DISCLAIMER = (
    "Educational risk-prediction tool only; not a medical diagnostic system and not "
    "clinically validated. Probabilities are calibrated to a single, partly synthetic "
    "dataset (about 8.8% diabetes prevalence among original records) and may not reflect "
    "any real population. Talk to a qualified healthcare professional about your health."
)

INTERPRETATIONS = {
    "low": "Estimated risk is in the lowest band for this model. This does not rule out "
           "diabetes.",
    "moderate": "Estimated risk is raised but below this model's screening threshold. "
                "This does not rule out diabetes.",
    "high": "Estimated risk is above this model's screening threshold. This is not a "
            "diagnosis; consider discussing HbA1c and glucose testing with a healthcare "
            "professional.",
    "very_high": "Estimated risk is very high relative to this dataset and above the "
                 "screening threshold. This is not a diagnosis; confirmatory testing and "
                 "clinical evaluation are needed.",
}

SAMPLE_PATIENTS = {
    "low_risk_young_adult": {
        "gender": "Female", "age": 25, "hypertension": 0, "heart_disease": 0,
        "smoking_history": "never", "bmi": 22.5, "HbA1c_level": 5.0,
        "blood_glucose_level": 90},
    "borderline_middle_aged": {
        "gender": "Male", "age": 52, "hypertension": 0, "heart_disease": 0,
        "smoking_history": "former", "bmi": 29.5, "HbA1c_level": 6.0,
        "blood_glucose_level": 140},
    "elevated_markers_with_comorbidities": {
        "gender": "Male", "age": 62, "hypertension": 1, "heart_disease": 0,
        "smoking_history": "former", "bmi": 32.8, "HbA1c_level": 6.8,
        "blood_glucose_level": 200},
    "high_risk_older_adult": {
        "gender": "Female", "age": 70, "hypertension": 1, "heart_disease": 1,
        "smoking_history": "never", "bmi": 34.0, "HbA1c_level": 7.8,
        "blood_glucose_level": 250},
}


# ---------------------------------------------------------------- exceptions
class InputValidationError(ValueError):
    """Raised for invalid patient data. `errors` is a list of {field, message}."""

    def __init__(self, errors: list[dict[str, str]]):
        self.errors = errors
        super().__init__("; ".join(f"{e['field']}: {e['message']}" for e in errors))


class ModelLoadError(RuntimeError):
    """Raised when the model artifact is missing, altered or cannot be loaded."""


# ---------------------------------------------------------------- validation
# Plain ASCII decimal numbers only. Python's float() also accepts underscores ("1_0"),
# non-ASCII digits and bytes, which would silently turn odd input into a valid number.
_NUMBER_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", re.ASCII)


def _to_float(value: Any) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("must be a number, not a boolean")
    if isinstance(value, (bytes, bytearray)):
        raise ValueError("must be a number")
    try:
        if isinstance(value, str):
            text = value.strip()
            if not _NUMBER_RE.fullmatch(text):
                raise ValueError
            x = float(text)
        else:
            x = float(value)
    except (TypeError, ValueError, OverflowError):  # OverflowError: e.g. 10**400
        raise ValueError("must be a number") from None
    if not math.isfinite(x):
        raise ValueError("must be a finite number")
    return x


def _to_binary(value: Any) -> int:
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, (int, float, np.integer, np.floating)) and value in (0, 1):
        return int(value)
    if isinstance(value, str) and value.strip() in ("0", "1"):
        return int(value.strip())
    raise ValueError("must be 0 (no) or 1 (yes)")


def _short(value: Any, limit: int = 40) -> str:
    """repr() capped in length so an error message can never echo a huge input back."""
    text = repr(value)
    return text if len(text) <= limit else text[:limit] + "..."


def _to_category(value: Any, allowed: tuple[str, ...]) -> str:
    if not isinstance(value, str):
        raise ValueError(f"must be one of {list(allowed)}")
    key = value.strip().lower().replace("_", " ")
    lookup = {a.lower(): a for a in allowed}
    if key in lookup:
        return lookup[key]
    hint = " (other genders had too few training samples to model)" if key == "other" else ""
    raise ValueError(f"must be one of {list(allowed)}; got {_short(value)}{hint}")


def validate_record(record: Any, training_ranges: Mapping[str, Any] | None = None
                    ) -> tuple[dict[str, Any], list[str]]:
    """Validate and normalize one patient record.

    Returns (clean_record, warnings). Raises InputValidationError listing EVERY
    problem found. Warnings flag values inside the hard limits but outside the
    range the model saw in training (the estimate is then an extrapolation).
    """
    if not isinstance(record, Mapping):
        raise InputValidationError(
            [{"field": "<record>", "message": "each patient record must be a dict/object"}])

    errors: list[dict[str, str]] = []
    for name in FEATURES:
        if name not in record:
            errors.append({"field": name, "message": "field is required"})
    for name in record:
        if name not in FEATURES:
            errors.append({"field": str(name),
                           "message": f"unexpected field (allowed: {', '.join(FEATURES)})"})

    clean: dict[str, Any] = {}
    for name in FEATURES:
        if name not in record:
            continue
        value = record[name]
        try:
            if name in NUMERIC_FIELDS:
                x = _to_float(value)
                lo, hi = HARD_LIMITS[name]
                if not lo <= x <= hi:
                    raise ValueError(f"must be between {lo:g} and {hi:g}; got {x:g}")
                clean[name] = x
            elif name in BINARY_FIELDS:
                clean[name] = _to_binary(value)
            elif name == "gender":
                clean[name] = _to_category(value, GENDERS)
            else:
                clean[name] = _to_category(value, SMOKING_CATEGORIES)
        except ValueError as exc:
            errors.append({"field": name, "message": str(exc)})
    if errors:
        raise InputValidationError(errors)

    warns: list[str] = []
    for name, (lo, hi) in (training_ranges or {}).items():
        if name in clean and not lo <= clean[name] <= hi:
            warns.append(f"{name}={clean[name]:g} is outside the range seen in training "
                         f"({lo:g} to {hi:g}); the estimate is an extrapolation and may be "
                         f"unreliable.")
    return clean, warns


def risk_display(probability: float) -> str:
    """Human-readable percentage that never implies certainty (use this in the UI)."""
    if probability < 0.001:
        return "<0.1%"
    if probability > 0.999:
        return ">99.9%"
    return f"{100 * probability:.1f}%"


def risk_level(probability: float, threshold: float) -> str:
    """Map a calibrated probability to a presentation band."""
    if probability >= VERY_HIGH_MIN:
        return "very_high"
    if probability >= threshold:
        return "high"
    if probability >= LOW_BAND_MAX:
        return "moderate"
    return "low"


# ----------------------------------------------------------------- predictor
class DiabetesRiskPredictor:
    """Validated, thread-safe-for-reads wrapper around the exported RiskModel."""

    def __init__(self, model: "risk_model.RiskModel", card: dict[str, Any]):
        self.model = model
        self.card = card
        self.threshold = float(model.threshold)
        self.model_version = card.get("model_version", "unknown")
        self._ranges = {k: tuple(v) for k, v in
                        card.get("input_schema", {}).get("training_ranges", {}).items()}
        est = model.pipeline.named_steps.get("model")
        if est is not None and hasattr(est, "n_jobs"):
            est.n_jobs = 1  # avoids thread-pool overhead on single-row requests
        if not LOW_BAND_MAX < self.threshold < VERY_HIGH_MIN:
            raise ModelLoadError(f"threshold {self.threshold} outside the expected band range")

    # ------------------------------------------------------------------ core
    def _frame(self, cleaned: list[dict[str, Any]]) -> pd.DataFrame:
        df = pd.DataFrame(cleaned, columns=list(FEATURES))
        return df.astype({**{f: "float64" for f in NUMERIC_FIELDS},
                          **{f: "int64" for f in BINARY_FIELDS}})

    def _run(self, records: list[Any], prefix: bool) -> list[dict[str, Any]]:
        if not records:
            raise InputValidationError(
                [{"field": "<records>", "message": "at least one record is required"}])
        cleaned, all_warnings, errors = [], [], []
        for i, rec in enumerate(records):
            try:
                c, w = validate_record(rec, self._ranges)
                cleaned.append(c)
                all_warnings.append(w)
            except InputValidationError as exc:
                for e in exc.errors:
                    field = f"[{i}].{e['field']}" if prefix else e["field"]
                    errors.append({"field": field, "message": e["message"]})
        if errors:
            raise InputValidationError(errors)
        probs = self.model.predict_risk(self._frame(cleaned))
        return [self._format(float(p), w) for p, w in zip(probs, all_warnings)]

    def _format(self, p: float, warns: list[str]) -> dict[str, Any]:
        level = risk_level(p, self.threshold)
        return {
            "risk_probability": p,
            "risk_percent": round(100 * p, 1),
            "risk_display": risk_display(p),
            "risk_level": level,
            "above_threshold": bool(p >= self.threshold),
            "decision_threshold": self.threshold,
            "interpretation": INTERPRETATIONS[level],
            "warnings": warns,
            "model_version": self.model_version,
            "disclaimer": DISCLAIMER,
        }

    # ---------------------------------------------------------------- public
    def predict(self, record: Mapping[str, Any]) -> dict[str, Any]:
        """Predict for one patient. Raises InputValidationError on bad input."""
        return self._run([record], prefix=False)[0]

    def predict_batch(self, records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Predict for many patients (all-or-nothing validation; errors name the row)."""
        return self._run(list(records), prefix=True)

    def info(self) -> dict[str, Any]:
        """Public model metadata (no file paths or internals)."""
        keys = ["model_name", "model_version", "algorithm", "calibration", "decision_threshold",
                "threshold_rule", "input_schema", "training_data", "validation_metrics",
                "test_metrics", "intended_use", "limitations", "library_versions",
                "created_at_utc", "disclaimer"]
        return {k: self.card[k] for k in keys if k in self.card}


# -------------------------------------------------------------------- loading
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_predictor(model_dir: str | Path | None = None,
                   verify_checksum: bool = True) -> DiabetesRiskPredictor:
    """Load the exported model and its card. Raises ModelLoadError on any problem.

    Location: the `model_dir` argument, else the DIABETES_MODEL_DIR environment
    variable, else models/final next to this project.
    """
    model_dir = Path(model_dir or os.environ.get("DIABETES_MODEL_DIR") or DEFAULT_MODEL_DIR)
    model_path, card_path = model_dir / MODEL_FILE, model_dir / CARD_FILE
    for p in (model_path, card_path):
        if not p.exists():
            raise ModelLoadError(f"{p.name} not found in {model_dir}. "
                                 "Run `python src/phase7_export.py` first.")
    try:
        card = json.loads(card_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ModelLoadError(f"{CARD_FILE} is not valid JSON: {exc}") from exc

    if verify_checksum:
        expected = card.get("artifact", {}).get("sha256")
        if not expected or _sha256(model_path) != expected:
            raise ModelLoadError("Checksum mismatch: the model file is missing its checksum "
                                 "or differs from the one recorded in the model card. "
                                 "Refusing to load it.")

    built_with = card.get("library_versions", {}).get("scikit-learn", "")
    if built_with and built_with.split(".")[:2] != sklearn.__version__.split(".")[:2]:
        warnings.warn(f"Model was built with scikit-learn {built_with} but "
                      f"{sklearn.__version__} is installed; results may differ or loading "
                      "may fail. Install the same version.", RuntimeWarning, stacklevel=2)
    try:
        model = joblib.load(model_path)
    except Exception as exc:  # unpickling can fail in many ways
        raise ModelLoadError(f"Could not load model file: {type(exc).__name__}: {exc}") from exc
    if not isinstance(model, risk_model.RiskModel):
        raise ModelLoadError(f"Unexpected object in model file: {type(model).__name__}")
    return DiabetesRiskPredictor(model, card)


@lru_cache(maxsize=1)
def get_predictor() -> DiabetesRiskPredictor:
    """Load once per process and reuse (use this from the app)."""
    return load_predictor()


# ------------------------------------------------------------------------ CLI
def _main() -> int:
    ap = argparse.ArgumentParser(description="Diabetes risk inference (educational tool)")
    ap.add_argument("--input", help="JSON file with one patient object or a list of them")
    args = ap.parse_args()
    try:
        predictor = load_predictor()
        if args.input:
            data = json.loads(Path(args.input).read_text(encoding="utf-8"))
            items = {f"record_{i}": r for i, r in enumerate(data if isinstance(data, list) else [data])}
        else:
            items = SAMPLE_PATIENTS
        results = predictor.predict_batch(items.values())
    except (ModelLoadError, InputValidationError, OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"Model {predictor.model_version} | decision threshold {predictor.threshold:.4f}\n")
    for (name, rec), res in zip(items.items(), results):
        print(f"{name}: {res['risk_display']:>7}  level={res['risk_level']:<9} "
              f"above_threshold={res['above_threshold']}")
        for w in res["warnings"]:
            print(f"    warning: {w}")
    print("\n" + DISCLAIMER)
    return 0


if __name__ == "__main__":
    sys.exit(_main())
