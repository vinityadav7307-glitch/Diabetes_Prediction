"""Deployable model wrapper: pipeline + probability calibrator + operating threshold.

Why a wrapper: models trained with synthetic (all-diabetic) rows see a prevalence
of ~35% instead of the real ~8.8%, so raw probabilities are inflated. A calibrator
fitted on OUT-OF-FOLD predictions for original rows maps scores back to
real-world risk. The wrapper keeps pipeline, calibrator and threshold together so
the app cannot mix them up.

NOTE: this module must be importable (src/ on sys.path) when the saved
.joblib file is loaded, e.g. by the Streamlit app in Phase 7/8.
"""
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


class ScoreCalibrator:
    """Monotone map from raw model score to calibrated probability."""

    def __init__(self, method: str = "sigmoid"):
        assert method in ("sigmoid", "isotonic")
        self.method = method

    @staticmethod
    def _logit(s):
        s = np.clip(np.asarray(s, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(s / (1 - s)).reshape(-1, 1)

    def fit(self, scores, y):
        scores = np.asarray(scores, dtype=float)
        if self.method == "isotonic":
            self.model_ = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            self.model_.fit(scores, y)
        else:  # Platt scaling on the logit of the score
            self.model_ = LogisticRegression(C=1e6, max_iter=1000)
            self.model_.fit(self._logit(scores), y)
        return self

    def predict(self, scores):
        if self.method == "isotonic":
            return self.model_.predict(np.asarray(scores, dtype=float))
        return self.model_.predict_proba(self._logit(scores))[:, 1]


class RiskModel:
    """Pipeline + calibrator + threshold. Educational risk estimate, not a diagnosis."""

    def __init__(self, pipeline, calibrator, threshold: float, metadata: dict | None = None):
        self.pipeline = pipeline
        self.calibrator = calibrator
        self.threshold = float(threshold)
        self.metadata = metadata or {}

    def predict_raw(self, X):
        """Uncalibrated score from the underlying pipeline (1-D array)."""
        return self.pipeline.predict_proba(X)[:, 1]

    def predict_risk(self, X):
        """Calibrated probability of diabetes (1-D array)."""
        return self.calibrator.predict(self.predict_raw(X))

    def predict_label(self, X, threshold: float | None = None):
        """1 if calibrated risk >= threshold (default: the selected operating threshold)."""
        t = self.threshold if threshold is None else threshold
        return (self.predict_risk(X) >= t).astype(int)
