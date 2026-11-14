"""Shared preprocessing definitions for the diabetes project.

Single source of truth for column names and the sklearn preprocessing pipeline.
The pipeline is only DEFINED here. It must be fit on training data only
(Phase 3/4) so no test-set statistics leak into scaling or encoding.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "diabetes"
FLAG = "is_synthetic"  # metadata used ONLY for splitting; never a model input

NUMERIC_FEATURES = ["age", "bmi", "HbA1c_level", "blood_glucose_level"]
BINARY_FEATURES = ["hypertension", "heart_disease"]
CATEGORICAL_FEATURES = ["gender", "smoking_history"]
FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES


def get_xy(df: pd.DataFrame):
    """Return (X, y) using only the approved model features."""
    X = df[FEATURES].copy()
    y = df[TARGET].astype(int).copy()
    assert FLAG not in X.columns and TARGET not in X.columns, "Leakage column in X"
    return X, y


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Build an UNFITTED ColumnTransformer.

    scale_numeric=True  -> for Logistic Regression (needs scaled inputs)
    scale_numeric=False -> for tree models (scale-invariant)
    Unknown categories at prediction time are ignored (all-zero one-hot row),
    so the Streamlit app will not crash on unseen values.
    """
    numeric = StandardScaler() if scale_numeric else "passthrough"
    pre = ColumnTransformer(
        transformers=[
            ("num", numeric, NUMERIC_FEATURES),
            ("bin", "passthrough", BINARY_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop="if_binary"),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",  # drops is_synthetic and the target if present
        verbose_feature_names_out=False,
    )
    pre.set_output(transform="pandas")
    return pre
