"""Feature engineering and the full feature pipeline (extends preprocessing.py).

All engineered features are rule-based from the input columns only (no target
information), so they cannot leak labels and are computed identically at
prediction time in the app. Whether they actually help is decided later using
training/validation data only (Phase 4/5), never the test set.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from preprocessing import (BINARY_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES)

IMPUTED_BMI = 27.32  # value found in ~25% of rows; likely imputed
ENGINEERED_BINARY = ["bmi_imputed", "hba1c_ge_6_5", "glucose_ge_200"]
ENGINEERED_CATEGORICAL = ["bmi_category"]
BMI_LABELS = ["underweight", "normal", "overweight", "obese"]


def add_engineered_features(X: pd.DataFrame) -> pd.DataFrame:
    """Add rule-based features. Returns a copy; input is not modified.

    bmi_imputed    : 1 if BMI equals the suspected imputed value 27.32
    hba1c_ge_6_5   : 1 if HbA1c >= 6.5 (ADA diabetes threshold)
    glucose_ge_200 : 1 if glucose >= 200 mg/dL (ADA random-glucose threshold)
    bmi_category   : WHO bands (<18.5, 18.5-25, 25-30, >=30)
    """
    X = X.copy()
    X["bmi_imputed"] = (X["bmi"].round(2) == IMPUTED_BMI).astype(int)
    X["hba1c_ge_6_5"] = (X["HbA1c_level"] >= 6.5).astype(int)
    X["glucose_ge_200"] = (X["blood_glucose_level"] >= 200).astype(int)
    X["bmi_category"] = pd.cut(
        X["bmi"], bins=[-np.inf, 18.5, 25, 30, np.inf], labels=BMI_LABELS, right=False
    ).astype(str)
    return X


def build_feature_pipeline(scale_numeric: bool = True, engineer: bool = True) -> Pipeline:
    """Return an UNFITTED pipeline: [feature engineering] -> encode/scale.

    engineer=False reproduces the base 8-feature set (used for ablation).
    Fit only on training data. Unknown categories are ignored at prediction time.
    """
    bin_cols = BINARY_FEATURES + (ENGINEERED_BINARY if engineer else [])
    cat_cols = CATEGORICAL_FEATURES + (ENGINEERED_CATEGORICAL if engineer else [])
    numeric = StandardScaler() if scale_numeric else "passthrough"

    encoder = ColumnTransformer(
        transformers=[
            ("num", numeric, NUMERIC_FEATURES),
            ("bin", "passthrough", bin_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                  drop="if_binary"), cat_cols),
        ],
        remainder="drop",  # is_synthetic / diabetes can never pass through
        verbose_feature_names_out=False,
    )
    encoder.set_output(transform="pandas")

    steps = []
    if engineer:
        steps.append(("engineer", FunctionTransformer(add_engineered_features)))
    steps.append(("encode", encoder))
    return Pipeline(steps)
