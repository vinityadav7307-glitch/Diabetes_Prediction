"""Reusable model definitions and full sklearn pipelines.

Each model is a Pipeline: features (engineering + encoding/scaling) -> classifier.
Because preprocessing lives inside the pipeline, it is fitted on whatever
training data is passed to .fit() and nothing else (no test/validation leakage).

Baseline hyperparameters are deliberately sensible defaults, not tuned.
Tuning happens in Phase 5 using validation data only.
"""
from sklearn.ensemble import (GradientBoostingClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from features import build_feature_pipeline

SEED = 42
MODEL_NAMES = ["LogisticRegression", "DecisionTree", "RandomForest",
               "GradientBoosting", "HistGradientBoosting"]


def get_classifier(name: str):
    """Return a fresh, unfitted classifier."""
    classifiers = {
        # Scaled inputs, L2 regularization (default C=1.0)
        "LogisticRegression": LogisticRegression(max_iter=2000, random_state=SEED),
        # Depth/leaf limits stop the tree memorizing the training data
        "DecisionTree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=50,
                                               random_state=SEED),
        "RandomForest": RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                               n_jobs=-1, random_state=SEED),
        "GradientBoosting": GradientBoostingClassifier(random_state=SEED),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=SEED),
    }
    return classifiers[name]


def build_model_pipeline(name: str, engineer: bool = True) -> Pipeline:
    """Unfitted pipeline. Only Logistic Regression gets scaled numeric inputs."""
    scale = name == "LogisticRegression"
    return Pipeline([
        ("features", build_feature_pipeline(scale_numeric=scale, engineer=engineer)),
        ("model", get_classifier(name)),
    ])
