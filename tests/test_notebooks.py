"""Checks on the teaching notebooks: valid, executed, error-free, and consistent with the project's rules."""
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"
NAMES = ["01_data_exploration", "02_data_preprocessing", "03_feature_engineering_and_splitting",
         "04_model_training", "05_hyperparameter_tuning", "06_model_evaluation_and_explainability",
         "07_final_prediction_demo"]
PATHS = [NB_DIR / f"{n}.ipynb" for n in NAMES]


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_readme_and_requirements_exist():
    assert (NB_DIR / "README.md").exists()
    assert (ROOT / "requirements-notebooks.txt").exists()
    text = (NB_DIR / "README.md").read_text(encoding="utf-8")
    assert all(f"{n}.ipynb" in text for n in NAMES)


@pytest.mark.parametrize("path", PATHS, ids=NAMES)
def test_notebook_valid_executed_and_clean(path):
    nb = _load(path)
    assert nb["nbformat"] == 4 and nb["metadata"]["kernelspec"]["name"] == "python3"
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code and all(c["outputs"] for c in code[1:]), "every code cell after setup should show output"
    for c in code:
        assert not any(o["output_type"] == "error" for o in c["outputs"])
    blob = json.dumps(nb)
    assert not re.search(r"/(home|tmp|root|Users)/\w", blob), "absolute paths leaked into the notebook"
    first = "".join(nb["cells"][0]["source"])
    assert first.startswith("#") and "not a medical device" in first.lower()


@pytest.mark.parametrize("path", PATHS, ids=NAMES)
def test_is_synthetic_never_used_as_model_input(path):
    nb = _load(path)
    src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert not re.search(r"FEATURES\s*(\+|=).*is_synthetic", src)
    assert not re.search(r"\.fit\([^)]*is_synthetic", src)
