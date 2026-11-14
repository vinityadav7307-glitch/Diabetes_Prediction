"""Deployment-readiness checks (Phase 10): packaging, paths, secrets and documentation."""
import json
import re
from importlib.metadata import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQ = ROOT / "requirements.txt"


def requirement_lines(path):
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.lstrip().startswith(("#", "-r"))]


def test_runtime_requirements_are_exactly_pinned():
    lines = requirement_lines(REQ)
    assert lines and all(re.fullmatch(r"[A-Za-z0-9_.\-]+==\d[\w.]*", ln) for ln in lines), lines


def test_scikit_learn_pin_matches_the_model_card():
    card = json.loads((ROOT / "models/final/model_card.json").read_text(encoding="utf-8"))
    pins = dict(ln.split("==") for ln in requirement_lines(REQ))
    built = card["library_versions"]
    for lib in ("scikit-learn", "numpy", "pandas", "scipy", "joblib"):
        assert pins[lib] == built[lib], f"{lib}: pinned {pins[lib]}, model built with {built[lib]}"


def test_app_requirements_exclude_api_and_test_tools():
    names = {ln.split("==")[0].lower() for ln in requirement_lines(REQ)}
    assert not names & {"fastapi", "uvicorn", "httpx", "pytest", "pytest-cov", "playwright",
                        "shap", "matplotlib", "seaborn", "pydantic"}
    for extra in ("requirements-api.txt", "requirements-dev.txt"):
        assert (ROOT / extra).exists()
    assert "fastapi" in (ROOT / "requirements-api.txt").read_text()
    assert "pytest" in (ROOT / "requirements-dev.txt").read_text()


def test_documented_python_version_matches_package_requirements():
    needs = metadata("numpy")["Requires-Python"]            # for example ">=3.12"
    minimum = tuple(int(x) for x in re.search(r">=(\d+)\.(\d+)", needs).groups())
    for doc in ("README.md", "docs/DEPLOYMENT.md"):
        text = (ROOT / doc).read_text(encoding="utf-8")
        assert f"{minimum[0]}.{minimum[1]}" in text, f"{doc} does not state Python {minimum}"


def test_no_absolute_local_paths_in_code_config_or_docs():
    pattern = re.compile(r"(/home/\w+|/root/|/Users/\w+|[A-Za-z]:\\Users|/tmp/claude)")
    files = [p for folder in ("src", "app", "api", "tests", "docs", ".streamlit")
             for p in (ROOT / folder).rglob("*") if p.is_file() and p.suffix in
             {".py", ".md", ".toml", ".json", ".txt", ".example"} and p.name != "test_deployment.py"]
    files += [ROOT / "README.md", ROOT / "run_app.py", ROOT / "pytest.ini"]
    hits = [f"{p.relative_to(ROOT)}: {m.group(0)}" for p in files
            for m in pattern.finditer(p.read_text(encoding="utf-8"))]
    assert not hits, hits


def test_app_entry_point_and_config_exist_where_the_docs_say():
    assert (ROOT / "app" / "streamlit_app.py").exists()
    assert "app/streamlit_app.py" in (ROOT / "docs/DEPLOYMENT.md").read_text(encoding="utf-8")
    assert (ROOT / ".streamlit" / "config.toml").exists()


def test_every_file_to_be_committed_is_under_github_warning_size():
    ignored = (ROOT / "models" / "phase4", ROOT / "models" / "phase5", ROOT / ".git",
               ROOT / ".pytest_cache")
    big = [str(p.relative_to(ROOT)) for p in ROOT.rglob("*")
           if p.is_file() and "__pycache__" not in p.parts and not any(i in p.parents for i in ignored)
           and p.stat().st_size > 50 * 1024 * 1024]
    assert not big, big


def test_secrets_are_ignored_and_none_are_committed():
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for rule in (".env", ".streamlit/secrets.toml", "models/phase4/", "models/phase5/"):
        assert rule in ignore
    assert (ROOT / ".streamlit" / "secrets.toml.example").exists()
    # the template must contain only comments, never a live value
    template = (ROOT / ".streamlit" / "secrets.toml.example").read_text(encoding="utf-8")
    assert all(ln.strip().startswith("#") or not ln.strip() for ln in template.splitlines())
    assert not any("st.secrets" in p.read_text(encoding="utf-8") for p in (ROOT / "app").rglob("*.py"))


def test_model_files_are_protected_from_line_ending_conversion():
    attrs = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert re.search(r"\*\.joblib\s+binary", attrs)


def test_api_launcher_binds_to_localhost_only():
    launcher = (ROOT / "run_app.py").read_text(encoding="utf-8")
    assert '"--host", "127.0.0.1"' in launcher
    for doc in ("README.md", "docs/DEPLOYMENT.md", "docs/API.md"):
        text = " ".join((ROOT / doc).read_text(encoding="utf-8").lower().split())
        assert "no authentication" in text and "rate limiting" in text, doc


def test_documentation_carries_the_medical_disclaimer():
    for doc in ("README.md", "docs/FINAL_REPORT.md", "docs/DEPLOYMENT.md"):
        text = (ROOT / doc).read_text(encoding="utf-8").lower()
        assert "not a medical" in text or "not a diagnostic" in text, doc
        assert "educational" in text, doc
    assert "not a diagnosis" in (ROOT / "README.md").read_text(encoding="utf-8").lower()


def test_documented_commands_reference_files_that_exist():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for match in re.findall(r"python (src/phase\d_\w+\.py)", readme):
        assert (ROOT / match).exists(), match
    for doc in ("README.md", "docs/DEPLOYMENT.md"):
        for match in re.findall(r"\(((?:docs|reports)/[\w./-]+\.md)\)|`((?:docs|reports)/[\w./-]+\.md)`",
                                (ROOT / doc).read_text(encoding="utf-8")):
            path = match[0] or match[1]
            assert (ROOT / path).exists(), f"{doc} links to missing {path}"
