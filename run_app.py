"""Preflight checks and launcher for the complete application (Windows, macOS, Linux).

Run from the project root:
    python run_app.py            # run the checks, then start the Streamlit app (port 8501)
    python run_app.py --api      # also start the optional FastAPI backend (port 8000)
    python run_app.py --check    # run the checks only and exit (0 = ready, 1 = problem)

Options: --app-port 8501  --api-port 8000

Educational risk-prediction tool, not a medical diagnostic system.
"""
from __future__ import annotations

import argparse
import importlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

APP_IMPORTS = ["streamlit", "altair", "pandas", "numpy", "scipy", "sklearn", "joblib"]
API_IMPORTS = ["fastapi", "uvicorn"]
ASSET_RE = re.compile(r"""["']((?:reports|data)/[A-Za-z0-9_./-]+\.(?:csv|png|json))["']""")
IMAGE_RE = re.compile(r"""show_image\(\s*["']([\w.-]+\.png)["']""")


def referenced_assets() -> list[Path]:
    """Every data/report/figure file the Streamlit app reads, found by scanning its code."""
    found: set[Path] = set()
    for py in (ROOT / "app").rglob("*.py"):
        text = py.read_text(encoding="utf-8")
        found.update(ROOT / m for m in ASSET_RE.findall(text))
        found.update(ROOT / "reports" / "figures" / "phase6" / m for m in IMAGE_RE.findall(text))
    return sorted(found)


def preflight(with_api: bool = False) -> list[tuple[str, bool, str]]:
    """Return (check name, passed, detail) tuples."""
    results: list[tuple[str, bool, str]] = []

    def add(name: str, ok: bool, detail: str = "") -> None:
        results.append((name, ok, detail))

    add("Python 3.10 or newer", sys.version_info >= (3, 10), sys.version.split()[0])

    for name in APP_IMPORTS + (API_IMPORTS if with_api else []):
        try:
            module = importlib.import_module(name)
            add(f"import {name}", True, getattr(module, "__version__", ""))
        except ImportError as exc:
            add(f"import {name}", False, f"{exc}. Run: pip install -r requirements.txt")

    model_dir = ROOT / "models" / "final"
    card_path = model_dir / "model_card.json"
    for rel in ("diabetes_risk_model.joblib", "model_card.json"):
        add(f"file models/final/{rel}", (model_dir / rel).exists(),
            "" if (model_dir / rel).exists() else "run: python src/phase7_export.py")

    try:
        import sklearn
        import inference as inf

        built = json.loads(card_path.read_text(encoding="utf-8"))["library_versions"]["scikit-learn"]
        same = built.split(".")[:2] == sklearn.__version__.split(".")[:2]
        add("scikit-learn matches the model", same,
            f"model built with {built}, installed {sklearn.__version__}")
        predictor = inf.load_predictor()
        add("model loads and checksum matches", True, f"version {predictor.model_version}")
        result = predictor.predict(inf.SAMPLE_PATIENTS["borderline_middle_aged"])
        add("sample prediction is valid", 0.0 <= result["risk_probability"] <= 1.0,
            result["risk_display"])
    except Exception as exc:  # report any failure as a failed check, not a crash
        add("model loads and predicts", False, f"{type(exc).__name__}: {exc}")

    assets = referenced_assets()
    missing = [p for p in assets if not p.exists()]
    if not assets:
        add("data and report files used by the app", False,
            "no app code found; run this from the project folder")
    else:
        add(f"{len(assets)} data and report files used by the app exist", not missing,
            "missing: " + ", ".join(str(p.relative_to(ROOT)) for p in missing) if missing else "")
    return results


def print_report(results: list[tuple[str, bool, str]]) -> bool:
    for name, ok, detail in results:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" ({detail})" if detail else ""))
    return all(ok for _, ok, _ in results)


def main() -> int:
    ap = argparse.ArgumentParser(description="Check and run the diabetes risk app")
    ap.add_argument("--api", action="store_true", help="also start the FastAPI backend")
    ap.add_argument("--check", action="store_true", help="run the checks only")
    ap.add_argument("--app-port", type=int, default=8501)
    ap.add_argument("--api-port", type=int, default=8000)
    args = ap.parse_args()

    print("Preflight checks")
    if not print_report(preflight(args.api)):
        print("\nFix the failed checks above, then run this command again.")
        return 1
    if args.check:
        print("\nAll checks passed.")
        return 0

    commands = [[sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "streamlit_app.py"),
                 "--server.port", str(args.app_port)]]
    print(f"\nStarting the app at http://localhost:{args.app_port}")
    if args.api:
        commands.append([sys.executable, "-m", "uvicorn", "api.main:app",
                         "--host", "127.0.0.1", "--port", str(args.api_port)])  # local only: no auth or rate limiting
        print(f"Starting the API at http://localhost:{args.api_port}/docs")
    print("Press Ctrl+C to stop.\n")

    procs = [subprocess.Popen(cmd, cwd=ROOT) for cmd in commands]
    try:
        while all(p.poll() is None for p in procs):
            time.sleep(1)
        print("A server stopped unexpectedly; shutting down.")
        return 1
    except KeyboardInterrupt:
        print("\nStopping...")
        return 0
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()


if __name__ == "__main__":
    sys.exit(main())
