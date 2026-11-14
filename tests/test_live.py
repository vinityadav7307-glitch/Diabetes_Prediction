"""Live tests: real uvicorn and Streamlit servers, real HTTP, and a headless browser.

Slower (about 1 minute). Skip with:  pytest -m "not live"
"""
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest

import inference as inf
from conftest import free_port

pytestmark = pytest.mark.live
ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_LABEL = "Older adult, raised HbA1c and glucose"
EXAMPLE = inf.SAMPLE_PATIENTS["elevated_markers_with_comorbidities"]
SLUGS = ["", "project", "predict", "performance", "explorer", "about"]


def wait_until(url, check, timeout=90):
    end, last = time.time() + timeout, None
    while time.time() < end:
        try:
            if check(httpx.get(url, timeout=3)):
                return
        except httpx.HTTPError as exc:
            last = exc
        time.sleep(0.5)
    raise RuntimeError(f"{url} did not become ready: {last}")


def start(cmd, tmp_path_factory, name):
    log = open(tmp_path_factory.mktemp(name) / "server.log", "w")
    return subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)


@pytest.fixture(scope="module")
def api_url(tmp_path_factory):
    port = free_port()
    proc = start([sys.executable, "-m", "uvicorn", "api.main:app", "--port", str(port),
                  "--log-level", "warning"], tmp_path_factory, "api")
    url = f"http://127.0.0.1:{port}"
    try:
        wait_until(url + "/health", lambda r: r.status_code == 200)
        yield url
    finally:
        proc.terminate()
        proc.wait(timeout=15)


@pytest.fixture(scope="module")
def app_url(tmp_path_factory):
    port = free_port()
    proc = start([sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py",
                  "--server.port", str(port), "--server.headless", "true",
                  "--browser.gatherUsageStats", "false"], tmp_path_factory, "app")
    url = f"http://127.0.0.1:{port}"
    try:
        wait_until(url + "/_stcore/health", lambda r: r.text.strip() == "ok")
        yield url
    finally:
        proc.terminate()
        proc.wait(timeout=15)


# ------------------------------------------------------------------------ API
def test_live_api_predictions_match_the_module(api_url, predictor):
    for rec in inf.SAMPLE_PATIENTS.values():
        r = httpx.post(api_url + "/predict", json=rec, timeout=10)
        assert r.status_code == 200 and r.json() == predictor.predict(rec)


def test_live_api_validation_and_headers(api_url):
    bad = httpx.post(api_url + "/predict", json={**EXAMPLE, "age": -4, "gender": "Other"})
    assert bad.status_code == 422 and bad.json()["error"] == "validation_error"
    assert {d["field"] for d in bad.json()["details"]} == {"age", "gender"}
    assert bad.headers["cache-control"] == "no-store"
    assert httpx.get(api_url + "/nope").json()["error"] == "http_error"


def test_live_api_rejects_oversized_and_chunked_bodies_and_survives(api_url):
    big = httpx.post(api_url + "/predict", content=b"x" * 200_000,
                     headers={"content-type": "application/json"})
    assert big.status_code == 413
    chunked = httpx.post(api_url + "/predict", headers={"content-type": "application/json"},
                         content=(b"x" * 30_000 for _ in range(10)))
    assert chunked.status_code == 413
    assert httpx.get(api_url + "/health").status_code == 200


def test_live_api_handles_concurrent_requests_consistently(api_url, predictor):
    expected = predictor.predict(EXAMPLE)

    def call(_):
        return httpx.post(api_url + "/predict", json=EXAMPLE, timeout=20)
    with ThreadPoolExecutor(max_workers=16) as pool:
        responses = list(pool.map(call, range(80)))
    assert all(r.status_code == 200 and r.json() == expected for r in responses)


def test_live_api_docs_are_served(api_url):
    assert httpx.get(api_url + "/docs").status_code == 200
    assert {"/predict", "/predict/batch", "/health", "/model-info"} <= \
           set(httpx.get(api_url + "/openapi.json").json()["paths"])


# ------------------------------------------------------------------ Streamlit
def test_live_streamlit_is_serving(app_url):
    assert httpx.get(app_url + "/").status_code == 200
    assert httpx.get(app_url + "/_stcore/health").text.strip() == "ok"


playwright_sync = pytest.importorskip("playwright.sync_api", reason="playwright not installed")


@pytest.fixture(scope="module")
def browser():
    with playwright_sync.sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception as exc:  # browser binaries missing
            pytest.skip(f"chromium unavailable: {exc}")
        yield b
        b.close()


def settle(page, extra_ms=2500):
    page.wait_for_selector('[data-testid="stMain"]', timeout=45000)
    page.wait_for_timeout(extra_ms)


def estimate_in_browser(page, app_url):
    page.goto(app_url + "/predict")
    settle(page)
    page.locator('[data-testid="stSelectbox"]').first.click()
    page.get_by_role("option", name=EXAMPLE_LABEL).click()
    page.wait_for_timeout(1500)
    page.get_by_role("button", name="Estimate risk").click()
    page.wait_for_selector(".dr-prob", timeout=30000)


def test_browser_result_matches_the_api(app_url, api_url, browser):
    page = browser.new_context(viewport={"width": 1280, "height": 1800}).new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    estimate_in_browser(page, app_url)
    api = httpx.post(api_url + "/predict", json=EXAMPLE).json()
    assert page.locator(".dr-prob").inner_text().strip() == api["risk_display"]
    assert "Predicted class 1" in page.locator(".dr-class").inner_text()
    assert "not a diagnosis" in page.inner_text('[data-testid="stMain"]')
    assert page.locator('[data-testid="stException"]').count() == 0
    assert errors == []


def test_browser_changed_example_replaces_the_estimate(app_url, browser):
    page = browser.new_context(viewport={"width": 1280, "height": 1800}).new_page()
    estimate_in_browser(page, app_url)
    page.locator('[data-testid="stSelectbox"]').first.click()
    page.get_by_role("option", name="Young adult, normal markers").click()
    page.wait_for_timeout(2000)
    assert page.locator(".dr-prob").count() == 0  # stale estimate removed
    page.get_by_role("button", name="Estimate risk").click()
    page.wait_for_selector(".dr-prob", timeout=30000)
    assert page.locator(".dr-prob").inner_text().strip() == "<0.1%"


@pytest.mark.parametrize("slug", SLUGS)
@pytest.mark.parametrize("width", [390, 1280])
def test_every_page_renders_without_errors_or_sideways_scroll(app_url, browser, slug, width):
    page = browser.new_context(viewport={"width": width, "height": 900}).new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(f"{app_url}/{slug}")
    settle(page, 3500 if slug in ("performance", "explorer") else 2000)
    assert page.locator('[data-testid="stException"]').count() == 0
    assert page.locator("h1").count() >= 1
    overflow = page.evaluate("""() => {
        const m = document.querySelector('[data-testid="stMain"]');
        return Math.max(m.scrollWidth - m.clientWidth, document.documentElement.scrollWidth - window.innerWidth);
    }""")
    assert overflow <= 1, f"{slug or 'home'} at {width}px scrolls sideways by {overflow}px"
    assert errors == []


def test_browser_works_in_dark_mode(app_url, browser):
    ctx = browser.new_context(viewport={"width": 1280, "height": 1800}, color_scheme="dark")
    page = ctx.new_page()
    estimate_in_browser(page, app_url)
    assert page.locator('[data-testid="stException"]').count() == 0
    fg = page.evaluate("getComputedStyle(document.querySelector('.dr-prob')).color")
    bg = page.evaluate("getComputedStyle(document.querySelector('[data-testid=\"stApp\"]')).backgroundColor")

    def lum(rgb):
        r, g, b = [int(x) for x in rgb[rgb.index("(") + 1:rgb.index(")")].split(",")[:3]]
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
    assert abs(lum(fg) - lum(bg)) > 100, f"low contrast in dark mode: text {fg} on {bg}"
