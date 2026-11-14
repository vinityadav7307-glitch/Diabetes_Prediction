# Deployment guide: GitHub and Streamlit Community Cloud

> Educational project, not a medical diagnostic system. Keep the disclaimers in the app when you deploy it.

## What has and has not been verified

| Item | Status |
|---|---|
| Repository is small enough for GitHub (40.75 MiB packed, largest file 19.5 MB, limit is 100 MB per file) | Verified on a throwaway repo built from this project |
| `requirements.txt` installs into an empty virtual environment with no conflicts (`pip check` clean) | Verified (Python 3.13, 12 seconds) |
| Model loads and passes its SHA-256 check from a fresh clone, run from an unrelated directory | Verified |
| All 6 pages render with no errors at 390 px and 1280 px, and an estimate can be produced, from that clean environment | Verified with a headless browser |
| No absolute local paths in code or config (all paths derive from `__file__`) | Verified by search |
| App memory use after loading the model and using every page | About 470 MB (measured locally) |
| Full test suite on a fresh clone | See `PROJECT_PROGRESS.md` for the final result |
| **Deployed on Streamlit Community Cloud** | **Not done.** Deploying needs your GitHub and Streamlit accounts, which this environment cannot access. Nothing below claims a live deployment. Follow the steps and tick the post-deployment checklist yourself. |

## 1. Put the project on GitHub

Create an empty repository on GitHub (no README, no `.gitignore`, no licence, so the first push has no conflicts). Then, from the project folder:

```bash
git init -b main
git add .
git status                      # review: no .venv, no secrets.toml, no models/phase4 or phase5
git commit -m "Diabetes Risk Explorer: model, app, API and tests"
git remote add origin https://github.com/<your-username>/<repository-name>.git
git push -u origin main
```

Windows (PowerShell or Git Bash) uses the same commands. `.gitattributes` marks `*.joblib` as binary so Windows line-ending settings cannot alter the model file; if they did, the checksum test would refuse to load it.

Before pushing, check two things:

1. **Dataset licence.** The project does not record where `diabetes_dataset.csv` came from or its terms. If you may not redistribute it, do not push `data/raw/`. The app itself needs only `data/processed/diabetes_clean.csv` and the files under `reports/`.
2. **No secrets.** None are used. `.gitignore` excludes `.env` and `.streamlit/secrets.toml` as a precaution.

Choose a licence (for example MIT for the code) and add a `LICENSE` file if you want others to reuse it.

## 2. Deploy on Streamlit Community Cloud

1. Sign in at <https://share.streamlit.io> with the GitHub account that owns the repository, and allow access to it.
2. Choose **Create app** and then deploy from an existing repository.
3. Fill in:
   - **Repository:** `<your-username>/<repository-name>`
   - **Branch:** `main`
   - **Main file path:** `app/streamlit_app.py`
4. Open **Advanced settings**:
   - **Python version:** choose **3.13** (or 3.12). **Do not pick 3.11 or older:** `numpy 2.5` and `scipy 1.18` require Python 3.12 or newer.
   - **Secrets:** leave empty. The app needs none.
5. Click **Deploy**. The first build installs `requirements.txt` from the repository root. `requirements-api.txt` and `requirements-dev.txt` are not read, so the API and test tools are not installed, which keeps the build small.

The repository root also holds `.streamlit/config.toml` (theme, hidden usage statistics), which Streamlit Community Cloud applies automatically.

### Post-deployment checklist

Tick these on the live URL yourself:

- [ ] Home page loads with no red error box.
- [ ] **Check risk**: pick the example "Older adult, raised HbA1c and glucose", press **Estimate risk**. Expect class 1, band very high, `>99.9%`.
- [ ] Pick "Young adult, normal markers" and estimate. Expect `<0.1%`.
- [ ] Enter HbA1c 12 and glucose 400: expect an out-of-range warning, not an error.
- [ ] **Model performance** and **Data explorer** show charts and images.
- [ ] The medical disclaimer is visible on the Check risk page and in the footer.
- [ ] On a phone, no page scrolls sideways.
- [ ] **About** page shows model version `1.0.0`.

### Secrets and environment variables

- No secrets are required. Never commit `.streamlit/secrets.toml` or `.env`.
- `.streamlit/secrets.toml.example` documents the format. On Streamlit Community Cloud, paste secrets into **App settings, Secrets**. Top-level secret keys are also available as environment variables.
- The only optional setting is `DIABETES_MODEL_DIR` (a folder holding the model and its card). Leave it unset to use `models/final/`.

### Do not deploy the API publicly

The FastAPI backend has validation, a request size limit and safe headers, but **no authentication and no rate limiting**. Streamlit Community Cloud does not run it, and the app does not need it. If you ever host it, put authentication and rate limiting in front of it first. Locally it listens on `127.0.0.1` only.

### Privacy

The app has no free-text fields, stores nothing, writes no patient values to logs and makes no outbound calls except loading Google Fonts in the visitor's browser. Streamlit Community Cloud apps are public by default; you can restrict viewers in the app's sharing settings.

## 3. Updating or rebuilding the model

If you retrain, run `python src/phase7_export.py` to write a new `models/final/` with a new checksum, commit both files together, and make sure `requirements.txt` pins the scikit-learn version recorded in `models/final/model_card.json`. A model pickled by one scikit-learn release is not guaranteed to load in another.

## 4. Errors you may meet, and fixes

"Observed" means it happened or was reproduced while building this project. "Anticipated" means it is a known risk that has not been seen on Streamlit Community Cloud.

| Symptom | Cause | Fix | Status |
|---|---|---|---|
| Build fails: `No matching distribution found for numpy==2.5.3` or scipy | Python 3.11 or older selected | Redeploy with Python 3.12 or 3.13 in Advanced settings | Cause confirmed from package metadata |
| App shows "The model could not be loaded" with `Checksum mismatch` | `diabetes_risk_model.joblib` differs from the checksum in `model_card.json`: truncated upload, Git line-ending conversion, or a re-export committed without its card | Re-export with `python src/phase7_export.py`, commit both files, keep `.gitattributes` | Observed (reproduced by tampering in tests) |
| Warning or load error mentioning scikit-learn version | Installed scikit-learn differs from the version in `model_card.json` | Pin `scikit-learn==1.9.1` as in `requirements.txt`, or re-export the model under the new version | Observed (covered by tests) |
| `Model file not found` | `models/final/` was not committed (for example excluded by a wrong `.gitignore` rule) | `git add models/final` and push | Observed (covered by tests) |
| Explorer or Performance page shows missing images or data | Files under `reports/` or `data/processed/` not committed | Run `python run_app.py --check`; it lists every missing file the app reads | Observed (covered by tests) |
| `ModuleNotFoundError: ui` or `inference` | Main file path set to something other than `app/streamlit_app.py` | Set main file path exactly to `app/streamlit_app.py` | Anticipated |
| Page at a non-default address says "Page not found" | Pages use URL paths such as `/predict`; the home page lives at `/` | Open the root URL | Observed |
| Edits to `app/ui.py` have no effect locally | Streamlit caches imported modules | Stop and restart the app | Observed |
| First page load takes a few seconds, heading appears late | Cold start while the model loads | Wait; later loads use the cache | Observed (about 3 s locally) |
| App goes to sleep or restarts | Community Cloud sleeps idle apps and has modest resource limits | Open the URL to wake it. Measured memory is about 470 MB, so check the current Community Cloud limits if it restarts under load | Anticipated |
| Fonts look different | Google Fonts blocked or offline | The layout falls back to system fonts | Anticipated |
| Push rejected: file larger than 100 MB | A large artefact was staged | The largest tracked file is 19.5 MB; make sure `models/phase4/` and `models/phase5/` stay ignored | Anticipated |

## 5. Running locally instead

```bash
pip install -r requirements.txt
python run_app.py --check
python run_app.py
```
