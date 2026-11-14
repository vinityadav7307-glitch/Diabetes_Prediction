# Phase 8: Streamlit frontend report

> Educational risk-estimation tool. Not a medical device and not a diagnostic system.

## What was built

A six-page Streamlit app (`app/streamlit_app.py`, shared helpers in `app/ui.py`, pages in `app/views/`). It imports `src/inference.py` directly, so it needs no web service and deploys as one process.

| Page | Purpose |
|---|---|
| Home | Plain-language overview, a live example result drawn with the same risk strip used on the prediction page, headline test metrics with confidence intervals |
| Project | How the project was built: the data, the method, the chosen model |
| Check risk | Patient form (gender, age, hypertension, heart disease, smoking history, BMI, HbA1c, blood glucose), example patients, unit converters, result panel |
| Model performance | Tabs for summary, curves, subgroups, explanations and model comparison, using the Phase 6 reports and figures |
| Data explorer | Tabs for overview, distributions, risk factors, relationships and data quality, with a switch between original-only and original-plus-synthetic records |
| About | Limits, technology, the model in use, how to run it |

## The Check risk page

- Inputs sit inside a form, so the model runs only when **Estimate risk** is pressed.
- Unit helpers convert BMI from height and weight, glucose from mmol/L, and HbA1c from mmol/mol.
- Example patients (from `SAMPLE_PATIENTS`) fill the form; loading one clears any previous estimate.
- The result shows the predicted class against the screening threshold, the estimated probability (`<0.1%` or `>99.9%` at the extremes), the risk band, a reference strip placing the estimate on the low/moderate/high/very-high scale, and warnings for inputs outside the training range.
- A disclaimer appears with every result: the figure is a statistical estimate, not a diagnosis.

## Design decisions

- Validation, prediction and warnings come from the inference module only; the page contains no model logic.
- Model loading is cached once per server (`st.cache_resource`); if loading fails (missing file, checksum mismatch) pages show an explanatory error instead of a stack trace.
- No free-text inputs, no file uploads, nothing stored. Every value placed in HTML is escaped.
- Responsive layout checked at 390 px and 1280 px, in light and dark mode.

## Verification (Phase 8)

- 11 headless tests in `tests/test_app.py` (every page renders, the default submission produces a result with the disclaimer, and more).
- Browser screenshots at phone and desktop widths.

## Issues found and fixed during the phase

| Issue | Fix |
|---|---|
| Opening `/home` showed "Page not found" (the default page lives at `/`) | Screenshot script corrected; documented in the deployment guide |
| "Moderate" label was cut off on the phone-width strip | Short labels on small screens and a full-width strip |
| Confusion-matrix labels were truncated | Shortened labels |
| Disclaimer appeared twice in the footer | Footer text shortened |
| Edits to `ui.py` had no effect until restart | Streamlit caches imported modules; restart the server |

Later integration and security testing is in `reports/phase9_testing_report.md`.
