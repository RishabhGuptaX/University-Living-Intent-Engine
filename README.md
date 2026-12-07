# University Living — Student Accommodation Intent Engine MVP

A Streamlit prototype focused on **one problem only**: estimating whether a student snapshot is associated with a higher likelihood of an accommodation booking within the next 14 days, and surfacing observable signals to help a human advisor prioritise support.

> **Important truthfulness note:** The packaged dataset and booking outcome labels are synthetic. The model is trained and evaluated on generated data. Metrics in the app measure recovery of the synthetic data generator's patterns; they do **not** demonstrate real-world accuracy for University Living. No University Living customer records, website analytics, WhatsApp account, CRM, calling system, inventory or booking data are connected.

## What is included

- 30,000 generated student snapshots with diverse journey stages, destinations and channels.
- A reusable preprocessing + calibrated HistGradientBoosting model.
- Chronological train / validation / final test split (70% / 15% / 15%).
- Validation-only operating-threshold selection using a recall-conscious F2 objective.
- Holdout metrics: ROC-AUC, average precision, Brier score, precision, recall, F1 and confusion matrix.
- Global permutation importance report on the final chronological holdout.
- Student-level scoring form with visible input signals and next-action guidance.
- Synthetic lead explorer and model-quality pages.
- Three selectable interface themes: Citrus Pop, Electric Ocean and Berry Pulse.
- Tests for dataset schema, model fitting, scoring boundaries and consent separation.

## Run locally (Windows PowerShell)

Use Python 3.11–3.13 where possible for broad scientific-package compatibility.

```powershell
# 1. Open the extracted project folder
cd "C:\path\to\University_Living_Intent_Engine"

# 2. Create a virtual environment (recommended)
py -3.12 -m venv .venv

# 3. Activate it
.\.venv\Scripts\Activate.ps1

# 4. Install dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 5. Launch the app
python -m streamlit run app.py
```

If Python 3.12 is not installed, use `py -m venv .venv` instead. Run `python -m streamlit run app.py` from the project root.

## Retrain the synthetic model

The ZIP includes a trained model artifact and generated CSV. To regenerate the 30,000-row dataset and retrain:

```powershell
python scripts/train_model.py
```

This writes / refreshes:

- `data/synthetic_student_intent.csv`
- `artifacts/intent_model.joblib`
- `artifacts/model_metadata.json`
- `artifacts/evaluation.json`
- `artifacts/feature_importance.csv`

To generate the data without training:

```powershell
python scripts/generate_data.py
```

## Pages

1. **Intent Dashboard** — dataset snapshot, intent distribution and workflow.
2. **Score a Student** — enter a student snapshot and receive an estimated 14-day propensity, intent band, evidence signals and a suggested next action.
3. **Lead Explorer** — filter and inspect scored synthetic profiles.
4. **Model Quality & Evaluation** — chronological holdout metrics, confusion matrix and permutation importance.
5. **Signals & Methodology** — feature definitions, target definition, training design and production requirements.

## Prediction target and features

The target is `booking_within_14d`: whether the synthetic student completes an accommodation booking within 14 days after the snapshot.

Feature groups include:

- Study stage and destination context.
- University confirmation, days until intake and stated monthly budget.
- Property views, distinct properties, saved properties, comparisons and calculator usage.
- WhatsApp message activity and student-initiated conversations.
- Call requests and connected calls.
- Pricing, availability, deposit and contract questions.
- Booking-page visits, booking starts and days since latest activity.

Contact consent is deliberately **not** a model feature. It is used separately as a contact-permission guardrail in the UI. A high score must never override consent, opt-out or applicable policy.

## Why synthetic model metrics are not production accuracy

Synthetic training is useful for exercising feature pipelines, scoring, calibration, dashboard behaviour and tests before access to real data. But the target is generated from a designed formula, so good synthetic test metrics only show that the model learned patterns embedded in that formula. They cannot establish that the model predicts real student bookings accurately.

For an honest production evaluation, University Living would need permissioned event history and observed bookings with:

1. A clear scoring timestamp and 14-day outcome window.
2. A verified student identity resolution policy across channels.
3. Features restricted to information available at the scoring timestamp (no leakage).
4. A chronological out-of-time holdout from a later period.
5. Calibration, precision-recall, Brier score, decision-threshold and subgroup checks.
6. Explicit opt-in / opt-out, data minimisation, retention, access controls and human review.
7. Monitoring for seasonality, destination changes, intake cycles and data drift.

## Design and deployment notes

- Currency is not part of the intent model. Budget is stored in a normalised monthly GBP-equivalent field in this synthetic demo; a real integration should retain the original amount and currency and normalise with a documented FX policy.
- The app has no live API credentials or external service dependency.
- The model file is a Python `joblib` artifact. Only load trusted model artifacts created by this project.
- Streamlit Community Cloud can run the app by pointing to `app.py` and installing `requirements.txt`, provided the model and dataset artifacts are included in the repository.
