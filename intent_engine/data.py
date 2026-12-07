from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CHANNELS, DESTINATIONS, STUDY_STAGES


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))


def generate_synthetic_students(
    n_rows: int = 30_000,
    seed: int = 42,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Generate plausible synthetic student snapshots and a 14-day booking outcome.

    The label is generated from a noisy latent propensity function. It is intentionally
    not a deterministic rule, but it is still synthetic and must not be interpreted as
    observed University Living conversion behaviour.
    """
    if n_rows < 1_000:
        raise ValueError("Use at least 1,000 rows for a meaningful training demo.")

    rng = np.random.default_rng(seed)
    stage_probs = np.array([0.10, 0.16, 0.18, 0.12, 0.12, 0.09, 0.09, 0.08, 0.06])
    stages = rng.choice(STUDY_STAGES, size=n_rows, p=stage_probs)
    stage_idx = np.array([STUDY_STAGES.index(x) for x in stages])

    country_names = list(DESTINATIONS.keys())
    country_probs = np.array([0.31, 0.18, 0.16, 0.13, 0.08, 0.07, 0.04, 0.03])
    countries = rng.choice(country_names, size=n_rows, p=country_probs)
    cities = np.array([
        rng.choice(DESTINATIONS[country]) for country in countries
    ])

    channel_probs = np.array([0.47, 0.19, 0.20, 0.09, 0.05])
    channels = rng.choice(CHANNELS, size=n_rows, p=channel_probs)

    # Stage influences the completeness of destination, university and timing details.
    destination_known = rng.binomial(1, np.clip(0.66 + stage_idx * 0.035, 0.60, 0.97))
    university_confirmed = rng.binomial(
        1, np.clip(0.03 + stage_idx * 0.115, 0.02, 0.94)
    )
    intake_days = np.clip(
        rng.gamma(shape=2.1, scale=68.0, size=n_rows) - stage_idx * 7,
        3,
        540,
    ).round().astype(int)

    budget_known = rng.binomial(1, np.clip(0.28 + stage_idx * 0.07, 0.22, 0.91))
    budget_monthly_gbp = np.where(
        budget_known == 1,
        np.clip(rng.normal(850, 300, n_rows), 250, 2_400),
        0,
    ).round(0)

    # Activity rates increase across journey stages, but individual noise remains high.
    activity_factor = 0.55 + stage_idx * 0.17
    property_views = rng.poisson(1.1 + activity_factor * rng.gamma(1.4, 1.3, n_rows))
    distinct_views = np.minimum(
        property_views,
        rng.poisson(0.8 + activity_factor * 1.8, n_rows),
    )
    saved_properties = rng.poisson(0.25 + activity_factor * 0.58, n_rows)
    comparisons = rng.poisson(0.30 + activity_factor * 0.55, n_rows)
    calculator_uses = rng.poisson(0.16 + activity_factor * 0.40, n_rows)

    whatsapp_messages = rng.poisson(
        0.15 + activity_factor * 0.65 + (channels == "whatsapp") * 1.0,
        n_rows,
    )
    student_initiated_whatsapp = rng.binomial(
        1, np.clip(0.09 + (channels == "whatsapp") * 0.34 + stage_idx * 0.025, 0.05, 0.72)
    )
    call_requested = rng.binomial(
        1, np.clip(0.025 + stage_idx * 0.026 + (channels == "phone") * 0.13, 0.01, 0.42)
    )
    call_connected = call_requested * rng.binomial(1, 0.73, n_rows)

    pricing_questions = rng.poisson(0.12 + activity_factor * 0.33, n_rows)
    availability_questions = rng.poisson(0.08 + activity_factor * 0.29, n_rows)
    deposit_questions = rng.poisson(0.04 + activity_factor * 0.23, n_rows)
    contract_questions = rng.poisson(0.025 + activity_factor * 0.15, n_rows)
    booking_page_visits = rng.poisson(0.08 + activity_factor * 0.30, n_rows)
    booking_started = rng.binomial(
        1, np.clip(0.015 + stage_idx * 0.012 + booking_page_visits * 0.065, 0.01, 0.55)
    )

    # Recency: smaller value means more recent activity.
    days_since_last_activity = np.clip(
        rng.exponential(scale=5.5 + (8 - stage_idx) * 0.75, size=n_rows),
        0,
        45,
    ).round(1)

    # Snapshot dates allow chronological train/validation/test evaluation.
    end = pd.Timestamp(end_date or datetime.now().date())
    start = end - pd.Timedelta(days=179)
    random_days = rng.integers(0, 180, size=n_rows)
    snapshot_dates = start + pd.to_timedelta(random_days, unit="D")

    # Latent outcome model: useful behavioural patterns, interactions and irreducible noise.
    stage_effect = np.array([
        -1.45, -1.10, -0.73, -0.30, 0.02, 0.27, 0.13, 0.35, 0.42
    ])[stage_idx]
    logit = (
        -3.30
        + stage_effect
        + 0.16 * np.minimum(property_views, 12)
        + 0.28 * np.minimum(saved_properties, 4)
        + 0.14 * np.minimum(comparisons, 5)
        + 0.08 * np.minimum(calculator_uses, 4)
        + 0.09 * np.minimum(whatsapp_messages, 8)
        + 0.48 * student_initiated_whatsapp
        + 0.63 * call_requested
        + 0.18 * call_connected
        + 0.15 * np.minimum(pricing_questions, 4)
        + 0.22 * np.minimum(availability_questions, 4)
        + 0.43 * np.minimum(deposit_questions, 3)
        + 0.33 * np.minimum(contract_questions, 3)
        + 0.26 * np.minimum(booking_page_visits, 5)
        + 1.12 * booking_started
        + 0.30 * university_confirmed
        + 0.12 * budget_known
        + 0.30 * ((intake_days >= 14) & (intake_days <= 180))
        - 0.035 * days_since_last_activity
        + 0.16 * ((saved_properties > 0) & (property_views > 2))
        + 0.22 * ((deposit_questions > 0) & (booking_page_visits > 0))
        + rng.normal(0, 0.72, n_rows)
    )
    probabilities = _sigmoid(logit)
    outcomes = rng.binomial(1, probabilities)

    frame = pd.DataFrame({
        "student_id": [f"UL-SYN-{i:06d}" for i in range(1, n_rows + 1)],
        "snapshot_date": snapshot_dates,
        "study_stage": stages,
        "primary_channel": channels,
        "destination_country": countries,
        "destination_city": cities,
        "intake_days": intake_days,
        "university_confirmed": university_confirmed,
        "budget_known": budget_known,
        "budget_monthly_gbp": budget_monthly_gbp,
        "property_views_7d": property_views,
        "distinct_properties_7d": distinct_views,
        "saved_properties_30d": saved_properties,
        "comparisons_7d": comparisons,
        "calculator_uses_30d": calculator_uses,
        "whatsapp_messages_7d": whatsapp_messages,
        "student_initiated_whatsapp": student_initiated_whatsapp,
        "call_requested_30d": call_requested,
        "call_connected_30d": call_connected,
        "pricing_questions_30d": pricing_questions,
        "availability_questions_30d": availability_questions,
        "deposit_questions_30d": deposit_questions,
        "contract_questions_30d": contract_questions,
        "booking_page_visits_7d": booking_page_visits,
        "booking_started_30d": booking_started,
        "days_since_last_activity": days_since_last_activity,
        "booking_within_14d": outcomes,
        "synthetic_label_probability": probabilities.round(5),
    })
    return frame.sort_values("snapshot_date").reset_index(drop=True)


def write_synthetic_dataset(path: str | Path, n_rows: int = 30_000, seed: int = 42) -> pd.DataFrame:
    frame = generate_synthetic_students(n_rows=n_rows, seed=seed)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return frame
