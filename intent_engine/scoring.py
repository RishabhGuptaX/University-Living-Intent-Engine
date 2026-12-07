from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .config import FEATURES
from .model import validate_feature_frame


def intent_band(probability: float) -> str:
    if probability >= 0.75:
        return "Very High"
    if probability >= 0.50:
        return "High"
    if probability >= 0.25:
        return "Medium"
    return "Low"


def recommended_action(profile: dict[str, Any], probability: float) -> str:
    if probability >= 0.75:
        if not profile.get("booking_started_30d", 0):
            return "Offer a timely advisor conversation and help with the booking steps."
        return "Prioritise advisor follow-up on the active booking; resolve payment or contract questions."
    if probability >= 0.50:
        if profile.get("deposit_questions_30d", 0) or profile.get("contract_questions_30d", 0):
            return "Have an advisor clarify deposit, contract and cancellation terms."
        return "Send a relevant shortlist based on destination, budget and move-in timing."
    if probability >= 0.25:
        return "Share useful destination or accommodation guidance; invite the student to save or compare options."
    return "Continue low-pressure discovery support; avoid repeated sales outreach without a clear request."


def observed_signals(profile: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Readable evidence rules; these are not causal explanations of the ML model."""
    signals: list[tuple[str, str, str]] = []
    checks = [
        (profile.get("booking_started_30d", 0) > 0, "Booking process started", "Strong explicit progression signal"),
        (profile.get("call_requested_30d", 0) > 0, "Student requested a call", "Explicit request for human help"),
        (profile.get("deposit_questions_30d", 0) > 0, "Asked about deposits", "Specific booking-term question"),
        (profile.get("contract_questions_30d", 0) > 0, "Asked about contracts", "Specific booking-term question"),
        (profile.get("student_initiated_whatsapp", 0) > 0, "Started a WhatsApp conversation", "Student-initiated conversation"),
        (profile.get("saved_properties_30d", 0) > 0, f"Saved {profile.get('saved_properties_30d')} properties", "Shortlisting behaviour"),
        (profile.get("comparisons_7d", 0) > 0, f"Compared {profile.get('comparisons_7d')} options", "Active evaluation behaviour"),
        (profile.get("property_views_7d", 0) >= 3, f"Viewed {profile.get('property_views_7d')} properties in 7 days", "Repeated accommodation discovery"),
        (profile.get("availability_questions_30d", 0) > 0, "Asked about availability", "Specific property-fit question"),
        (profile.get("days_since_last_activity", 99) <= 2, "Recent activity within 48 hours", "Recency signal"),
    ]
    for condition, title, description in checks:
        if condition:
            signals.append((title, description, "Observed input"))
    return signals[:8]


def score_profile(model: Any, profile: dict[str, Any]) -> dict[str, Any]:
    row = pd.DataFrame([{name: profile.get(name) for name in FEATURES}])
    row = validate_feature_frame(row)
    probability = float(model.predict_proba(row)[0, 1])
    probability = float(np.clip(probability, 0.0, 1.0))
    consent = bool(profile.get("contact_consent", False))
    return {
        "probability": probability,
        "band": intent_band(probability),
        "recommended_action": recommended_action(profile, probability),
        "observed_signals": observed_signals(profile),
        "contact_consent": consent,
        "contact_guidance": (
            "Contact may be considered through the student's consented channel."
            if consent
            else "No contact recommendation: consent is not confirmed. Respect the student's channel preferences."
        ),
    }


def score_frame(model: Any, frame: pd.DataFrame) -> pd.DataFrame:
    features = validate_feature_frame(frame)
    result = frame.copy()
    probabilities = model.predict_proba(features)[:, 1]
    result["intent_probability"] = probabilities
    result["intent_percent"] = (probabilities * 100).round(1)
    result["intent_band"] = [intent_band(float(value)) for value in probabilities]
    return result


def default_profile() -> dict[str, Any]:
    return {
        "study_stage": "university_confirmed",
        "primary_channel": "website",
        "destination_country": "United Kingdom",
        "destination_city": "London",
        "intake_days": 90,
        "university_confirmed": 1,
        "budget_known": 1,
        "budget_monthly_gbp": 900,
        "property_views_7d": 5,
        "distinct_properties_7d": 3,
        "saved_properties_30d": 2,
        "comparisons_7d": 2,
        "calculator_uses_30d": 1,
        "whatsapp_messages_7d": 2,
        "student_initiated_whatsapp": 1,
        "call_requested_30d": 0,
        "call_connected_30d": 0,
        "pricing_questions_30d": 1,
        "availability_questions_30d": 1,
        "deposit_questions_30d": 0,
        "contract_questions_30d": 0,
        "booking_page_visits_7d": 1,
        "booking_started_30d": 0,
        "days_since_last_activity": 1,
        "contact_consent": True,
    }
