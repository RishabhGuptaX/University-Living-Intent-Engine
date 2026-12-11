from __future__ import annotations

import hmac
import math
import os
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from intent_engine.config import (
    CATEGORICAL_FEATURES,
    FEATURES,
    MODEL_VERSION,
    NUMERIC_FEATURES,
)
from intent_engine.model import load_model
from intent_engine.scoring import intent_band, observed_signals, recommended_action

# --------------------------------------------------
# Load the existing trained model
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT_DIR / "artifacts" / "intent_model.joblib"

if not MODEL_PATH.is_file():
    raise RuntimeError(
        f"Model artifact not found: {MODEL_PATH}. "
        "Check that artifacts/intent_model.joblib exists in the repository."
    )

MODEL, MODEL_METADATA = load_model(MODEL_PATH)

# --------------------------------------------------
# FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="University Living Intent Engine API",
    description="API for the existing 14-day student accommodation booking-intent model.",
    version="1.0.0",
)

# --------------------------------------------------
# Request schema
# --------------------------------------------------

class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    student_id: str | None = Field(default=None, max_length=128)
    contact_consent: bool = False
    profile: dict[str, Any]

# --------------------------------------------------
# API key authentication
# --------------------------------------------------

async def verify_api_key(
    x_api_key: str | None = Header(default=None)
) -> None:

    expected = os.getenv("API_TOKEN")

    if not expected:
        raise HTTPException(
            status_code=503,
            detail="API_TOKEN is not configured."
        )

    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key."
        )

# --------------------------------------------------
# Validate and prepare 24 model features
# --------------------------------------------------

def normalise_profile(
    raw_profile: dict[str, Any]
) -> tuple[dict[str, Any], list[str]]:

    unknown = sorted(set(raw_profile) - set(FEATURES))

    if unknown:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Unknown model features.",
                "unknown_features": unknown
            }
        )

    profile = {
        feature: raw_profile.get(feature)
        for feature in FEATURES
    }

    missing = []

    # Categorical features
    for feature in CATEGORICAL_FEATURES:

        value = profile[feature]

        if value is None or (
            isinstance(value, str) and not value.strip()
        ):
            profile[feature] = None
            missing.append(feature)

        elif not isinstance(value, str):
            raise HTTPException(
                status_code=422,
                detail=f"{feature} must be a string or null."
            )

    # Numerical features
    for feature in NUMERIC_FEATURES:

        value = profile[feature]

        if value is None or value == "":
            profile[feature] = None
            missing.append(feature)
            continue

        if isinstance(value, bool):
            value = int(value)

        try:
            number = float(value)

        except (TypeError, ValueError):
            raise HTTPException(
                status_code=422,
                detail=f"{feature} must be numeric or null."
            )

        if not math.isfinite(number):
            raise HTTPException(
                status_code=422,
                detail=f"{feature} must be finite or null."
            )

        profile[feature] = number

    return profile, missing

# --------------------------------------------------
# Health check
# --------------------------------------------------

@app.get("/health")
def health():

    return {
        "status": "ok",
        "model_loaded": MODEL is not None,
        "model_version": MODEL_METADATA.get(
            "model_version",
            MODEL_VERSION
        )
    }

# --------------------------------------------------
# Prediction endpoint
# --------------------------------------------------

@app.post(
    "/predict",
    dependencies=[Depends(verify_api_key)]
)
def predict(request: PredictionRequest):

    profile, missing_features = normalise_profile(
        request.profile
    )

    # Keep consent separate from model features.
    profile["contact_consent"] = request.contact_consent

    # Create model input in the exact feature order.
    feature_frame = pd.DataFrame(
        [{
            name: profile[name]
            for name in FEATURES
        }],
        columns=FEATURES
    )

    # Use the existing trained model.
    probability = float(
        MODEL.predict_proba(feature_frame)[0, 1]
    )

    probability = max(0.0, min(1.0, probability))

    band = intent_band(probability)

    provided_count = (
        len(FEATURES) - len(missing_features)
    )

    # Prepare a separate copy for readable evidence signals.
    # Unknown recency must not be reported as recent activity.
    signal_profile = {}

    for name in FEATURES:

        value = profile[name]

        if value is None and name in NUMERIC_FEATURES:

            if name == "days_since_last_activity":
                signal_profile[name] = 999
            else:
                signal_profile[name] = 0

        else:
            signal_profile[name] = value

    signals = observed_signals(signal_profile)

    # Missing feature history requires human review.
    if missing_features:

        next_action = (
            "Manual review only. The profile is missing model "
            "inputs. Collect verified student activity history "
            "before using this score for prioritisation."
        )

    else:

        next_action = recommended_action(
            signal_profile,
            probability
        )

    # Contact permission is a separate guardrail.
    contact_guidance = (
        "Contact may be considered only through a channel "
        "the student has consented to."
        if request.contact_consent
        else
        "No contact recommendation: consent is not confirmed."
    )

    return {

        "student_id": request.student_id,

        "model_version": MODEL_METADATA.get(
            "model_version",
            MODEL_VERSION
        ),

        "target": "booking_within_14d",

        "target_window_days": 14,

        "intent_probability": round(
            probability, 6
        ),

        "intent_percent": round(
            probability * 100, 2
        ),

        "intent_band": band,

        "observed_signals": [
            {
                "signal": title,
                "description": description,
                "source": source
            }
            for title, description, source in signals
        ],

        "recommended_action": next_action,

        "contact_consent": request.contact_consent,

        "contact_guidance": contact_guidance,

        "feature_coverage": {

            "provided": provided_count,

            "total": len(FEATURES),

            "missing_count": len(missing_features),

            "missing_features": missing_features
        },

        "automated_sales_action_allowed": False,

        "model_data_warning": (
            "This model was trained on synthetic data, not "
            "University Living customer or booking records. "
            "The score is a prototype demonstration, not "
            "validated real-world booking accuracy. "
            "Human review is required."
        )
    }