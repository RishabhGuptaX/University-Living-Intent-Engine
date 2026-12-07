import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from intent_engine.config import FEATURES
from intent_engine.data import generate_synthetic_students
from intent_engine.scoring import default_profile, intent_band, score_profile
from intent_engine.model import build_estimator


def test_synthetic_data_has_expected_columns_and_binary_target():
    frame = generate_synthetic_students(1500, seed=7)
    assert set(FEATURES).issubset(frame.columns)
    assert set(frame["booking_within_14d"].unique()).issubset({0, 1})
    assert frame["student_id"].is_unique
    assert frame["snapshot_date"].is_monotonic_increasing


def test_intent_band_boundaries():
    assert intent_band(0.10) == "Low"
    assert intent_band(0.25) == "Medium"
    assert intent_band(0.50) == "High"
    assert intent_band(0.75) == "Very High"


def test_model_can_fit_and_score_synthetic_profiles():
    frame = generate_synthetic_students(1800, seed=11)
    X = frame[FEATURES]
    y = frame["booking_within_14d"]
    model = build_estimator()
    model.fit(X.iloc[:1400], y.iloc[:1400])
    profile = default_profile()
    result = score_profile(model, profile)
    assert 0 <= result["probability"] <= 1
    assert result["band"] in {"Low", "Medium", "High", "Very High"}
    assert isinstance(result["recommended_action"], str)


def test_contact_consent_does_not_change_model_score():
    frame = generate_synthetic_students(1800, seed=13)
    model = build_estimator()
    model.fit(frame[FEATURES].iloc[:1400], frame["booking_within_14d"].iloc[:1400])
    profile = default_profile()
    first = score_profile(model, {**profile, "contact_consent": True})
    second = score_profile(model, {**profile, "contact_consent": False})
    assert np.isclose(first["probability"], second["probability"])
    assert first["contact_guidance"] != second["contact_guidance"]
