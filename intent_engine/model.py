from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import (
    CATEGORICAL_FEATURES,
    FEATURES,
    MODEL_VERSION,
    NUMERIC_FEATURES,
    RANDOM_SEED,
    TARGET,
)


def build_estimator() -> CalibratedClassifierCV:
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    preprocessing = ColumnTransformer([
        ("categorical", categorical, CATEGORICAL_FEATURES),
        ("numeric", numeric, NUMERIC_FEATURES),
    ], remainder="drop")

    base_pipeline = Pipeline([
        ("preprocess", preprocessing),
        ("classifier", HistGradientBoostingClassifier(
            learning_rate=0.075,
            max_iter=170,
            max_leaf_nodes=23,
            min_samples_leaf=35,
            l2_regularization=1.5,
            random_state=RANDOM_SEED,
        )),
    ])
    return CalibratedClassifierCV(
        estimator=base_pipeline,
        method="sigmoid",
        cv=3,
        ensemble=True,
    )


def load_model(path: str | Path) -> tuple[Any, dict]:
    path = Path(path)
    bundle = joblib.load(path)
    if isinstance(bundle, dict) and "model" in bundle:
        return bundle["model"], bundle.get("metadata", {})
    return bundle, {}


def save_model(model: Any, metadata: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "metadata": metadata}, path, compress=3)


def load_metadata(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_metadata(metadata: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, default=str)


def validate_feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [name for name in FEATURES if name not in frame.columns]
    if missing:
        raise ValueError(f"Missing required model features: {', '.join(missing)}")
    return frame[FEATURES].copy()
