from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    log_loss,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .config import (
    DATASET_PATH,
    EVALUATION_PATH,
    FEATURES,
    IMPORTANCE_PATH,
    METADATA_PATH,
    MODEL_PATH,
    MODEL_VERSION,
    TARGET,
)
from .data import generate_synthetic_students
from .model import build_estimator, save_metadata, save_model


def choose_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    """Choose a recall-conscious threshold on validation only (F2 objective)."""
    thresholds = np.linspace(0.10, 0.75, 66)
    best_threshold, best_score = 0.35, -1.0
    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)
        tp = np.sum((predictions == 1) & (y_true == 1))
        fp = np.sum((predictions == 1) & (y_true == 0))
        fn = np.sum((predictions == 0) & (y_true == 1))
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        beta2 = 4.0
        f2 = (1 + beta2) * precision * recall / max(beta2 * precision + recall, 1e-12)
        # Avoid extremely broad queues with negligible precision.
        if precision < 0.12:
            continue
        if f2 > best_score:
            best_score = f2
            best_threshold = float(threshold)
    return best_threshold


def choose_f1_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    """Choose a balanced precision/recall threshold on validation only."""
    thresholds = np.linspace(0.10, 0.75, 66)
    best_threshold, best_score = 0.35, -1.0
    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)
        score = f1_score(y_true, predictions, zero_division=0)
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def train_and_evaluate(
    n_rows: int = 30_000,
    seed: int = 42,
    output_dir: str | Path | None = None,
) -> dict:
    root = Path(output_dir) if output_dir else Path(__file__).resolve().parents[1]
    data_path = root / "data" / "synthetic_student_intent.csv"
    model_path = root / "artifacts" / "intent_model.joblib"
    metadata_path = root / "artifacts" / "model_metadata.json"
    evaluation_path = root / "artifacts" / "evaluation.json"
    importance_path = root / "artifacts" / "feature_importance.csv"

    data_path.parent.mkdir(parents=True, exist_ok=True)
    (root / "artifacts").mkdir(parents=True, exist_ok=True)

    frame = generate_synthetic_students(n_rows=n_rows, seed=seed)
    frame.to_csv(data_path, index=False)

    # Chronological holdout: latest 15% is never used for fitting or threshold selection.
    n = len(frame)
    train_end = int(n * 0.70)
    validation_end = int(n * 0.85)
    train_frame = frame.iloc[:train_end].copy()
    validation_frame = frame.iloc[train_end:validation_end].copy()
    test_frame = frame.iloc[validation_end:].copy()

    X_train = train_frame[FEATURES]
    y_train = train_frame[TARGET].astype(int).to_numpy()
    X_validation = validation_frame[FEATURES]
    y_validation = validation_frame[TARGET].astype(int).to_numpy()
    X_test = test_frame[FEATURES]
    y_test = test_frame[TARGET].astype(int).to_numpy()

    model = build_estimator()
    model.fit(X_train, y_train)

    validation_probabilities = model.predict_proba(X_validation)[:, 1]
    threshold = choose_threshold(y_validation, validation_probabilities)
    balanced_threshold = choose_f1_threshold(y_validation, validation_probabilities)

    test_probabilities = model.predict_proba(X_test)[:, 1]
    test_predictions = (test_probabilities >= threshold).astype(int)
    balanced_predictions = (test_probabilities >= balanced_threshold).astype(int)
    positive_rate = float(np.mean(y_test))
    baseline_brier = float(np.mean((y_test - positive_rate) ** 2))
    calibration_true, calibration_predicted = calibration_curve(
        y_test, test_probabilities, n_bins=10, strategy="quantile"
    )

    metrics = {
        "roc_auc": float(roc_auc_score(y_test, test_probabilities)),
        "average_precision": float(average_precision_score(y_test, test_probabilities)),
        "brier_score": float(brier_score_loss(y_test, test_probabilities)),
        "baseline_brier_score": baseline_brier,
        "brier_skill_score": float(1 - brier_score_loss(y_test, test_probabilities) / max(baseline_brier, 1e-12)),
        "log_loss": float(log_loss(y_test, test_probabilities, labels=[0, 1])),
        "accuracy": float(np.mean(test_predictions == y_test)),
        "precision": float(precision_score(y_test, test_predictions, zero_division=0)),
        "recall": float(recall_score(y_test, test_predictions, zero_division=0)),
        "f1": float(f1_score(y_test, test_predictions, zero_division=0)),
        "threshold": float(threshold),
        "threshold_strategy": "Recall-conscious F2 threshold selected on validation data",
        "balanced_threshold": float(balanced_threshold),
        "balanced_precision": float(precision_score(y_test, balanced_predictions, zero_division=0)),
        "balanced_recall": float(recall_score(y_test, balanced_predictions, zero_division=0)),
        "balanced_f1": float(f1_score(y_test, balanced_predictions, zero_division=0)),
        "test_prevalence": positive_rate,
        "calibration_bins": [{"mean_predicted": float(p), "observed_rate": float(o)} for p, o in zip(calibration_predicted, calibration_true)],
        "test_rows": int(len(test_frame)),
        "confusion_matrix": confusion_matrix(y_test, test_predictions).tolist(),
    }

    # Global permutation importance is measured on the untouched chronological test set.
    perm = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=3,
        random_state=seed,
        scoring="average_precision",
        n_jobs=-1,
    )
    importance = pd.DataFrame({
        "feature": FEATURES,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std,
    }).sort_values("importance_mean", ascending=False)
    importance.to_csv(importance_path, index=False)

    metadata = {
        "model_version": MODEL_VERSION,
        "model_name": "Calibrated HistGradientBoostingClassifier",
        "model_hyperparameters": {"learning_rate": 0.075, "max_iter": 170, "max_leaf_nodes": 23, "min_samples_leaf": 35, "l2_regularization": 1.5, "calibration": "sigmoid", "calibration_cv": 3},
        "target": "booking_within_14d",
        "target_definition": "Synthetic outcome: whether an accommodation booking occurs within 14 days of the snapshot.",
        "rows_generated": int(len(frame)),
        "train_rows": int(len(train_frame)),
        "validation_rows": int(len(validation_frame)),
        "test_rows": int(len(test_frame)),
        "positive_rate_all": float(frame[TARGET].mean()),
        "positive_rate_train": float(y_train.mean()),
        "positive_rate_validation": float(y_validation.mean()),
        "positive_rate_test": float(y_test.mean()),
        "date_train_start": str(train_frame["snapshot_date"].min().date()),
        "date_train_end": str(train_frame["snapshot_date"].max().date()),
        "date_validation_start": str(validation_frame["snapshot_date"].min().date()),
        "date_validation_end": str(validation_frame["snapshot_date"].max().date()),
        "date_test_start": str(test_frame["snapshot_date"].min().date()),
        "date_test_end": str(test_frame["snapshot_date"].max().date()),
        "features": FEATURES,
        "metrics": metrics,
        "data_origin": "Generated synthetic data; no University Living customer or booking records were used.",
        "limitations": [
            "Metrics measure recovery of synthetic labels, not real-world University Living booking accuracy.",
            "The synthetic labels are generated from a designed behavioural propensity function.",
            "Real deployment requires consented historical interactions and observed booking outcomes.",
            "The model estimates a 14-day booking outcome and does not infer a student's private intentions.",
            "A score is a prioritisation aid, not a guarantee or a decision to contact a student.",
        ],
    }

    save_model(model, metadata, model_path)
    save_metadata(metadata, metadata_path)
    with evaluation_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    return {
        "metrics": metrics,
        "metadata": metadata,
        "importance": importance,
        "dataset_path": data_path,
        "model_path": model_path,
    }
