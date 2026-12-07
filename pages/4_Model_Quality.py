import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import streamlit as st

from intent_engine.ui import hero, get_dataset, get_importance, get_model_and_metadata, ensure_model_available
from intent_engine.config import EVALUATION_PATH

hero("Model quality & evaluation", "Review a chronological holdout evaluation, calibration and global input importance. Metrics shown here are synthetic-only.")
if not ensure_model_available():
    st.stop()
model, metadata = get_model_and_metadata()
metrics = metadata.get("metrics", {})

st.markdown("## Holdout test results")
items = [
    ("ROC-AUC", metrics.get("roc_auc", 0), "Ranking discrimination"),
    ("Average precision", metrics.get("average_precision", 0), "Precision-recall summary"),
    ("Brier score", metrics.get("brier_score", 0), "Lower is better probability error"),
    ("Recall", metrics.get("recall", 0), "Share of positive labels found at selected threshold"),
    ("Precision", metrics.get("precision", 0), "Share of predicted positives that were positive"),
    ("F1", metrics.get("f1", 0), "Harmonic mean of precision and recall"),
    ("Brier skill", metrics.get("brier_skill_score", 0), "Improvement over constant-prevalence baseline"),
    ("Log loss", metrics.get("log_loss", 0), "Lower is better probability error"),
]
for start in range(0, len(items), 4):
    cols = st.columns(4)
    for col, (label, value, explanation) in zip(cols, items[start:start + 4]):
        with col:
            with st.container(border=True):
                st.metric(label, f"{value:.3f}")
                st.caption(explanation)

st.caption(
    f"Train: {metadata.get('train_rows',0):,} rows · Validation: {metadata.get('validation_rows',0):,} rows · "
    f"Chronological test: {metadata.get('test_rows',0):,} rows · Recall-focused threshold: {metrics.get('threshold',0):.2f}"
)

left, right = st.columns(2)
with left:
    st.markdown("### Recall-focused queue")
    st.write(f"Threshold **{metrics.get('threshold',0):.2f}** · Precision {metrics.get('precision',0):.1%} · Recall {metrics.get('recall',0):.1%}")
    st.caption("Lower threshold prioritises catching more likely bookings, at the cost of more false positives.")
with right:
    st.markdown("### Balanced queue")
    st.write(f"Threshold **{metrics.get('balanced_threshold',0):.2f}** · Precision {metrics.get('balanced_precision',0):.1%} · Recall {metrics.get('balanced_recall',0):.1%}")
    st.caption("Balanced threshold uses validation F1 and will generally return a smaller, more selective queue.")

cm = np.array(metrics.get("confusion_matrix", [[0,0],[0,0]]))
fig_cm = px.imshow(cm, text_auto=True, x=["Predicted no booking", "Predicted booking"], y=["Actual no booking", "Actual booking"], color_continuous_scale="Blues", title="Confusion matrix · chronological synthetic holdout")
fig_cm.update_layout(plot_bgcolor="white", paper_bgcolor="white", font_color="#1f2937")
st.plotly_chart(fig_cm, use_container_width=True)

st.markdown("## Probability calibration")
calibration = metrics.get("calibration_bins", [])
if calibration:
    cal_df = pd.DataFrame(calibration)
    cal_df = pd.concat([
        pd.DataFrame({"mean_predicted": [0.0], "observed_rate": [0.0]}),
        cal_df,
        pd.DataFrame({"mean_predicted": [1.0], "observed_rate": [1.0]}),
    ], ignore_index=True)
    fig_cal = px.line(
        cal_df, x="mean_predicted", y="observed_rate", markers=True,
        title="Predicted probability vs observed synthetic outcome rate",
        labels={"mean_predicted": "Mean predicted probability", "observed_rate": "Observed outcome rate"},
    )
    fig_cal.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="#64748b"))
    fig_cal.update_layout(plot_bgcolor="white", paper_bgcolor="white", font_color="#1f2937", xaxis_tickformat=".0%", yaxis_tickformat=".0%")
    st.plotly_chart(fig_cal, use_container_width=True)
else:
    st.caption("Calibration bins will appear after retraining with the latest training script.")

st.markdown("## Global permutation importance")
importance = get_importance()
if not importance.empty:
    top = importance.head(15).sort_values("importance_mean")
    fig_imp = px.bar(top, x="importance_mean", y="feature", orientation="h", error_x="importance_std", title="Top inputs by decrease in holdout average precision when permuted")
    fig_imp.update_layout(plot_bgcolor="white", paper_bgcolor="white", font_color="#1f2937", xaxis_title="Decrease in average precision", yaxis_title="Input feature")
    st.plotly_chart(fig_imp, use_container_width=True)
else:
    st.info("Feature-importance report is not available. Retrain the model to generate it.")

st.markdown("## What these metrics do—and do not—mean")
st.success("They indicate how well the model recovers patterns in the synthetic data generator on a later-dated synthetic holdout. The test period was kept separate from model fitting and threshold selection.")
st.error("They do not establish accuracy on University Living customers. The generated labels are based on a designed propensity function, not observed real bookings. A high ROC-AUC here is not evidence of production readiness.")

with st.expander("View full evaluation metadata"):
    st.json(metadata)
