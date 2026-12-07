import pandas as pd
import plotly.express as px
import streamlit as st

from intent_engine.ui import hero, metric_card, get_dataset, get_model_and_metadata, ensure_model_available

hero(
    "Student Intent Intelligence",
    "Identify which students may be approaching an accommodation booking decision, and understand the signals behind the estimate.",
)

if not ensure_model_available():
    st.stop()

model, metadata = get_model_and_metadata()
df = get_dataset()
metrics = metadata.get("metrics", {})

st.markdown('<div class="eyebrow">SYNTHETIC DATASET SNAPSHOT</div>', unsafe_allow_html=True)
cols = st.columns(4)
with cols[0]:
    metric_card("Synthetic student profiles", f"{len(df):,}", "One snapshot per synthetic student")
with cols[1]:
    metric_card("Observed positive labels", f"{df['booking_within_14d'].sum():,}", "Generated 14-day booking outcomes", "#16a34a")
with cols[2]:
    metric_card("Synthetic positive rate", f"{df['booking_within_14d'].mean():.1%}", "Not a real University Living conversion rate", "#d97706")
with cols[3]:
    metric_card("Model ROC-AUC", f"{metrics.get('roc_auc', 0):.3f}", "Chronological holdout · synthetic only", "#2563eb")

st.markdown("## What this engine predicts")
st.write(
    "For a student snapshot, the engine estimates the probability of a synthetic accommodation booking outcome within 14 days. "
    "It uses journey stage, destination context, property discovery, shortlisting, WhatsApp/call events, booking questions and activity recency. "
    "The output is a prioritisation signal—not certainty about a student's intentions."
)

st.markdown("## Intent distribution in the generated dataset")
model, metadata = get_model_and_metadata()
from intent_engine.scoring import score_frame
scored = score_frame(model, df.sample(min(5000, len(df)), random_state=42))
counts = scored["intent_band"].value_counts().reindex(["Low", "Medium", "High", "Very High"], fill_value=0).reset_index()
counts.columns = ["Intent band", "Student profiles"]
left, right = st.columns([1.1, 1])
with left:
    fig = px.bar(counts, x="Intent band", y="Student profiles", color="Intent band", title="Predicted intent bands · sample of up to 5,000 synthetic profiles", color_discrete_map={"Low":"#94A3B8", "Medium":"#F59E0B", "High":"#3B82F6", "Very High":"#16A34A"})
    fig.update_layout(showlegend=False, plot_bgcolor="white", paper_bgcolor="white", font_color="#1f2937")
    st.plotly_chart(fig, use_container_width=True)
with right:
    stage = df.groupby("study_stage", as_index=False)["booking_within_14d"].mean().sort_values("booking_within_14d", ascending=False)
    fig2 = px.bar(stage, x="booking_within_14d", y="study_stage", orientation="h", title="Synthetic outcome rate by study stage", labels={"booking_within_14d":"Generated 14-day outcome rate", "study_stage":"Study stage"}, color="booking_within_14d", color_continuous_scale="Teal")
    fig2.update_layout(plot_bgcolor="white", paper_bgcolor="white", font_color="#1f2937", xaxis_tickformat=".0%")
    st.plotly_chart(fig2, use_container_width=True)

st.markdown("## What happens when a student is scored?")
step_cols = st.columns(4)
steps = [
    ("1 · Capture", "Collect the student snapshot from permitted website, app, WhatsApp, call and CRM events."),
    ("2 · Predict", "The trained model estimates 14-day booking propensity from the available features."),
    ("3 · Explain", "Show intent band, recent observed signals and the reason for a suggested advisor action."),
    ("4 · Follow up", "An advisor reviews consent and context before choosing whether and how to contact the student."),
]
for col, (title, desc) in zip(step_cols, steps):
    with col:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.write(desc)

st.info("Important: the model has been trained and evaluated on generated synthetic data. Its synthetic holdout metrics do not establish real-world accuracy. Replace the training data with consented historical student interactions and observed booking outcomes before operational use.")
st.caption(f"Model version: {metadata.get('model_version','unknown')} · Generated: {metadata.get('rows_generated',0):,} rows · Target: booking within 14 days of snapshot.")
