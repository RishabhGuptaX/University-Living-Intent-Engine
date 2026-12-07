import plotly.express as px
import streamlit as st

from intent_engine.scoring import score_frame
from intent_engine.ui import hero, get_dataset, get_model_and_metadata, ensure_model_available

hero("Synthetic lead explorer", "Explore model-scored synthetic student profiles and inspect the signals associated with higher booking propensity.")
if not ensure_model_available():
    st.stop()
model, metadata = get_model_and_metadata()
df = get_dataset()

sample_size = min(6000, len(df))
base = df.sample(sample_size, random_state=19).copy()
scored = score_frame(model, base)

st.caption(f"Showing a reproducible sample of {sample_size:,} from {len(df):,} synthetic profiles. These are not real student leads.")
with st.sidebar:
    st.markdown("### Lead filters")
    bands = st.multiselect("Intent bands", ["Low", "Medium", "High", "Very High"], default=["Medium", "High", "Very High"])
    stages = st.multiselect("Study stages", sorted(scored["study_stage"].unique()), default=sorted(scored["study_stage"].unique()))
    channels = st.multiselect("Channels", sorted(scored["primary_channel"].unique()), default=sorted(scored["primary_channel"].unique()))
    min_probability = st.slider("Minimum propensity", 0, 100, 25)

filtered = scored[
    scored["intent_band"].isin(bands)
    & scored["study_stage"].isin(stages)
    & scored["primary_channel"].isin(channels)
    & (scored["intent_percent"] >= min_probability)
].copy()

c1, c2, c3 = st.columns(3)
c1.metric("Profiles after filters", f"{len(filtered):,}")
c2.metric("Average propensity", f"{filtered['intent_probability'].mean():.1%}" if len(filtered) else "—")
c3.metric("Very-high intent", f"{(filtered['intent_band'] == 'Very High').sum():,}" if len(filtered) else "0")

fig = px.histogram(filtered, x="intent_percent", color="intent_band", nbins=24, title="Distribution of estimated booking propensity", color_discrete_map={"Low":"#94A3B8", "Medium":"#F59E0B", "High":"#3B82F6", "Very High":"#16A34A"})
fig.update_layout(plot_bgcolor="white", paper_bgcolor="white", font_color="#1f2937", xaxis_title="Estimated propensity (%)", yaxis_title="Synthetic profiles")
st.plotly_chart(fig, use_container_width=True)

show_cols = ["student_id", "study_stage", "destination_country", "destination_city", "primary_channel", "intent_percent", "intent_band", "property_views_7d", "saved_properties_30d", "deposit_questions_30d", "booking_started_30d", "days_since_last_activity"]
st.markdown("## Prioritised sample")
st.dataframe(filtered[show_cols].sort_values("intent_percent", ascending=False).head(250), use_container_width=True, hide_index=True)

csv = filtered[show_cols].to_csv(index=False).encode("utf-8")
st.download_button("Download filtered synthetic lead sample (CSV)", csv, "synthetic_intent_leads.csv", "text/csv")
st.warning("Do not use this queue for real outreach. It contains synthetic records and synthetic outcomes. Production use requires verified identity, contact permissions, actual booking labels and an advisor review workflow.")
