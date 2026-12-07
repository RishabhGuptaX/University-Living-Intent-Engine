import streamlit as st

from intent_engine.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from intent_engine.ui import hero, get_model_and_metadata, ensure_model_available

hero("Signals & modelling methodology", "Understand what the intent engine uses, how the synthetic labels were created, and what is needed to validate it with real outcomes.")
if not ensure_model_available():
    st.stop()
_, metadata = get_model_and_metadata()

st.markdown("## Prediction target")
st.info("The model estimates the likelihood of a synthetic accommodation booking within 14 days of a student snapshot. It is a booking-propensity estimate, not a claim to know a student's private thoughts or certainty of purchase.")

st.markdown("## Signal groups")
groups = [
    ("Study-abroad context", "Study stage, destination country/city, university confirmation and days until intake."),
    ("Affordability context", "Whether a budget is known and the stated monthly accommodation budget."),
    ("Accommodation discovery", "Property views, distinct properties viewed, saved properties, comparisons and calculator usage."),
    ("Conversation intent", "Student-initiated WhatsApp, message volume, callback requests and connected calls."),
    ("Booking-specific questions", "Pricing, availability, deposit and contract questions, plus booking-page and booking-start events."),
    ("Recency", "Days since the latest recorded activity."),
]
for title, detail in groups:
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.write(detail)

st.markdown("## Features supplied to the model")
left, right = st.columns(2)
with left:
    st.markdown("**Categorical features**")
    for item in CATEGORICAL_FEATURES:
        st.markdown(f"- `{item}`")
with right:
    st.markdown("**Numeric features**")
    for item in NUMERIC_FEATURES:
        st.markdown(f"- `{item}`")

st.markdown("## Training and validation design")
st.markdown(
    "1. Generate one synthetic snapshot per synthetic student.\n"
    "2. Generate the 14-day outcome from a noisy behavioural propensity function.\n"
    "3. Sort by snapshot date and split chronologically: first 70% train, next 15% validation, latest 15% final test.\n"
    "4. Fit a preprocessing + HistGradientBoosting pipeline, with sigmoid probability calibration inside the training split.\n"
    "5. Choose a recall-conscious operating threshold on validation data only.\n"
    "6. Report ROC-AUC, average precision, Brier score, precision, recall, F1 and confusion matrix on the final test period.\n"
    "7. Estimate global input importance using permutation importance on the holdout set."
)

st.markdown("## Data governance and production requirements")
st.warning(
    "The synthetic dataset is for demonstration and software testing. It is not evidence of real-world performance. "
    "Before production use, obtain permissioned historical events and booking outcomes, validate student identity resolution, "
    "exclude sensitive or unnecessary attributes, respect channel consent, monitor drift and calibration, and keep advisors responsible for contact decisions."
)

st.markdown("### Recommended real-world target definition")
st.write(
    "At a clearly defined scoring time (for example, the end of each day), use only information already available at that time. "
    "Label whether the student completes a valid accommodation booking in the following 14 days. "
    "Avoid using post-booking or post-snapshot information as model features. Define cancellations and duplicate bookings with the business before training."
)

st.markdown("### Current prototype boundaries")
for limitation in metadata.get("limitations", []):
    st.markdown(f"- {limitation}")

st.caption("Model version: " + str(metadata.get("model_version", "unknown")))
