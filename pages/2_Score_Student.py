import streamlit as st

from intent_engine.config import DESTINATIONS, STUDY_STAGES
from intent_engine.scoring import default_profile, score_profile
from intent_engine.ui import hero, ensure_model_available, get_model_and_metadata

hero(
    "Score an individual student",
    "Enter the student's known study-abroad and accommodation activity to get a 14-day booking-intent estimate with visible supporting signals.",
)
if not ensure_model_available():
    st.stop()
model, metadata = get_model_and_metadata()

profile = default_profile()
st.markdown("## Student context")
with st.form("student_score_form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        study_stage = st.selectbox("Study-abroad stage", STUDY_STAGES, index=4)
        country = st.selectbox("Destination country", list(DESTINATIONS.keys()), index=0)
        city = st.selectbox("Destination city", DESTINATIONS[country], index=0)
        university_confirmed = st.checkbox("University confirmed", value=True)
    with c2:
        primary_channel = st.selectbox("Most recent / primary channel", ["website", "mobile_app", "whatsapp", "phone", "referral"])
        intake_days = st.number_input("Days until intended intake", min_value=0, max_value=540, value=90)
        budget_known = st.checkbox("Monthly budget known", value=True)
        budget = st.number_input("Monthly accommodation budget (GBP)", min_value=0, max_value=5000, value=900, step=50, disabled=not budget_known)
    with c3:
        days_since_last_activity = st.number_input("Days since last activity", min_value=0, max_value=90, value=1)
        contact_consent = st.checkbox("Student has consented to contact", value=True)
        st.caption("Consent is used for contact guidance, not as a model feature.")

    st.markdown("### Website and app behaviour")
    a, b, c, d = st.columns(4)
    with a:
        property_views = st.number_input("Property views · last 7 days", 0, 100, 5)
        distinct_properties = st.number_input("Distinct properties · last 7 days", 0, 100, 3)
    with b:
        saved_properties = st.number_input("Saved properties · last 30 days", 0, 100, 2)
        comparisons = st.number_input("Comparisons · last 7 days", 0, 100, 2)
    with c:
        calculator_uses = st.number_input("Calculator uses · last 30 days", 0, 100, 1)
        booking_page_visits = st.number_input("Booking page visits · last 7 days", 0, 100, 1)
    with d:
        booking_started = st.checkbox("Booking flow started · last 30 days", value=False)

    st.markdown("### Conversations and explicit questions")
    a, b, c, d = st.columns(4)
    with a:
        whatsapp_messages = st.number_input("WhatsApp messages · last 7 days", 0, 100, 2)
        student_initiated_whatsapp = st.checkbox("Student initiated WhatsApp", value=True)
    with b:
        call_requested = st.checkbox("Call requested · last 30 days", value=False)
        call_connected = st.checkbox("Call connected · last 30 days", value=False)
    with c:
        pricing_questions = st.number_input("Pricing questions · last 30 days", 0, 50, 1)
        availability_questions = st.number_input("Availability questions · last 30 days", 0, 50, 1)
    with d:
        deposit_questions = st.number_input("Deposit questions · last 30 days", 0, 50, 0)
        contract_questions = st.number_input("Contract questions · last 30 days", 0, 50, 0)

    submitted = st.form_submit_button("Calculate booking intent", type="primary", use_container_width=True)

if submitted:
    profile.update({
        "study_stage": study_stage,
        "primary_channel": primary_channel,
        "destination_country": country,
        "destination_city": city,
        "intake_days": int(intake_days),
        "university_confirmed": int(university_confirmed),
        "budget_known": int(budget_known),
        "budget_monthly_gbp": int(budget) if budget_known else 0,
        "property_views_7d": int(property_views),
        "distinct_properties_7d": int(distinct_properties),
        "saved_properties_30d": int(saved_properties),
        "comparisons_7d": int(comparisons),
        "calculator_uses_30d": int(calculator_uses),
        "whatsapp_messages_7d": int(whatsapp_messages),
        "student_initiated_whatsapp": int(student_initiated_whatsapp),
        "call_requested_30d": int(call_requested),
        "call_connected_30d": int(call_connected),
        "pricing_questions_30d": int(pricing_questions),
        "availability_questions_30d": int(availability_questions),
        "deposit_questions_30d": int(deposit_questions),
        "contract_questions_30d": int(contract_questions),
        "booking_page_visits_7d": int(booking_page_visits),
        "booking_started_30d": int(booking_started),
        "days_since_last_activity": float(days_since_last_activity),
        "contact_consent": bool(contact_consent),
    })
    result = score_profile(model, profile)
    st.session_state.last_score_result = result
    st.session_state.last_score_profile = profile

if "last_score_result" in st.session_state:
    result = st.session_state.last_score_result
    profile = st.session_state.last_score_profile
    st.markdown("---")
    st.markdown("## Intent assessment")
    left, middle, right = st.columns([1, 1, 1.25])
    with left:
        st.metric("Estimated 14-day booking propensity", f"{result['probability']:.1%}")
    with middle:
        st.metric("Intent band", result["band"])
    with right:
        st.metric("Model target", "Booking within 14 days")
    st.progress(result["probability"], text=f"Model estimate: {result['probability']:.1%}")

    action_col, signal_col = st.columns([1, 1])
    with action_col:
        with st.container(border=True):
            st.subheader("Suggested next action")
            st.write(result["recommended_action"])
            st.divider()
            st.subheader("Contact permission check")
            if result["contact_consent"]:
                st.success(result["contact_guidance"])
            else:
                st.warning(result["contact_guidance"])
    with signal_col:
        with st.container(border=True):
            st.subheader("Observed supporting signals")
            if result["observed_signals"]:
                for title, description, _ in result["observed_signals"]:
                    st.markdown(f"**{title}**")
                    st.caption(description)
            else:
                st.caption("No high-salience signal rule was triggered by the entered values.")
    st.caption("The probability is a synthetic-model estimate, not a guarantee. The listed signals are transparent observed-input rules, not causal or SHAP explanations of the model.")
