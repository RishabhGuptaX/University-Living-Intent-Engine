from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
ARTIFACT_DIR = ROOT_DIR / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "intent_model.joblib"
METADATA_PATH = ARTIFACT_DIR / "model_metadata.json"
EVALUATION_PATH = ARTIFACT_DIR / "evaluation.json"
IMPORTANCE_PATH = ARTIFACT_DIR / "feature_importance.csv"
DATASET_PATH = DATA_DIR / "synthetic_student_intent.csv"

TARGET = "booking_within_14d"
ID_COLUMNS = ["student_id", "snapshot_date"]
CATEGORICAL_FEATURES = [
    "study_stage",
    "primary_channel",
    "destination_country",
    "destination_city",
]
NUMERIC_FEATURES = [
    "intake_days",
    "university_confirmed",
    "budget_known",
    "budget_monthly_gbp",
    "property_views_7d",
    "distinct_properties_7d",
    "saved_properties_30d",
    "comparisons_7d",
    "calculator_uses_30d",
    "whatsapp_messages_7d",
    "student_initiated_whatsapp",
    "call_requested_30d",
    "call_connected_30d",
    "pricing_questions_30d",
    "availability_questions_30d",
    "deposit_questions_30d",
    "contract_questions_30d",
    "booking_page_visits_7d",
    "booking_started_30d",
    "days_since_last_activity",
]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

STUDY_STAGES = [
    "profile_building",
    "university_research",
    "shortlisting",
    "offer_received",
    "university_confirmed",
    "tuition_paid",
    "visa_applied",
    "visa_approved",
    "travel_planned",
]
CHANNELS = ["website", "mobile_app", "whatsapp", "phone", "referral"]
DESTINATIONS = {
    "United Kingdom": ["London", "Manchester", "Birmingham", "Leeds", "Glasgow"],
    "Australia": ["Sydney", "Melbourne", "Brisbane", "Perth"],
    "Canada": ["Toronto", "Vancouver", "Montreal", "Ottawa"],
    "United States": ["New York", "Boston", "Chicago", "Austin"],
    "Ireland": ["Dublin", "Cork", "Galway"],
    "Germany": ["Berlin", "Munich", "Hamburg"],
    "New Zealand": ["Auckland", "Wellington", "Christchurch"],
    "United Arab Emirates": ["Dubai", "Abu Dhabi"],
}

MODEL_VERSION = "1.0.0-synthetic"
RANDOM_SEED = 42
