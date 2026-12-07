import streamlit as st

from intent_engine.ui import THEMES, apply_theme

st.set_page_config(
    page_title="University Living | Intent Intelligence",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded",
)

with st.sidebar:
    st.markdown("# 🏡 University Living")
    st.caption("Student accommodation intent intelligence")
    if "theme_name" not in st.session_state:
        st.session_state.theme_name = "Electric Ocean"
    st.selectbox("Choose interface theme", list(THEMES.keys()), key="theme_name")
    st.divider()
    st.markdown("**Prototype scope**")
    st.caption("One objective: estimate the likelihood of an accommodation booking within the next 14 days.")
    st.warning("All supplied records and training outcomes are synthetic. No live University Living systems are connected.")

apply_theme()

pages = {
    "Intent overview": [
        st.Page("pages/1_Overview.py", title="Intent Dashboard", icon="📊", default=True),
        st.Page("pages/2_Score_Student.py", title="Score a Student", icon="🎯"),
    ],
    "Student intelligence": [
        st.Page("pages/3_Lead_Explorer.py", title="Lead Explorer", icon="🧭"),
        st.Page("pages/4_Model_Quality.py", title="Model Quality & Evaluation", icon="🧪"),
        st.Page("pages/5_Methodology.py", title="Signals & Methodology", icon="🔍"),
    ],
}

navigation = st.navigation(pages, position="sidebar", expanded=True)
navigation.run()
