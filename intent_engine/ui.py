from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from .config import DATASET_PATH, IMPORTANCE_PATH, METADATA_PATH, MODEL_PATH
from .model import load_metadata, load_model

THEMES = {
    "Citrus Pop": {"primary": "#F97316", "secondary": "#D946EF", "accent": "#14B8A6", "background": "#FFF7ED"},
    "Electric Ocean": {"primary": "#2563EB", "secondary": "#06B6D4", "accent": "#A3E635", "background": "#EFF6FF"},
    "Berry Pulse": {"primary": "#DB2777", "secondary": "#7C3AED", "accent": "#F59E0B", "background": "#FDF2F8"},
}


def apply_theme() -> dict:
    if "theme_name" not in st.session_state:
        st.session_state.theme_name = "Electric Ocean"
    theme = THEMES[st.session_state.theme_name]
    st.markdown(f"""
    <style>
    :root {{ --p:{theme['primary']}; --s:{theme['secondary']}; --a:{theme['accent']}; }}
    .stApp {{ background:linear-gradient(135deg,{theme['background']} 0%,#fff 72%) !important; color:#1f2937; }}
    .main .block-container {{padding-top:1.6rem;padding-bottom:2.2rem;max-width:1500px;}}
    [data-testid="stSidebar"] {{background:linear-gradient(180deg,{theme['primary']}18,{theme['secondary']}18)!important;border-right:1px solid {theme['primary']}30;}}
    [data-testid="stSidebar"] * {{color:#1f2937!important;}}
    .hero {{padding:25px 30px;border-radius:22px;background:linear-gradient(112deg,{theme['primary']},{theme['secondary']});color:white!important;margin:0 0 20px 0;box-shadow:0 12px 30px {theme['primary']}26;}}
    .hero h1,.hero h2,.hero p,.hero span {{color:white!important;}}
    .hero h1 {{font-size:2rem;margin:0 0 7px 0;}}
    .hero p {{font-size:1rem;margin:0;opacity:.96;}}
    .eyebrow {{font-size:.75rem;font-weight:850;letter-spacing:.12em;text-transform:uppercase;color:{theme['primary']}!important;margin:10px 0 6px 0;}}
    .demo-pill {{display:inline-block;background:{theme['accent']};color:#10202b!important;border-radius:99px;padding:5px 11px;font-size:.68rem;font-weight:850;letter-spacing:.06em;margin-top:13px;}}
    .metric-card {{background:#fff;border:1px solid #dbe3ef;border-left:5px solid {theme['primary']};border-radius:16px;padding:15px 16px;box-shadow:0 7px 22px #0f172a0a;min-height:114px;}}
    .metric-label {{font-size:.77rem;font-weight:750;color:#64748b!important;}}
    .metric-value {{font-size:1.75rem;font-weight:850;color:#0f172a!important;margin-top:3px;}}
    .metric-sub {{font-size:.73rem;color:#64748b!important;margin-top:2px;}}
    .band-low {{background:#e2e8f0;color:#334155;padding:5px 10px;border-radius:99px;font-weight:800;}}
    .band-medium {{background:#fef3c7;color:#92400e;padding:5px 10px;border-radius:99px;font-weight:800;}}
    .band-high {{background:#dbeafe;color:#1d4ed8;padding:5px 10px;border-radius:99px;font-weight:800;}}
    .band-very-high {{background:#dcfce7;color:#166534;padding:5px 10px;border-radius:99px;font-weight:800;}}
    div[data-testid="stMetric"] {{background:#fff;border:1px solid #dbe3ef;border-radius:15px;padding:12px;}}
    div[data-testid="stMetricLabel"],div[data-testid="stMetricLabel"] * {{color:#64748b!important;}}
    div[data-testid="stMetricValue"],div[data-testid="stMetricValue"] * {{color:#0f172a!important;}}
    [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] * {{color:#334155!important;}}
    [data-testid="stSelectbox"] [data-baseweb="select"] > div {{background:white!important;}}
    [data-testid="stSelectbox"] [data-baseweb="select"] * {{color:#1f2937!important;}}
    [data-testid="stTextInput"] input,[data-testid="stNumberInput"] input {{background:white!important;color:#1f2937!important;}}
    .stButton>button {{border-radius:11px;border:1px solid {theme['primary']};color:{theme['primary']};font-weight:750;}}
    .stButton>button:hover {{background:{theme['primary']};color:white;border-color:{theme['primary']};}}
    div[data-testid="stExpander"] {{background:white;border:1px solid #dbe3ef;border-radius:13px;}}
    div[data-testid="stExpander"] summary,div[data-testid="stExpander"] summary * {{color:#1f2937!important;}}
    h1,h2,h3,h4 {{color:#172033!important;}}
    [data-testid="stCaptionContainer"] * {{color:#64748b!important;}}
    </style>
    """, unsafe_allow_html=True)
    return theme


def hero(title: str, subtitle: str, tag: str = "SYNTHETIC MVP · NOT PRODUCTION VALIDATED") -> None:
    st.markdown(
        f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p><span class="demo-pill">{tag}</span></div>',
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, sub: str = "", color: str | None = None) -> None:
    border = color or "var(--p)"
    st.markdown(
        f'<div class="metric-card" style="border-left-color:{border}">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'<div class="metric-sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading trained intent model...")
def get_model_and_metadata():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Trained model not found. Run: py scripts/train_model.py")
    model, embedded_metadata = load_model(MODEL_PATH)
    metadata = load_metadata(METADATA_PATH) or embedded_metadata
    return model, metadata


@st.cache_data(show_spinner=False)
def get_dataset() -> pd.DataFrame:
    if not DATASET_PATH.exists():
        raise FileNotFoundError("Synthetic dataset not found. Run: py scripts/train_model.py")
    frame = pd.read_csv(DATASET_PATH, parse_dates=["snapshot_date"])
    return frame


@st.cache_data(show_spinner=False)
def get_importance() -> pd.DataFrame:
    if not IMPORTANCE_PATH.exists():
        return pd.DataFrame(columns=["feature", "importance_mean", "importance_std"])
    return pd.read_csv(IMPORTANCE_PATH)


def format_percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def ensure_model_available() -> bool:
    if not MODEL_PATH.exists():
        st.error("The trained model artifact is missing. From the project root, run `py scripts/train_model.py`.")
        return False
    return True
