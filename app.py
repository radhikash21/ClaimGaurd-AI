import base64
import json
import os
import sys
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
from PIL import Image

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))


def get_base64_file(file_path: Path) -> str:
    if file_path.is_file():
        with open(file_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    return ""


LOGO_B64 = get_base64_file(APP_DIR / "assets" / "claimguard_logo.svg")


def _style_review_status(val):
    text = str(val).lower()
    if "consistent" in text or "supported" in text:
        return "color: #34D399; font-weight: 600;"
    if "manual" in text:
        return "color: #FBBF24; font-weight: 600;"
    return "color: #CBD5E1; font-weight: 500;"


def _render_selectable_dataframe(
    df: pd.DataFrame,
    multiselect_key: str,
    format_map: dict | None = None,
    hide_index: bool = True,
    status_col: str | None = None,
):
    """Render a dataframe with column selection, native fullscreen toolbar, and readable typography."""
    all_columns = list(df.columns)
    selected_columns = st.multiselect(
        "Choose columns to display",
        options=all_columns,
        default=all_columns,
        key=multiselect_key,
    )
    if not selected_columns:
        st.info("Select at least one column to display the table.")
        return

    display_df = df[selected_columns]
    styled_df = display_df.style

    if format_map:
        active_formats = {col: fmt for col, fmt in format_map.items() if col in selected_columns}
        if active_formats:
            styled_df = styled_df.format(active_formats)

    if status_col and status_col in selected_columns:
        styled_df = styled_df.map(_style_review_status, subset=[status_col])

    st.dataframe(
        styled_df,
        use_container_width=True,
        hide_index=hide_index,
        row_height=38,
    )

# FastAPI backend URL configuration
try:
    API_URL = st.secrets.get(
        "API_URL",
        os.getenv("CLAIMGUARD_API_URL", "http://127.0.0.1:8000")
    )
except Exception:
    API_URL = os.getenv(
        "CLAIMGUARD_API_URL",
        "http://127.0.0.1:8000"
    )

API_URL = API_URL.rstrip("/")
MODEL_PATH = APP_DIR / "models" / "cardd_yolov8n_seg_final.pt"

st.set_page_config(
    page_title="ClaimGuard AI | Claims Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Dark Graphite & Navy Enterprise SaaS Theme
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

    html, body, [class*="css"], .stApp, [data-testid="stAppViewContainer"], section[data-testid="stMain"], [data-testid="stMain"], main.stMain, .stMain, [data-testid="stAppScrollToBottomContainer"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
        background-color: #070B12 !important;
        color: #F1F5F9 !important;
        scroll-behavior: smooth !important;
    }

    .stApp {
        background-image: radial-gradient(ellipse 80% 45% at 50% -10%, rgba(59, 130, 246, 0.14), transparent 70%) !important;
    }

    /* Main Container Padding (leaves clearance for floating bottom pill navbar) */
    .block-container {
        padding-top: 2rem !important;
        padding-bottom: 7rem !important;
        max-width: 1200px !important;
    }

    /* Streamlit Top Bar */
    header[data-testid="stHeader"] {
        background-color: rgba(7, 11, 18, 0.80) !important;
        backdrop-filter: blur(12px) !important;
        border-bottom: 1px solid rgba(30, 41, 59, 0.6) !important;
    }

    /* Headings */
    h1, h2, h3, h4, h5, h6 {
        color: #F8FAFC !important;
        font-weight: 600 !important;
        letter-spacing: -0.02em !important;
    }

    /* Scroll Anchors */
    .nav-anchor {
        display: block;
        height: 1px;
        margin-top: -1px;
        padding: 0;
        scroll-margin-top: 96px;
        pointer-events: none;
    }

    /* Hero Card */
    .hero-card {
        background: linear-gradient(145deg, #0D1526 0%, #0A101D 100%);
        border: 1px solid rgba(56, 189, 248, 0.18);
        border-radius: 18px;
        padding: 32px 36px;
        margin-bottom: 20px;
        box-shadow: 0 16px 40px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(56, 189, 248, 0.14);
    }
    .brand-row {
        display: flex;
        align-items: center;
        gap: 14px;
        margin-bottom: 18px;
    }
    .brand-logo {
        width: 42px;
        height: 42px;
        filter: drop-shadow(0 0 10px rgba(56, 189, 248, 0.35));
    }
    .brand-name {
        font-size: 18px;
        font-weight: 700;
        letter-spacing: -0.01em;
        color: #F8FAFC;
        line-height: 1.2;
    }
    .brand-name span {
        color: #38BDF8;
    }
    .brand-tagline {
        font-size: 12.5px;
        color: #94A3B8;
        margin-top: 2px;
    }
    .hero-title {
        font-size: 28px !important;
        font-weight: 700 !important;
        color: #FFFFFF !important;
        letter-spacing: -0.025em !important;
        margin: 0 0 10px 0 !important;
        line-height: 1.25 !important;
    }
    .hero-subtitle {
        font-size: 15px !important;
        color: #94A3B8 !important;
        line-height: 1.6 !important;
        max-width: 720px !important;
        margin: 0 !important;
    }

    /* Preliminary Screening Notice */
    .notice-card {
        background-color: #0D1526;
        border: 1px solid rgba(245, 158, 11, 0.28);
        border-left: 3px solid #F59E0B;
        border-radius: 12px;
        padding: 14px 18px;
        margin-bottom: 28px;
        display: flex;
        align-items: flex-start;
        gap: 12px;
    }
    .notice-icon {
        flex-shrink: 0;
        margin-top: 2px;
    }
    .notice-text {
        font-size: 13px;
        color: #CBD5E1;
        line-height: 1.55;
    }
    .notice-text strong {
        color: #FBBF24;
        font-weight: 600;
    }

    /* Section Headers */
    .section-header {
        margin: 32px 0 16px 0;
        padding-bottom: 12px;
        border-bottom: 1px solid rgba(30, 41, 59, 0.85);
    }
    .section-title {
        font-size: 20px;
        font-weight: 600;
        color: #F8FAFC;
        letter-spacing: -0.02em;
        margin: 0 0 4px 0;
    }
    .section-desc {
        font-size: 13.5px;
        color: #94A3B8;
        margin: 0;
    }

    /* Navy Upload Cards */
    .upload-card {
        background-color: #0F172A;
        border: 1px solid rgba(56, 189, 248, 0.16);
        border-radius: 14px;
        padding: 18px 20px 14px 20px;
        margin-bottom: 10px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.28);
    }
    .upload-card-head {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 6px;
    }
    .upload-card-title-group {
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .upload-card-title {
        font-size: 15px;
        font-weight: 600;
        color: #F8FAFC;
    }
    .format-tag {
        font-size: 11px;
        font-weight: 500;
        color: #38BDF8;
        background: rgba(56, 189, 248, 0.10);
        border: 1px solid rgba(56, 189, 248, 0.22);
        padding: 2px 8px;
        border-radius: 9999px;
    }
    .upload-card-desc {
        font-size: 13px;
        color: #94A3B8;
        line-height: 1.45;
    }
    .staged-pill {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        background-color: rgba(16, 185, 129, 0.10);
        border: 1px solid rgba(16, 185, 129, 0.28);
        color: #34D399;
        font-size: 12.5px;
        font-weight: 500;
        padding: 5px 12px;
        border-radius: 9999px;
        margin-top: 8px;
    }
    .staged-dot {
        width: 6px;
        height: 6px;
        background-color: #34D399;
        border-radius: 50%;
    }

    /* Sensitivity Slider Helper */
    .slider-helper {
        display: flex;
        align-items: center;
        gap: 12px;
        background-color: #0D1526;
        border: 1px solid #1E293B;
        border-radius: 12px;
        padding: 10px 14px;
        margin: 8px 0 20px 0;
    }
    .mode-pill {
        font-size: 11.5px;
        font-weight: 600;
        padding: 3px 10px;
        border-radius: 9999px;
        white-space: nowrap;
    }
    .mode-sensitive {
        background: rgba(251, 191, 36, 0.12);
        color: #FBBF24;
        border: 1px solid rgba(251, 191, 36, 0.28);
    }
    .mode-balanced {
        background: rgba(56, 189, 248, 0.12);
        color: #38BDF8;
        border: 1px solid rgba(56, 189, 248, 0.28);
    }
    .mode-strict {
        background: rgba(148, 163, 184, 0.12);
        color: #CBD5E1;
        border: 1px solid rgba(148, 163, 184, 0.28);
    }
    .mode-desc {
        font-size: 13px;
        color: #94A3B8;
    }

    /* Primary & Download Buttons */
    div.stButton > button[kind="primary"], div.stButton > button {
        background: linear-gradient(180deg, #3B82F6 0%, #2563EB 100%) !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        font-size: 14.5px !important;
        border: 1px solid rgba(96, 165, 250, 0.45) !important;
        border-radius: 12px !important;
        padding: 12px 24px !important;
        box-shadow: 0 6px 20px rgba(37, 99, 235, 0.30) !important;
        transition: all 0.2s ease !important;
    }
    div.stButton > button:hover {
        background: linear-gradient(180deg, #60A5FA 0%, #3B82F6 100%) !important;
        border-color: #38BDF8 !important;
        box-shadow: 0 8px 24px rgba(56, 189, 248, 0.38) !important;
        transform: translateY(-1px) !important;
    }
    div.stDownloadButton > button {
        background-color: #0F172A !important;
        color: #F8FAFC !important;
        border: 1px solid rgba(56, 189, 248, 0.28) !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        padding: 12px 22px !important;
        font-size: 14px !important;
        transition: all 0.2s ease !important;
    }
    div.stDownloadButton > button:hover {
        background-color: #16223B !important;
        border-color: #38BDF8 !important;
        color: #38BDF8 !important;
        box-shadow: 0 4px 16px rgba(56, 189, 248, 0.18) !important;
    }

    /* Metric Summary Cards */
    .summary-card {
        background-color: #0F172A;
        border: 1px solid rgba(56, 189, 248, 0.16);
        border-radius: 14px;
        padding: 20px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.28);
        margin-bottom: 12px;
        height: 100%;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .summary-card-label {
        color: #94A3B8;
        font-size: 12px;
        font-weight: 600;
        margin-bottom: 8px;
    }
    .summary-card-val {
        font-size: 26px;
        font-weight: 700;
        color: #F8FAFC;
        margin-bottom: 8px;
        letter-spacing: -0.02em;
    }
    .summary-card-sub {
        font-size: 12.5px;
        color: #94A3B8;
        line-height: 1.45;
    }

    /* Empty State Card */
    .empty-state-card {
        background-color: #0D1526;
        border: 1px dashed rgba(56, 189, 248, 0.22);
        border-radius: 14px;
        padding: 24px;
        text-align: center;
        color: #94A3B8;
        font-size: 13.5px;
    }

    /* Status Badges */
    .badge-emerald {
        background-color: rgba(16, 185, 129, 0.12);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.30);
        padding: 3px 10px;
        border-radius: 9999px;
        font-size: 12px;
        font-weight: 600;
        display: inline-block;
    }
    .badge-amber {
        background-color: rgba(245, 158, 11, 0.12);
        color: #FBBF24;
        border: 1px solid rgba(245, 158, 11, 0.30);
        padding: 3px 10px;
        border-radius: 9999px;
        font-size: 12px;
        font-weight: 600;
        display: inline-block;
    }
    .badge-red {
        background-color: rgba(239, 68, 68, 0.12);
        color: #F87171;
        border: 1px solid rgba(239, 68, 68, 0.30);
        padding: 3px 10px;
        border-radius: 9999px;
        font-size: 12px;
        font-weight: 600;
        display: inline-block;
    }
    .badge-slate {
        background-color: rgba(148, 163, 184, 0.12);
        color: #CBD5E1;
        border: 1px solid rgba(148, 163, 184, 0.25);
        padding: 3px 10px;
        border-radius: 9999px;
        font-size: 12px;
        font-weight: 600;
        display: inline-block;
    }

    /* Metadata Grid */
    .meta-grid-box {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
        gap: 12px;
        margin-bottom: 18px;
    }
    .meta-card-cell {
        background-color: #0F172A;
        border: 1px solid rgba(56, 189, 248, 0.14);
        border-radius: 12px;
        padding: 14px 16px;
    }
    .meta-card-label {
        font-size: 11.5px;
        color: #94A3B8;
        font-weight: 500;
        margin-bottom: 4px;
    }
    .meta-card-val {
        font-size: 14px;
        font-weight: 600;
        color: #F8FAFC;
        word-break: break-word;
    }

    /* Financial Ledger Card */
    .ledger-container {
        background-color: #0F172A;
        border: 1px solid rgba(56, 189, 248, 0.16);
        border-radius: 14px;
        padding: 18px 20px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
    }
    .ledger-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 10px;
        font-size: 13.5px;
    }
    .ledger-row-muted {
        color: #94A3B8;
    }
    .ledger-row-val {
        font-weight: 600;
        color: #F1F5F9;
        font-family: 'JetBrains Mono', monospace;
    }
    .ledger-divider {
        border: none;
        border-top: 1px solid #1E293B;
        margin: 12px 0;
    }
    .ledger-grand-title {
        font-size: 14px;
        font-weight: 600;
        color: #F8FAFC;
    }
    .ledger-grand-val {
        font-size: 16px;
        font-weight: 700;
        color: #38BDF8;
        font-family: 'JetBrains Mono', monospace;
    }

    /* HTML Tables */
    table {
        width: 100%;
        border-collapse: collapse;
        background-color: #0F172A;
        border-radius: 14px;
        overflow: hidden;
        border: 1px solid rgba(56, 189, 248, 0.16);
    }
    th {
        background-color: #131E35;
        color: #94A3B8;
        font-size: 12px;
        font-weight: 600;
        padding: 13px 16px;
        border-bottom: 1px solid #1E293B;
        text-align: left;
    }
    td {
        padding: 13px 16px;
        border-bottom: 1px solid rgba(30, 41, 59, 0.7);
        color: #F1F5F9;
        font-size: 13.5px;
    }
    tr:last-child td {
        border-bottom: none;
    }
    tr:hover td {
        background-color: rgba(56, 189, 248, 0.04);
    }

    /* Tabs, Expanders & File Uploader */
    [data-testid="stExpander"] {
        background-color: #0F172A !important;
        border: 1px solid rgba(56, 189, 248, 0.16) !important;
        border-radius: 14px !important;
        margin-bottom: 14px !important;
    }
    [data-testid="stTabs"] button[role="tab"] {
        color: #94A3B8 !important;
        font-weight: 500 !important;
        font-size: 13.5px !important;
    }
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        color: #38BDF8 !important;
        border-bottom-color: #38BDF8 !important;
    }
    [data-testid="stFileUploader"] {
        background: transparent !important;
    }
    [data-testid="stFileUploaderDropzone"] {
        background-color: #0B1220 !important;
        border: 1px dashed rgba(56, 189, 248, 0.25) !important;
        border-radius: 12px !important;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: #38BDF8 !important;
    }

    /* Sticky Product Navigation */
    .floating-pill-nav {
        position: fixed;
        bottom: 8px;
        left: 50%;
        transform: translateX(-50%);
        z-index: 9999;
        display: flex;
        align-items: center;
        gap: 6px;
        padding: 7px 10px;
        background: rgba(13, 21, 38, 0.88);
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-radius: 9999px;
        box-shadow: 0 14px 36px rgba(0, 0, 0, 0.58), 0 0 24px rgba(59, 130, 246, 0.14);
        max-width: calc(100vw - 24px);
        overflow-x: auto;
        white-space: nowrap;
    }
    .floating-pill-nav a {
        text-decoration: none !important;
        color: #CBD5E1 !important;
        font-size: 13px;
        font-weight: 500;
        padding: 8px 16px;
        border-radius: 9999px;
        transition: all 0.18s ease;
        display: inline-flex;
        align-items: center;
        gap: 6px;
    }
    .floating-pill-nav a:hover {
        color: #FFFFFF !important;
        background-color: rgba(56, 189, 248, 0.16);
        box-shadow: inset 0 0 0 1px rgba(56, 189, 248, 0.30);
    }
    .floating-pill-nav a.nav-primary-pill {
        background: linear-gradient(180deg, rgba(59, 130, 246, 0.28) 0%, rgba(37, 99, 235, 0.22) 100%);
        color: #7DD3FC !important;
        border: 1px solid rgba(56, 189, 248, 0.32);
    }
    .floating-pill-nav a.nav-primary-pill:hover {
        background: linear-gradient(180deg, rgba(59, 130, 246, 0.42) 0%, rgba(37, 99, 235, 0.36) 100%);
        color: #FFFFFF !important;
    }

    /* ---------------------------------------------------------
       CLAIMGUARD PRODUCT UI — premium claims operations console
       --------------------------------------------------------- */
    :root { color-scheme: dark; }
    html, body, .stApp, [data-testid="stAppViewContainer"], section[data-testid="stMain"], [data-testid="stMain"], main.stMain, .stMain, [data-testid="stAppScrollToBottomContainer"] {
        background: #080D16 !important;
        scroll-behavior: smooth !important;
    }
    .stApp {
        background-image:
          radial-gradient(ellipse 70% 34% at 50% -8%, rgba(34, 120, 190, .20), transparent 72%),
          radial-gradient(ellipse 35% 24% at 100% 16%, rgba(14, 165, 165, .055), transparent 75%) !important;
    }
    .block-container {
        max-width: 1440px !important;
        padding: 1.25rem clamp(1rem, 3vw, 2.75rem) 5rem !important;
    }
    header[data-testid="stHeader"] {
        background: rgba(8, 13, 22, .88) !important;
        border-bottom: 1px solid rgba(148,163,184,.10) !important;
        backdrop-filter: blur(18px) !important;
    }
    h1,h2,h3,h4 { letter-spacing: -.035em !important; }
    p, label, [data-testid="stMarkdownContainer"] { line-height: 1.58; }

    /* Top product navigation — no more floating bottom pill */
    .floating-pill-nav {
    position: fixed !important;
    top: auto !important;
    bottom: 8px !important;
    left: 50% !important;
    right: auto !important;
    transform: translateX(-50%) !important;
    width: fit-content !important;
    max-width: calc(100vw - 24px) !important;
    margin: 0 !important;
    padding: 6px !important;
    gap: 3px !important;
    background: rgba(13, 22, 36, .94) !important;
    border: 1px solid rgba(148,163,184,.16) !important;
    border-radius: 14px !important;
    box-shadow: 0 12px 34px rgba(0,0,0,.28) !important;
    z-index: 9999 !important;
    }
    .floating-pill-nav a {
        font-size: 12px !important;
        letter-spacing: .01em;
        padding: 9px 14px !important;
        border-radius: 9px !important;
        color: #A8B5C8 !important;
    }
    .floating-pill-nav a:hover { background: rgba(56,189,248,.10) !important; color: #E6F6FF !important; }
    .floating-pill-nav a.nav-primary-pill {
        background: linear-gradient(135deg, #126B83, #155E75) !important;
        border: 1px solid rgba(103,232,249,.28) !important;
        color: #E6FCFF !important;
        box-shadow: 0 4px 14px rgba(8,145,178,.18) !important;
    }

    /* Hero: editorial product header rather than generic welcome card */
    .hero-card {
        position: relative;
        overflow: hidden;
        background: linear-gradient(112deg, rgba(17,31,49,.98), rgba(10,20,34,.98) 58%, rgba(10,36,48,.92)) !important;
        border: 1px solid rgba(103,232,249,.20) !important;
        border-radius: 22px !important;
        padding: clamp(24px, 4vw, 42px) !important;
        margin: 0 0 18px !important;
        box-shadow: 0 22px 60px rgba(0,0,0,.28), inset 0 1px rgba(255,255,255,.045) !important;
    }
    .hero-card:after {
        content: ""; position:absolute; width:390px; height:390px; right:-110px; top:-230px;
        border:1px solid rgba(103,232,249,.16); border-radius:50%;
        box-shadow: 0 0 0 34px rgba(103,232,249,.025), 0 0 0 70px rgba(103,232,249,.018);
        pointer-events:none;
    }
    .brand-row { margin-bottom: 28px !important; gap: 13px !important; }
    .brand-logo { width: 46px !important; height: 46px !important; }
    .brand-name { font-size: 17px !important; letter-spacing: .015em !important; }
    .brand-tagline { color: #8296AD !important; font-size: 11px !important; letter-spacing: .08em; text-transform: uppercase; }
    .hero-title { font-size: clamp(28px, 4vw, 43px) !important; max-width: 760px !important; line-height: 1.12 !important; margin-bottom: 13px !important; }
    .hero-subtitle { font-size: 14px !important; max-width: 680px !important; color: #A8B8CB !important; }

    /* Notice and section hierarchy */
    .notice-card { border-radius: 12px !important; background: rgba(53,39,17,.34) !important; border-color: rgba(245,158,11,.20) !important; margin: 0 0 34px !important; }
    .section-header {
        margin: 42px 0 20px !important;
        padding: 0 0 14px !important;
        border-bottom: 1px solid rgba(148,163,184,.14) !important;
        position: relative;
    }
    .section-header:after { content:""; display:block; width:34px; height:2px; background:#38BDF8; position:absolute; bottom:-1px; left:0; border-radius:2px; }
    .section-title { font-size: 22px !important; font-weight: 650 !important; letter-spacing: -.035em !important; }
    .section-desc { font-size: 12.5px !important; color: #8192A8 !important; }

    /* Surfaces */
    .upload-card, .summary-card, .ledger-container, .meta-card-cell, [data-testid="stExpander"] {
        background: linear-gradient(160deg, rgba(19,31,48,.96), rgba(13,23,37,.98)) !important;
        border: 1px solid rgba(148,163,184,.14) !important;
        box-shadow: 0 10px 28px rgba(0,0,0,.16) !important;
    }
    .upload-card { border-radius: 15px !important; padding: 20px 21px 16px !important; }
    .upload-card-title { font-size: 14px !important; }
    .upload-card-desc { color: #8496AC !important; font-size: 12px !important; }
    .summary-card { border-radius: 15px !important; padding: 19px !important; min-height: 142px; }
    .summary-card-label { color:#8EA0B6 !important; text-transform:uppercase; letter-spacing:.075em; font-size:10px !important; }
    .summary-card-val { font-size: 29px !important; font-weight: 680 !important; }
    .summary-card-sub { color:#8294AA !important; font-size:11.5px !important; }
    .meta-card-cell { border-radius: 12px !important; }
    .meta-card-label { text-transform:uppercase; letter-spacing:.07em; font-size:9.5px !important; }
    .meta-card-val { font-size:13px !important; }
    .ledger-container { border-radius:15px !important; padding:20px !important; }

    /* Controls */
    div.stButton > button, div.stDownloadButton > button {
        border-radius: 10px !important;
        min-height: 44px !important;
        font-size: 13px !important;
        letter-spacing: .01em !important;
        box-shadow: none !important;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(110deg,#087E9A,#126B83) !important;
        border: 1px solid rgba(103,232,249,.32) !important;
        box-shadow: 0 8px 24px rgba(8,145,178,.18) !important;
    }
    div.stButton > button[kind="primary"]:hover { background:linear-gradient(110deg,#0E91AD,#0E7490) !important; transform:translateY(-1px) !important; }
    div.stDownloadButton > button { background:#132237 !important; border:1px solid rgba(148,163,184,.20) !important; }
    [data-testid="stFileUploaderDropzone"] { background:rgba(8,16,28,.72) !important; border:1px dashed rgba(103,232,249,.30) !important; border-radius:12px !important; }
    [data-testid="stSlider"] [role="slider"] { border-color:#67E8F9 !important; }
    [data-testid="stTabs"] button[role="tab"] { padding:10px 14px !important; }
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] { color:#67E8F9 !important; }
    [data-testid="stDataFrame"], [data-testid="stTable"] { border:1px solid rgba(148,163,184,.12); border-radius:12px; overflow:visible; }
    [data-testid="stDataFrame"] .stDataFrameResizable { border-radius:12px; overflow:hidden; }
    [data-testid="stDataFrame"],
    [data-testid="stDataFrame"] > div,
    [data-testid="stDataFrame"] .stDataFrameGlideDataEditor,
    [data-testid="stDataFrame"] .dvn-scroller,
    [data-testid="stDataFrame"] [style*="--gdg-base-font-style"] {
        --gdg-base-font-style: 14.5px Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
        --gdg-header-font-style: 600 13.5px Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
        --gdg-editor-font-size: 14.5px !important;
        --gdg-cell-horizontal-padding: 12px !important;
        --gdg-cell-vertical-padding: 6px !important;
    }
    [data-testid="stMultiSelect"] label p {
        font-size: 12px !important;
        color: #94A3B8 !important;
        font-weight: 500 !important;
    }
    [data-testid="stMultiSelect"] [data-baseweb="select"] > div {
        background-color: #0B1220 !important;
        border-color: rgba(148, 163, 184, 0.20) !important;
        border-radius: 10px !important;
    }
    [data-testid="stMultiSelect"] span[data-baseweb="tag"] {
        background-color: rgba(56, 189, 248, 0.14) !important;
        border: 1px solid rgba(56, 189, 248, 0.28) !important;
        color: #E2E8F0 !important;
    }
    [data-testid="stExpander"] { border-radius:14px !important; }
    [data-testid="stExpander"] summary { font-size:13px !important; font-weight:600 !important; }
    .empty-state-card { background:rgba(13,23,37,.68) !important; border:1px dashed rgba(148,163,184,.22) !important; border-radius:14px !important; padding:30px !important; }
    .staged-pill { background:rgba(16,185,129,.08) !important; border-color:rgba(16,185,129,.22) !important; }

    /* Compact, readable on laptops and phones */
    @media (max-width: 760px) {
        .block-container { padding: .8rem .8rem 4rem !important; }
        .floating-pill-nav { width:100% !important; overflow-x:auto !important; justify-content:flex-start !important; }
        .floating-pill-nav a { padding:8px 10px !important; font-size:11px !important; }
        .hero-card { padding:22px !important; }
        .hero-title { font-size:28px !important; }
        .section-header { margin-top:32px !important; }
    }

    </style>
    """,
    unsafe_allow_html=True
)

# Floating Bottom Pill Navigation Bar
st.markdown(
    """
    <nav class="floating-pill-nav" aria-label="Primary navigation">
        <a href="#overview" target="_self">Overview</a>
        <a href="#analyze-claim" target="_self" class="nav-primary-pill">Analyze Claim</a>
        <a href="#damage-detection" target="_self">Damage Detection</a>
        <a href="#invoice-audit" target="_self">Invoice Audit</a>
        <a href="#reports" target="_self">Reports</a>
    </nav>
    """,
    unsafe_allow_html=True
)

# -------------------------------------------------------------
# OVERVIEW HEADER & SUMMARY
# -------------------------------------------------------------
st.markdown('<div id="overview" class="nav-anchor"></div>', unsafe_allow_html=True)

logo_img_html = (
    f'<img class="brand-logo" src="data:image/svg+xml;base64,{LOGO_B64}" alt="ClaimGuard AI"/>'
    if LOGO_B64
    else ""
)

st.markdown(
    f"""
    <div class="hero-card">
        <div class="brand-row">
            {logo_img_html}
            <div>
                <div class="brand-name">ClaimGuard <span>AI</span></div>
                <div class="brand-tagline">Vehicle Damage &amp; Repair Invoice Audit</div>
            </div>
        </div>
        <div style="font-size:10px;font-weight:700;letter-spacing:.16em;text-transform:uppercase;color:#67E8F9;margin-bottom:12px;">Claims intelligence workspace&nbsp;&nbsp; / &nbsp;&nbsp; Vehicle forensics</div>
        <h1 class="hero-title">Review vehicle damage claims with clarity</h1>
        <p class="hero-subtitle">
            Upload damage photos and a mechanic repair invoice to identify visible damage,
            verify invoice math, and highlight line items that may need assessor review.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="notice-card">
        <div class="notice-icon">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#F59E0B" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <circle cx="12" cy="12" r="10"/>
                <line x1="12" y1="8" x2="12" y2="12"/>
                <line x1="12" y1="16" x2="12.01" y2="16"/>
            </svg>
        </div>
        <div class="notice-text">
            <strong>Preliminary Screening Notice:</strong> ClaimGuard AI uses automated damage detection
            and rule-based invoice checks to support claim reviewers. Scores and flags are review
            indicators only — they do not represent fraud probability or replace an inspection by a certified assessor.
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# If an audit has completed, render Overview KPI cards right under Overview
if "audit_data" in st.session_state:
    _ov_data = st.session_state["audit_data"]
    _ov_audit = _ov_data["audit_report"]
    _ov_invoice = _ov_data["invoice_record"]
    _ov_detections = _ov_data["all_detections_display"]
    _ov_risk = _ov_audit["risk_assessment"]
    _ov_total_val = _ov_invoice["total_validation"]
    _ov_damage_count = sum(len(det["detections"]) for det in _ov_detections)

    ov_col1, ov_col2, ov_col3, ov_col4 = st.columns(4)

    priority_label = _ov_risk["priority"].upper()
    if _ov_risk["priority"] == "Low":
        priority_color = "#34D399"
        priority_badge_class = "badge-emerald"
    elif _ov_risk["priority"] == "Medium":
        priority_color = "#FBBF24"
        priority_badge_class = "badge-amber"
    else:
        priority_color = "#F87171"
        priority_badge_class = "badge-red"

    with ov_col1:
        st.markdown(
            f"""
            <div class="summary-card">
                <div class="summary-card-label">Claim Review Priority Index</div>
                <div class="summary-card-val" style="color: {priority_color};">
                    {_ov_risk["risk_score"]} <span style="font-size: 15px; color: #64748B;">/ 100</span>
                </div>
                <div class="summary-card-sub">
                    <span class="{priority_badge_class}">{priority_label} PRIORITY</span>
                    <div style="margin-top: 6px; font-size: 11.5px; color: #64748B;">
                        Rule-based review indicator, not fraud probability
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with ov_col2:
        val_status_badge = "badge-emerald" if _ov_total_val["matches"] else "badge-red"
        val_status_text = "Totals Match" if _ov_total_val["matches"] else "Discrepancy Found"
        st.markdown(
            f"""
            <div class="summary-card">
                <div class="summary-card-label">Invoice Math Check</div>
                <div class="summary-card-val" style="font-size: 20px;">
                    <span class="{val_status_badge}">{val_status_text}</span>
                </div>
                <div class="summary-card-sub">Line items + tax vs. stated invoice total</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with ov_col3:
        stated_tot = _ov_audit["invoice_total"]
        stated_str = f"₹{stated_tot:,.2f}" if stated_tot is not None else "N/A"
        calc_tot = _ov_audit["calculated_total"]
        calc_str = f"₹{calc_tot:,.2f}" if calc_tot is not None else "N/A"
        st.markdown(
            f"""
            <div class="summary-card">
                <div class="summary-card-label">Stated Invoice Total</div>
                <div class="summary-card-val" style="color: #38BDF8;">{stated_str}</div>
                <div class="summary-card-sub">Calculated total: <strong>{calc_str}</strong></div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with ov_col4:
        st.markdown(
            f"""
            <div class="summary-card">
                <div class="summary-card-label">Detected Damage Areas</div>
                <div class="summary-card-val">{_ov_damage_count}</div>
                <div class="summary-card-sub">Across <strong>{len(_ov_detections)}</strong> uploaded photo(s)</div>
            </div>
            """,
            unsafe_allow_html=True
        )


# -------------------------------------------------------------
# ANALYZE CLAIM (DOCUMENT UPLOAD & SENSITIVITY)
# -------------------------------------------------------------
st.markdown('<div id="analyze-claim" class="nav-anchor"></div>', unsafe_allow_html=True)
st.markdown(
    """
    <div class="section-header">
        <div class="section-title">Analyze Claim</div>
        <p class="section-desc">Upload damage photos and the repair invoice PDF to run an automated claim check.</p>
    </div>
    """,
    unsafe_allow_html=True
)

left_col, right_col = st.columns(2)

with left_col:
    st.markdown(
        """
        <div class="upload-card">
            <div class="upload-card-head">
                <div class="upload-card-title-group">
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#38BDF8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><path d="M20.4 14.5L16 10 4 20"/></svg>
                    <span class="upload-card-title">Vehicle Damage Photos</span>
                </div>
                <span class="format-tag">JPG &bull; PNG</span>
            </div>
            <div class="upload-card-desc">Upload one or more clear photos showing exterior vehicle damage.</div>
        </div>
        """,
        unsafe_allow_html=True
    )
    uploaded_images = st.file_uploader(
        "Upload vehicle damage photographs",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        help="Upload clear photographs showing external vehicle damage.",
        label_visibility="collapsed"
    )
    if uploaded_images:
        st.markdown(
            f'<div class="staged-pill"><span class="staged-dot"></span><strong>{len(uploaded_images)}</strong> photo(s) selected</div>',
            unsafe_allow_html=True
        )

with right_col:
    st.markdown(
        """
        <div class="upload-card">
            <div class="upload-card-head">
                <div class="upload-card-title-group">
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#38BDF8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/></svg>
                    <span class="upload-card-title">Repair Invoice (PDF)</span>
                </div>
                <span class="format-tag">PDF</span>
            </div>
            <div class="upload-card-desc">Upload the digital or scanned repair invoice for line-item extraction.</div>
        </div>
        """,
        unsafe_allow_html=True
    )
    uploaded_pdf = st.file_uploader(
        "Upload mechanic repair invoice (PDF)",
        type=["pdf"],
        help="Upload the digital or scanned mechanic repair receipt.",
        label_visibility="collapsed"
    )
    if uploaded_pdf:
        st.markdown(
            f'<div class="staged-pill"><span class="staged-dot"></span>Selected: <strong>{uploaded_pdf.name}</strong></div>',
            unsafe_allow_html=True
        )

st.markdown('<div style="height: 8px;"></div>', unsafe_allow_html=True)

confidence = st.slider(
    "Damage Detection Sensitivity",
    min_value=0.10,
    max_value=0.90,
    value=0.25,
    step=0.05,
    help="Minimum model confidence required to register a damage prediction. Lower values detect subtle damage; higher values require stronger confidence."
)

if confidence <= 0.20:
    mode_badge = '<span class="mode-pill mode-sensitive">High Sensitivity</span>'
    mode_text = "Detects subtle or minor damage, though false positives may be more likely."
elif confidence <= 0.45:
    mode_badge = '<span class="mode-pill mode-balanced">Balanced</span>'
    mode_text = "Recommended balance between detecting damage and avoiding false detections."
else:
    mode_badge = '<span class="mode-pill mode-strict">Strict</span>'
    mode_text = "Flags only high-confidence damage; minor flaws may be skipped."

st.markdown(
    f"""
    <div class="slider-helper">
        {mode_badge}
        <span class="mode-desc">{mode_text}</span>
    </div>
    """,
    unsafe_allow_html=True
)

run_audit_clicked = st.button("Run Claim Audit", type="primary", use_container_width=True)


# Execute audit pipeline via FastAPI backend
if st.session_state.pop("audit_just_completed", False):
    st.success("Claim audit completed. Review the findings in the workspace below or use the navigation above.")

if run_audit_clicked:
    if not uploaded_images:
        st.error("Please upload at least one vehicle damage photograph.")
        st.stop()

    if uploaded_pdf is None:
        st.error("Please upload the mechanic repair invoice (PDF).")
        st.stop()

    try:
        with st.spinner("Preparing claim documents..."):
            api_files = [
                (
                    "images",
                    (
                        image.name,
                        image.getvalue(),
                        image.type or "image/jpeg"
                    )
                )
                for image in uploaded_images
            ]

            api_files.append(
                (
                    "invoice",
                    (
                        uploaded_pdf.name,
                        uploaded_pdf.getvalue(),
                        "application/pdf"
                    )
                )
            )

        with st.spinner("Running damage detection and invoice analysis..."):
            response = requests.post(
                f"{API_URL}/analyze-claim",
                files=api_files,
                data={"confidence": confidence},
                timeout=300
            )

            response.raise_for_status()
            api_data = response.json()

        all_detections_display = []
        all_detections_serialized = []

        with st.spinner("Preparing results..."):
            for index, item in enumerate(api_data["image_analysis"]):
                if index >= len(uploaded_images):
                    raise ValueError(
                        "The backend returned more image results than were uploaded."
                    )

                original_image = Image.open(
                    BytesIO(uploaded_images[index].getvalue())
                ).convert("RGB")

                annotated_bytes = base64.b64decode(
                    item["annotated_image_base64"]
                )

                annotated_image = Image.open(
                    BytesIO(annotated_bytes)
                ).convert("RGB")

                image_name = item.get(
                    "file_name",
                    uploaded_images[index].name
                )

                all_detections_display.append({
                    "image_name": image_name,
                    "original_image": original_image,
                    "annotated_image": annotated_image,
                    "image_width": item["image_width"],
                    "image_height": item["image_height"],
                    "total_image_pixels": item["total_image_pixels"],
                    "detections": item["detections"],
                    "detected_damages": item["detected_damages"],
                    "combined_damage_pixels": item["combined_damage_pixels"],
                    "combined_damage_percentage": item["combined_damage_percentage"]
                })

                all_detections_serialized.append({
                    "image_name": image_name,
                    "image_width": item["image_width"],
                    "image_height": item["image_height"],
                    "total_image_pixels": item["total_image_pixels"],
                    "detections": item["detections"],
                    "detected_damages": item["detected_damages"],
                    "combined_damage_pixels": item["combined_damage_pixels"],
                    "combined_damage_percentage": item["combined_damage_percentage"]
                })

        if len(all_detections_display) != len(uploaded_images):
            raise ValueError(
                "The backend did not return a result for every uploaded photograph."
            )

        invoice_record = api_data["invoice_analysis"]
        audit_report = api_data["audit_report"]

        st.session_state["audit_data"] = {
            "all_detections_display": all_detections_display,
            "all_detections_serialized": all_detections_serialized,
            "invoice_record": invoice_record,
            "audit_report": audit_report
        }
        st.session_state["audit_just_completed"] = True
        st.rerun()

    except requests.exceptions.ConnectionError:
        st.error(
            "Cannot connect to the ClaimGuard AI backend. "
            "Please make sure the FastAPI server is running on port 8000."
        )

    except requests.exceptions.Timeout:
        st.error(
            "The analysis took too long and timed out. "
            "Please try again with fewer or smaller photographs."
        )

    except requests.exceptions.HTTPError as error:
        st.error(f"Backend returned an HTTP error: {error}")
        try:
            st.json(response.json())
        except Exception:
            st.code(response.text)

    except Exception as error:
        st.error(f"Audit execution interrupted: {error}")
        st.exception(error)


# -------------------------------------------------------------
# DAMAGE DETECTION SECTION
# -------------------------------------------------------------
st.markdown('<div id="damage-detection" class="nav-anchor"></div>', unsafe_allow_html=True)
st.markdown(
    """
    <div class="section-header">
        <div class="section-title">Damage Detection</div>
        <p class="section-desc">Highlighted vehicle damage masks, area coverage, and detection confidence scores.</p>
    </div>
    """,
    unsafe_allow_html=True
)

if "audit_data" in st.session_state:
    data = st.session_state["audit_data"]
    audit_report = data["audit_report"]
    invoice_record = data["invoice_record"]
    all_detections_display = data["all_detections_display"]
    all_detections_serialized = data["all_detections_serialized"]
    risk = audit_report["risk_assessment"]
    total_val = invoice_record["total_validation"]

    for idx, det in enumerate(all_detections_display):
        with st.expander(f"Photo {idx + 1}: {det['image_name']} ({det['image_width']} × {det['image_height']} px)", expanded=True):
            img_tab1, img_tab2 = st.tabs(["Detected Damage Overlay", "Original Photo"])

            with img_tab1:
                st.image(
                    det["annotated_image"],
                    caption=f"Detected Damage — {det['image_name']}",
                    use_container_width=True
                )

            with img_tab2:
                st.image(
                    det["original_image"],
                    caption=f"Original Photo — {det['image_name']}",
                    use_container_width=True
                )

            st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
            d_col1, d_col2 = st.columns([1, 2])

            with d_col1:
                st.markdown(
                    f"""
                    <div style="background-color: #0B1220; border: 1px solid #1E293B; border-radius: 12px; padding: 14px 16px;">
                        <div style="margin-bottom: 8px; font-size: 13px;">
                            <span style="color: #94A3B8;">Damaged Area:</span>
                            <strong style="color: #38BDF8; font-family: 'JetBrains Mono', monospace;">{det['combined_damage_percentage']:.2f}%</strong>
                        </div>
                        <div style="margin-bottom: 8px; font-size: 13px;">
                            <span style="color: #94A3B8;">Damaged Pixels:</span>
                            <strong style="color: #F1F5F9; font-family: 'JetBrains Mono', monospace;">{det['combined_damage_pixels']:,} px</strong>
                        </div>
                        <div style="font-size: 13px;">
                            <span style="color: #94A3B8;">Damage Types:</span>
                            <strong style="color: #F1F5F9;">{', '.join(det['detected_damages']) if det['detected_damages'] else 'None detected'}</strong>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            with d_col2:
                if det["detections"]:
                    det_df = pd.DataFrame(det["detections"])
                    det_df = det_df.rename(columns={
                        "damage_class": "Damage Type",
                        "confidence": "Confidence",
                        "damage_pixels": "Pixels",
                        "image_area_percentage": "Area %"
                    })
                    _render_selectable_dataframe(
                        det_df,
                        multiselect_key=f"damage_cols_{idx}",
                        format_map={
                            "Confidence": "{:.2%}",
                            "Pixels": "{:,} px",
                            "Area %": "{:.2f}%"
                        },
                        hide_index=True,
                    )
                else:
                    st.info("No damage detected above the selected confidence threshold.")
else:
    st.markdown(
        '<div class="empty-state-card">Your evidence workspace is ready. Add vehicle photographs and the repair invoice above to begin a claim review.</div>',
        unsafe_allow_html=True
    )


# -------------------------------------------------------------
# INVOICE AUDIT SECTION
# -------------------------------------------------------------
st.markdown('<div id="invoice-audit" class="nav-anchor"></div>', unsafe_allow_html=True)
st.markdown(
    """
    <div class="section-header">
        <div class="section-title">Invoice Audit</div>
        <p class="section-desc">Extracted invoice details, financial totals, and line-item comparison against detected damage.</p>
    </div>
    """,
    unsafe_allow_html=True
)

if "audit_data" in st.session_state:
    details = invoice_record["invoice_details"]

    st.markdown(
        f"""
        <div class="meta-grid-box">
            <div class="meta-card-cell">
                <div class="meta-card-label">Invoice Number</div>
                <div class="meta-card-val">{details.get('invoice_number') or 'Not Found'}</div>
            </div>
            <div class="meta-card-cell">
                <div class="meta-card-label">Invoice Date</div>
                <div class="meta-card-val">{details.get('date') or 'Not Found'}</div>
            </div>
            <div class="meta-card-cell">
                <div class="meta-card-label">Vehicle Registration</div>
                <div class="meta-card-val">{details.get('registration') or 'Not Found'}</div>
            </div>
            <div class="meta-card-cell">
                <div class="meta-card-label">Vehicle</div>
                <div class="meta-card-val">{details.get('vehicle') or 'Not Found'}</div>
            </div>
            <div class="meta-card-cell">
                <div class="meta-card-label">Workshop</div>
                <div class="meta-card-val">{details.get('workshop_name') or 'Not Found'}</div>
            </div>
            <div class="meta-card-cell">
                <div class="meta-card-label">PDF Read Mode</div>
                <div class="meta-card-val">{invoice_record.get('extraction_method', 'Digital PDF')}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    fin_col1, fin_col2 = st.columns([3, 2])

    with fin_col1:
        st.markdown("**Billed Repair Items**")
        if invoice_record["repair_items"]:
            items_df = pd.DataFrame(invoice_record["repair_items"])
            items_df.index = items_df.index + 1
            items_df = items_df.rename(columns={
                "description": "Repair Item",
                "amount": "Amount (₹)"
            })
            _render_selectable_dataframe(
                items_df,
                multiselect_key="billed_items_cols",
                format_map={"Amount (₹)": "₹{:,.2f}"},
                hide_index=False,
            )
        else:
            st.warning("No repair line items were found in this invoice.")

    with fin_col2:
        st.markdown("**Financial Summary**")
        items_tot = total_val.get("items_total", 0.0)
        sub_tot = total_val.get("subtotal")
        tax_amt = total_val.get("tax_amount", 0.0)
        tax_rate = total_val.get("tax_rate")
        stated_tot = total_val.get("stated_total")
        calc_tot = total_val.get("calculated_total")

        tax_label = f"GST ({tax_rate:g}%)" if tax_rate else "Tax"

        ledger_html = f"""
        <div class="ledger-container">
            <div class="ledger-row">
                <span class="ledger-row-muted">Sum of Line Items</span>
                <span class="ledger-row-val">₹{items_tot:,.2f}</span>
            </div>
            <div class="ledger-row">
                <span class="ledger-row-muted">Stated Subtotal</span>
                <span class="ledger-row-val">{f"₹{sub_tot:,.2f}" if sub_tot is not None else "N/A"}</span>
            </div>
            <div class="ledger-row">
                <span class="ledger-row-muted">{tax_label}</span>
                <span class="ledger-row-val">₹{tax_amt:,.2f}</span>
            </div>
            <hr class="ledger-divider"/>
            <div class="ledger-row">
                <span class="ledger-grand-title">Calculated Total</span>
                <span class="ledger-grand-val">₹{calc_tot:,.2f}</span>
            </div>
            <div class="ledger-row">
                <span class="ledger-grand-title">Stated Invoice Total</span>
                <span class="ledger-grand-val">{f"₹{stated_tot:,.2f}" if stated_tot is not None else "N/A"}</span>
            </div>
            <div style="padding-top: 10px; margin-top: 8px; border-top: 1px solid #1E293B; font-size: 12.5px; color: #94A3B8;">
                {total_val.get('message', '')}
            </div>
        </div>
        """
        st.markdown(ledger_html, unsafe_allow_html=True)

    st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)
    st.markdown("**Repair-to-Damage Comparison**")

    if audit_report["repair_comparison"]:
        rep_rows = []
        for rep in audit_report["repair_comparison"]:
            matched_str = ", ".join(rep["related_detected_damages"]) if rep["related_detected_damages"] else "—"

            rep_rows.append({
                "Repair Description": rep["repair_description"],
                "Amount (₹)": float(rep["repair_amount"]),
                "Review Status": rep["status"],
                "Matched Photo Damage": matched_str
            })

        matrix_df = pd.DataFrame(rep_rows)
        _render_selectable_dataframe(
            matrix_df,
            multiselect_key="repair_comparison_cols",
            format_map={"Amount (₹)": "₹{:,.2f}"},
            hide_index=True,
            status_col="Review Status",
        )
    else:
        st.info("No repair items available for comparison.")

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    rf_col1, rf_col2 = st.columns(2)

    with rf_col1:
        st.markdown("**Damage-to-Repair Coverage**")

    damage_summary = audit_report.get("damage_audit_summary", {})
    explicit_matches = damage_summary.get("explicit_damage_matches", [])
    related_repairs = damage_summary.get("related_part_repairs", [])
    no_related = damage_summary.get("no_related_repair_found", [])

    if explicit_matches:
        st.success(
            "Explicit damage-category matches: **" +
            ", ".join(item["damage_category"] for item in explicit_matches) +
            "**"
        )

    if related_repairs:
        related_text = ", ".join(
            item["damage_category"] for item in related_repairs
        )
        st.info(
            "Related part-repair evidence (location and damage category "
            f"not explicitly verified): **{related_text}**"
        )

    if no_related:
        st.warning(
            "No related repair found for: **" + ", ".join(no_related) + "**"
        )
    elif not explicit_matches and not related_repairs:
        st.info("No detected damage categories available for comparison.")

    with rf_col2:
        st.markdown("**Review Notes**")
        if risk["reasons"]:
            for r in risk["reasons"]:
                st.markdown(f"&bull; {r}")
        else:
            st.markdown("&bull; No discrepancies flagged by the rule checks.")
else:
    st.markdown(
        '<div class="empty-state-card">Invoice evidence will appear here after you run a claim review.</div>',
        unsafe_allow_html=True
    )


# -------------------------------------------------------------
# REPORTS SECTION
# -------------------------------------------------------------
st.markdown('<div id="reports" class="nav-anchor"></div>', unsafe_allow_html=True)
st.markdown(
    """
    <div class="section-header">
        <div class="section-title">Reports</div>
        <p class="section-desc">Export the structured audit findings and summary metrics as JSON.</p>
    </div>
    """,
    unsafe_allow_html=True
)

if "audit_data" in st.session_state:
    # Sanitized JSON export payload (excludes PIL Image and NumPy arrays)
    complete_export_record = {
        "invoice_details": audit_report["invoice_details"],
        "invoice_total": audit_report["invoice_total"],
        "calculated_total": audit_report["calculated_total"],
        "total_matches": audit_report["total_matches"],
        "detected_damages": audit_report["detected_damages"],
        "repair_comparison": audit_report["repair_comparison"],
        "related_part_damages": audit_report.get("related_part_damages", []),
        "damage_audit_summary": audit_report.get("damage_audit_summary", {}),
        "unbilled_damages": audit_report["unbilled_damages"],
        "risk_assessment": audit_report["risk_assessment"],
        "disclaimer": audit_report["disclaimer"],
        "photograph_results": all_detections_serialized
    }

    report_json_str = json.dumps(
        complete_export_record,
        indent=4,
        ensure_ascii=False,
        default=str
    )

    st.download_button(
        "Download JSON Audit Report",
        data=report_json_str,
        file_name="vehicle_claim_audit_report.json",
        mime="application/json",
        use_container_width=True
    )
else:
    st.markdown(
        '<div class="empty-state-card">Your export-ready audit report will appear here after analysis is complete.</div>',
        unsafe_allow_html=True
    )
