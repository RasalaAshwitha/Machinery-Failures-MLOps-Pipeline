from pathlib import Path
from datetime import datetime
from html import escape
import os
import random
import sys
import json
import base64
from urllib.parse import quote

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# ============================================================
# PROJECT PATH CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


# ============================================================
# FEATURE ENGINEERING IMPORT
# ============================================================

from src.feature_engineering import (
    add_engineered_features,
    SELECTED_FEATURES,
    SOURCE_COLUMNS,
    normalize_installation_year,
)
try:
    from src.scaling import (
        load_scaler_stats,
        raw_to_standardized,
        standardized_to_raw,
        save_scaler_stats,
        stats_from_frames,
    )

    SCALING_AVAILABLE = True
except ImportError:
    # src/scaling.py is missing: run in standardized-input mode instead of crashing.
    SCALING_AVAILABLE = False

    def load_scaler_stats(path=None):
        return None

    def raw_to_standardized(values, stats):
        return dict(values)

    def standardized_to_raw(value, feature, stats):
        return float(value)

    def save_scaler_stats(stats, path=None):
        return None

    def stats_from_frames(raw_df, standardized_df=None):
        return {}, []


try:
    from src.tracking import (
        log_prediction_run,
        mlflow_installed,
        recent_runs,
        tracking_uri,
        ui_command,
    )

    TRACKING_AVAILABLE = True
except ImportError:
    # src/tracking.py is missing: the app runs without MLflow tracking.
    TRACKING_AVAILABLE = False

    def log_prediction_run(params, metrics, tags=None):
        return {"run_id": None, "error": "src/tracking.py not found"}

    def mlflow_installed():
        return False

    def recent_runs(max_results=20):
        return None

    def tracking_uri():
        return "mlruns"

    def ui_command():
        return "mlflow ui"


# ============================================================
# STREAMLIT CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Machinery Failure Prediction",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ============================================================
# FILE PATHS
# ============================================================

MODEL_PATH = ROOT_DIR / "models" / "champion_bundle.joblib"
MODEL_PATH_ALT = ROOT_DIR / "models" / "champion_bundle.pkl"

DATA_PATHS = [
    ROOT_DIR / "data" / "raw" / "machinery_failure_cleaned_dataset.csv",
    ROOT_DIR / "data" / "interim" / "machinery.csv",
    ROOT_DIR / "data" / "processed" / "train.csv",
]

REPORT_DIR = ROOT_DIR / "reports"
PREDICTION_LOG = REPORT_DIR / "prediction_history.csv"

TARGET = "Failure_Within_7_Days"

# Monitoring settings
MIN_DRIFT_SAMPLES = 10      # predictions needed before drift is judged
DRIFT_THRESHOLD = 0.3       # standardized mean difference that flags a feature
DRIFT_SHARE_ALERT = 0.3     # share of drifted features that raises a warning
RAW_PREFIX = "raw__"        # real-unit readings are logged with this prefix


# ============================================================
# INPUT FEATURES
# ============================================================

INSTALLATION_YEAR_COLUMN = "num__Installation_Year"

MACHINE_TYPE_COLUMNS = [
    "cat__Machine_Type_CNC_Mill",
    "cat__Machine_Type_Carton_Former",
    "cat__Machine_Type_Robot_Arm",
    "cat__Machine_Type_Forklift_Electric",
    "cat__Machine_Type_Laser_Cutter",
]

# Every machine type in the dataset (33). The model only has separate inputs for the five in
# MACHINE_TYPE_COLUMNS (chosen in the Sprint 3 feature selection). Any other type is encoded as
# all zeros, which is exactly how those machines looked during training. Failure rates are almost
# identical across types (5.7% to 6.4%), and adding all 33 as inputs did not improve the model.
ALL_MACHINE_TYPES = [
    "3D_Printer",
    "AGV",
    "Automated_Screwdriver",
    "Boiler",
    "CMM",
    "CNC_Lathe",
    "CNC_Mill",
    "Carton_Former",
    "Compressor",
    "Conveyor_Belt",
    "Crane",
    "Dryer",
    "Forklift_Electric",
    "Furnace",
    "Grinder",
    "Heat_Exchanger",
    "Hydraulic_Press",
    "Industrial_Chiller",
    "Injection_Molder",
    "Labeler",
    "Laser_Cutter",
    "Mixer",
    "Palletizer",
    "Pick_and_Place",
    "Press_Brake",
    "Pump",
    "Robot_Arm",
    "Shrink_Wrapper",
    "Shuttle_System",
    "Vacuum_Packer",
    "Valve_Controller",
    "Vision_System",
    "XRay_Inspector",
]

AI_SUPERVISION_COLUMN = "cat__AI_Supervision_True"

CATEGORICAL_COLUMNS = MACHINE_TYPE_COLUMNS + [AI_SUPERVISION_COLUMN]

ALL_NUMERIC_INPUT_COLUMNS = SOURCE_COLUMNS + [INSTALLATION_YEAR_COLUMN]

ALL_INPUT_COLUMNS = ALL_NUMERIC_INPUT_COLUMNS + CATEGORICAL_COLUMNS

# Colour palette used across the page
INDIGO = "#a5b4fc"
TEAL = "#5eead4"
AMBER = "#fcd34d"
PINK = "#f9a8d4"
SKY = "#7dd3fc"
GREEN = "#86efac"
RED = "#fda4af"
ACCENTS = [INDIGO, TEAL, AMBER, PINK, SKY]


# ============================================================
# BACKGROUND IMAGE
# ============================================================
# Use your own machinery photos: put .jpg / .png / .webp files in
# assets/backgrounds/ (one is picked at random per visit), or a single
# assets/background.jpg. Without pictures, a built-in pastel factory scene
# (robot arm, crane, conveyor, factories) is drawn, so no files are needed.

DEFAULT_BG_SVG = """<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1600 900' preserveAspectRatio='xMidYMid slice'>
<defs>
<linearGradient id='sky' x1='0' y1='0' x2='0' y2='1'>
<stop offset='0' stop-color='#ede9fe'/><stop offset='0.55' stop-color='#e0f2fe'/><stop offset='1' stop-color='#dcfce7'/>
</linearGradient>
<pattern id='grid' width='60' height='60' patternUnits='userSpaceOnUse'>
<path d='M60 0H0V60' fill='none' stroke='#6366f1' stroke-opacity='0.06' stroke-width='1'/>
</pattern>
</defs>
<rect width='1600' height='900' fill='url(#sky)'/>
<rect width='1600' height='900' fill='url(#grid)'/>
<g fill='none' stroke='#a5b4fc' stroke-opacity='0.5' stroke-width='16' stroke-dasharray='20 14'>
<circle cx='190' cy='210' r='120'/><circle cx='1130' cy='120' r='70'/>
</g>
<g fill='none' stroke='#5eead4' stroke-opacity='0.5' stroke-width='3'>
<circle cx='190' cy='210' r='62'/><circle cx='1130' cy='120' r='34'/>
</g>
<rect x='0' y='56' width='1600' height='10' fill='#c4b5fd' fill-opacity='0.55'/>
<rect x='1310' y='44' width='74' height='34' rx='6' fill='#a5b4fc' fill-opacity='0.7'/>
<line x1='1347' y1='78' x2='1347' y2='250' stroke='#818cf8' stroke-opacity='0.6' stroke-width='5'/>
<circle cx='1347' cy='262' r='13' fill='none' stroke='#818cf8' stroke-opacity='0.7' stroke-width='5'/>
<rect x='1312' y='278' width='70' height='48' rx='4' fill='#fde68a' fill-opacity='0.8' stroke='#f59e0b' stroke-opacity='0.5' stroke-width='3'/>
<g fill='#c7d2fe' fill-opacity='0.75'>
<path d='M0 900 V660 L95 606 V660 L190 606 V660 L285 606 V660 L380 606 V900 Z'/>
<rect x='312' y='470' width='36' height='190'/><rect x='214' y='510' width='30' height='150'/>
</g>
<g fill='#bfdbfe' fill-opacity='0.8'>
<path d='M1220 900 V650 L1310 598 V650 L1400 598 V650 L1490 598 V650 L1600 598 V900 Z'/>
<rect x='1520' y='455' width='38' height='195'/>
</g>
<g fill='#ffffff' fill-opacity='0.7'>
<circle cx='330' cy='448' r='20'/><circle cx='352' cy='414' r='27'/><circle cx='384' cy='374' r='34'/>
<circle cx='1539' cy='432' r='20'/><circle cx='1560' cy='398' r='27'/>
</g>
<g fill='#a5b4fc' fill-opacity='0.55'>
<rect x='36' y='640' width='34' height='26' rx='4'/><rect x='110' y='640' width='34' height='26' rx='4'/><rect x='184' y='640' width='34' height='26' rx='4'/>
<rect x='1262' y='632' width='34' height='26' rx='4'/><rect x='1340' y='632' width='34' height='26' rx='4'/><rect x='1418' y='632' width='34' height='26' rx='4'/>
</g>
<g transform='translate(652,185) scale(0.78)'>
<g fill='none' stroke='#818cf8' stroke-opacity='0.6' stroke-width='16' stroke-linecap='round' stroke-linejoin='round'>
<path d='M1010 800 V730 L960 590 L1070 470 L1150 482'/>
</g>
<g fill='#a5b4fc' fill-opacity='0.8'>
<rect x='960' y='800' width='100' height='42' rx='8'/>
<circle cx='1010' cy='730' r='26'/><circle cx='960' cy='590' r='22'/><circle cx='1070' cy='470' r='19'/>
</g>
<g fill='none' stroke='#818cf8' stroke-opacity='0.7' stroke-width='9' stroke-linecap='round'>
<path d='M1150 482 L1182 462 M1150 482 L1182 502'/>
</g>
<g fill='none' stroke='#99f6e4' stroke-opacity='0.9' stroke-width='5'>
<circle cx='1010' cy='730' r='11'/><circle cx='960' cy='590' r='9'/><circle cx='1070' cy='470' r='8'/>
</g>
</g>
<rect x='0' y='842' width='1600' height='14' fill='#a5b4fc' fill-opacity='0.6'/>
<g fill='none' stroke='#818cf8' stroke-opacity='0.6' stroke-width='5'>
<circle cx='60' cy='874' r='12'/><circle cx='200' cy='874' r='12'/><circle cx='340' cy='874' r='12'/><circle cx='480' cy='874' r='12'/><circle cx='620' cy='874' r='12'/><circle cx='760' cy='874' r='12'/><circle cx='900' cy='874' r='12'/><circle cx='1040' cy='874' r='12'/><circle cx='1180' cy='874' r='12'/><circle cx='1320' cy='874' r='12'/><circle cx='1460' cy='874' r='12'/>
</g>
<g fill='#fde68a' fill-opacity='0.85' stroke='#f59e0b' stroke-opacity='0.45' stroke-width='3'>
<rect x='120' y='798' width='64' height='44' rx='4'/><rect x='520' y='790' width='76' height='52' rx='4'/><rect x='820' y='800' width='64' height='42' rx='4'/><rect x='1240' y='796' width='68' height='46' rx='4'/>
</g>
<g fill='none' stroke='#5eead4' stroke-opacity='0.55' stroke-width='3'>
<path d='M0 790 H120'/><path d='M1600 760 H1500'/>
</g>
</svg>"""


GEAR_SVG = """<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 200 200'>
<g fill='none'>
<circle cx='100' cy='100' r='84' stroke='#c4b5fd' stroke-width='20' stroke-dasharray='17.6 13.2'/>
<circle cx='100' cy='100' r='70' stroke='#bfdbfe' stroke-width='5'/>
<circle cx='100' cy='100' r='26' stroke='#99f6e4' stroke-width='7'/>
<g stroke='#99f6e4' stroke-width='5'><line x1='100' y1='30' x2='100' y2='74'/><line x1='100' y1='126' x2='100' y2='170'/><line x1='30' y1='100' x2='74' y2='100'/><line x1='126' y1='100' x2='170' y2='100'/></g>
</g></svg>"""


BACKGROUND_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}


def _background_photos():
    """Your own machinery pictures: assets/backgrounds/*  or assets/background.jpg"""
    assets = ROOT_DIR / "assets"
    photos = []

    folder = assets / "backgrounds"
    if folder.exists():
        photos += sorted(
            path
            for path in folder.iterdir()
            if path.suffix.lower() in BACKGROUND_TYPES
        )

    for stem in ("background", "bg"):
        for extension in BACKGROUND_TYPES:
            path = assets / f"{stem}{extension}"
            if path.exists():
                photos.append(path)

    return photos


@st.cache_data(show_spinner=False)
def _photo_data_uri(path_text, modified_time):
    path = Path(path_text)
    mime = BACKGROUND_TYPES[path.suffix.lower()]
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()


def background_css():
    """CSS value for the page background.

    With pictures in assets/backgrounds (or assets/background.jpg) one is
    picked per visit and given a soft pastel wash so text stays readable.
    Without pictures, the built-in machinery illustration is used.
    """
    photos = _background_photos()

    if photos:
        by_name = {str(path): path for path in photos}
        chosen = st.session_state.get("background_photo")

        if chosen not in by_name:
            chosen = random.choice(list(by_name))
            st.session_state["background_photo"] = chosen

        path = by_name[chosen]
        try:
            uri = _photo_data_uri(str(path), path.stat().st_mtime)
            return (
                "linear-gradient(rgba(237, 233, 254, 0.50), "
                'rgba(224, 242, 254, 0.50)), url("' + uri + '")'
            )
        except Exception:
            pass

    return 'url("data:image/svg+xml,' + quote(DEFAULT_BG_SVG, safe="") + '")'


# ============================================================
# CUSTOM STYLING  (one page view, no page scrolling)
# ============================================================
# Type scale: title 1.5rem | sub-heading 1.1rem | body 1rem |
# labels 0.9rem | captions 0.85rem

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

/* ---------- Background image + no page scroll ---------- */
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], section.main {
    height: 100vh;
    overflow: hidden !important;
}
.stApp {
    background-image: __BG__;
    background-size: cover;
    background-position: center;
    background-repeat: no-repeat;
    background-attachment: fixed;
    color: #1e293b;
}
/* very short screens: allow scrolling rather than cutting content off */
@media (max-height: 640px) {
    html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], section.main {
        height: auto;
        overflow: auto !important;
    }
}

.stApp, .stApp p, .stApp label, .stApp li, .stApp td, .stApp th,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp input,
.stApp button, .stApp textarea {
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important;
}
.stApp p, .stApp li, .stApp [data-testid="stMarkdownContainer"] {
    color: #1e293b;
    font-size: 1rem;
    line-height: 1.5;
}
.stApp h4 {
    font-size: 1.1rem !important;
    font-weight: 700 !important;
    color: #0f172a !important;
    margin: 0 0 6px 0 !important;
    padding: 0 !important;
}
.stApp [data-testid="stCaptionContainer"], .stApp small {
    font-size: 0.85rem !important;
    color: #64748b !important;
}
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"], footer {
    display: none !important;
}
[data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none; }
[data-testid="stVerticalBlock"] { gap: 0.55rem; }

/* The content sits on a soft white panel above the picture */
.block-container {
    max-width: 1240px;
    margin: 14px auto;
    padding: 14px 22px 14px 22px !important;
    background: rgba(255, 255, 255, 0.90);
    border-radius: 22px;
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.35);
    backdrop-filter: blur(6px);
}

/* ---------- Header bar ---------- */
.hero {
    background: linear-gradient(120deg, #1e1b4b, #312e81);
    border-radius: 14px;
    padding: 12px 20px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    flex-wrap: wrap;
}
.hero h1 {
    color: #ffffff !important;
    font-size: 1.5rem;
    font-weight: 700;
    margin: 0 !important;
    padding: 0 !important;
    line-height: 1.2;
}
.hero p { color: #c7d2fe !important; font-size: 0.9rem; margin: 2px 0 0 0; }
.hero-chips { text-align: right; }
.chip {
    display: inline-block;
    padding: 3px 11px;
    margin: 2px 0 2px 6px;
    border-radius: 999px;
    font-size: 0.85rem;
    font-weight: 600;
}
.chip-ok   { background: #d1fae5; color: #065f46; }
.chip-warn { background: #fef3c7; color: #92400e; }
.chip-bad  { background: #fee2e2; color: #991b1b; }
.chip-info { background: rgba(255, 255, 255, 0.16); color: #e0e7ff; }

/* ---------- Page navigation (radio styled as pills) ---------- */
.st-key-page [role="radiogroup"] { gap: 10px; flex-wrap: wrap; }
.st-key-page [role="radiogroup"] label {
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 999px;
    padding: 6px 20px;
    cursor: pointer;
}
.st-key-page [role="radiogroup"] label > div:first-child { display: none; }
.st-key-page [role="radiogroup"] label p { font-size: 1rem !important; font-weight: 600 !important; color: #334155 !important; }
.st-key-page [role="radiogroup"] label:has(input:checked) { background: #4f46e5; border-color: #4f46e5; }
.st-key-page [role="radiogroup"] label:has(input:checked) p { color: #ffffff !important; }
.st-key-page [role="radiogroup"] label:hover { border-color: #4f46e5; }

/* ---------- KPI tiles ---------- */
.kpi {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-top: 4px solid #4f46e5;
    border-radius: 12px;
    padding: 8px 14px;
    height: 100%;
}
.kpi .label { color: #64748b; font-size: 0.85rem; font-weight: 500; }
.kpi .value { color: #0f172a; font-size: 1.15rem; font-weight: 700; margin-top: 1px; word-break: break-word; }

/* ---------- Form ---------- */
[data-testid="stForm"] {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 16px;
    padding: 14px 18px 14px 18px;
}
.group-title {
    font-size: 1rem; font-weight: 700; color: #0f172a;
    margin: 0 0 6px 0;
    padding-left: 10px;
    border-left: 4px solid #4f46e5;
    display: block;
}
.group-sensors { border-left-color: #0d9488; margin-top: 6px; }

.stApp label p, .stApp [data-testid="stWidgetLabel"] p {
    color: #334155 !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
}
.stApp [data-baseweb="input"], .stApp [data-baseweb="base-input"] {
    background: #ffffff !important;
    border-radius: 8px !important;
}
.stApp [data-baseweb="input"] input, .stApp [data-baseweb="base-input"] input {
    color: #0f172a !important;
    -webkit-text-fill-color: #0f172a !important;
    font-size: 1rem !important;
    font-weight: 500 !important;
    background: transparent !important;
}
.stApp [data-baseweb="input"] { border: 1px solid #cbd5e1 !important; }
.stApp [data-baseweb="select"] > div {
    background: #ffffff !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 8px !important;
    color: #0f172a !important;
}
.stApp [data-baseweb="select"] * { color: #0f172a !important; font-size: 1rem !important; }
[data-baseweb="popover"] ul, [data-baseweb="popover"] li {
    background: #ffffff !important;
    color: #0f172a !important;
}
[data-baseweb="popover"] li:hover { background: #eef2ff !important; }
.stApp [data-testid="stRadio"] label p { font-weight: 500 !important; font-size: 1rem !important; }

/* Submit button */
[data-testid="stFormSubmitButton"] button {
    background: #4f46e5 !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.55rem 1rem !important;
    font-size: 1.05rem !important;
    font-weight: 700 !important;
}
[data-testid="stFormSubmitButton"] button p { color: #ffffff !important; font-size: 1.05rem !important; font-weight: 700 !important; }
[data-testid="stFormSubmitButton"] button:hover { background: #4338ca !important; }

/* ---------- Result ---------- */
.result {
    border-radius: 16px;
    padding: 18px 22px;
    color: #ffffff;
}
.result.risk { background: #dc2626; }
.result.safe { background: #059669; }
.result .headline { font-size: 1.5rem; font-weight: 700; color: #ffffff; line-height: 1.25; }
.result .message  { font-size: 1rem; margin-top: 4px; color: #ffffff; }
.result .note     { font-size: 0.85rem; margin-top: 8px; color: #ffffff; opacity: 0.9; }
.meter-wrap { margin-top: 12px; }
.meter-label { font-size: 0.9rem; font-weight: 600; color: #ffffff; margin-bottom: 6px; }
.meter { position: relative; height: 12px; background: rgba(255,255,255,0.3); border-radius: 999px; }
.meter .fill { height: 100%; background: #ffffff; border-radius: 999px; }
.meter .mark { position: absolute; top: -5px; width: 3px; height: 22px; background: #0f172a; border-radius: 2px; }

.drivers {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 10px 16px;
}
.drivers .drivers-title { font-size: 1rem; font-weight: 700; color: #0f172a; margin-bottom: 4px; }
.drivers table { width: 100%; border-collapse: collapse; }
.drivers td { padding: 4px 0; font-size: 0.9rem; color: #334155; border-top: 1px solid #f1f5f9; }
.drivers td.num { text-align: right; font-weight: 700; color: #0f172a; }

/* ---------- Banners ---------- */
.banner { border-radius: 10px; padding: 9px 14px; font-weight: 500; font-size: 0.9rem; margin: 4px 0; }
.banner.ok   { background: #ecfdf5; color: #065f46; border: 1px solid #a7f3d0; }
.banner.bad  { background: #fef2f2; color: #991b1b; border: 1px solid #fecaca; }
.banner.info { background: #f0f9ff; color: #075985; border: 1px solid #bae6fd; }
.banner.warn { background: #fffbeb; color: #92400e; border: 1px solid #fde68a; }

.empty {
    background: #ffffff; border: 1px dashed #a5b4fc; border-radius: 12px;
    padding: 30px 20px; text-align: center; color: #475569; font-weight: 500; font-size: 1rem;
}

/* ---------- Feature chips ---------- */
.feat {
    display: inline-block; margin: 3px 5px 3px 0; padding: 4px 10px;
    border-radius: 8px; font-size: 0.85rem; font-weight: 500;
}

/* ---------- Tables, tabs, bordered boxes ---------- */
[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] { font-size: 1rem; font-weight: 600; padding: 6px 14px; }

/* tiny footer pinned to the bottom, takes no layout space */
.footer {
    position: fixed; left: 50%; bottom: 4px; transform: translateX(-50%);
    background: rgba(15, 23, 42, 0.72); color: #e2e8f0;
    font-size: 0.8rem; padding: 2px 14px; border-radius: 999px;
    pointer-events: none; z-index: 5;
}

/* =====================================================
   Creative touches: animated gears, glass, glow, motion
   ===================================================== */
@keyframes spin     { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }
@keyframes spinback { from { transform: rotate(360deg); } to { transform: rotate(0deg); } }
@keyframes shimmer  { 0% { background-position: 0% 50%; } 50% { background-position: 100% 50%; } 100% { background-position: 0% 50%; } }
@keyframes glowRed  { 0%, 100% { box-shadow: 0 0 0 0 rgba(220, 38, 38, 0.55); } 50% { box-shadow: 0 0 0 14px rgba(220, 38, 38, 0); } }
@keyframes glowGreen{ 0%, 100% { box-shadow: 0 0 0 0 rgba(5, 150, 105, 0.5); } 50% { box-shadow: 0 0 0 14px rgba(5, 150, 105, 0); } }
@keyframes floatIn  { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }

/* slowly turning gears in the corners of the picture */
.stApp::before, .stApp::after {
    content: "";
    position: fixed;
    background: url("data:image/svg+xml,__GEAR__") center / contain no-repeat;
    pointer-events: none;
    z-index: 0;
}
.stApp::before { width: 380px; height: 380px; left: -110px; bottom: -110px; opacity: 0.45; animation: spin 70s linear infinite; }
.stApp::after  { width: 260px; height: 260px; right: -70px; top: -70px;    opacity: 0.40; animation: spinback 50s linear infinite; }

.block-container {
    position: relative;
    z-index: 2;
    background: rgba(255, 255, 255, 0.86);
    border: 1px solid rgba(255, 255, 255, 0.7);
    animation: floatIn 0.5s ease both;
}

/* display font for headings and numbers */
.hero h1, .result .headline, .kpi .value, .group-title, .stApp h4,
.drivers .drivers-title, .gauge-big {
    font-family: 'Space Grotesk', 'Inter', system-ui, sans-serif !important;
}

/* header bar with a slow colour shimmer */
.hero {
    background: linear-gradient(120deg, #1e1b4b, #4338ca, #0f766e, #1e1b4b);
    background-size: 300% 300%;
    animation: shimmer 16s ease infinite;
    box-shadow: 0 10px 26px rgba(49, 46, 129, 0.35);
}
.hero h1 { font-size: 1.6rem; letter-spacing: 0.2px; }

/* glowing active page button */
.st-key-page [role="radiogroup"] label { transition: all 0.2s ease; }
.st-key-page [role="radiogroup"] label:hover { transform: translateY(-2px); }
.st-key-page [role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(90deg, #4f46e5, #0d9488);
    border-color: transparent;
    box-shadow: 0 6px 18px rgba(79, 70, 229, 0.45);
}

/* tiles lift on hover */
.kpi { transition: transform 0.2s ease, box-shadow 0.2s ease; }
.kpi:hover { transform: translateY(-3px); box-shadow: 0 10px 22px rgba(15, 23, 42, 0.14); }

/* form card with a coloured top edge */
[data-testid="stForm"] {
    border-top: 5px solid transparent;
    border-image: linear-gradient(90deg, #4f46e5, #0d9488, #db2777) 1;
    border-image-slice: 1;
    box-shadow: 0 10px 28px rgba(79, 70, 229, 0.10);
}
[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(90deg, #4f46e5, #0d9488) !important;
    box-shadow: 0 8px 20px rgba(79, 70, 229, 0.35);
    transition: transform 0.15s ease, filter 0.15s ease;
}
[data-testid="stFormSubmitButton"] button:hover { transform: translateY(-2px); filter: brightness(1.08); background: linear-gradient(90deg, #4f46e5, #0d9488) !important; }

/* result cards: gradient + pulsing glow + gauge */
.result { animation: floatIn 0.4s ease both; }
.result.risk { background: linear-gradient(135deg, #b91c1c, #f97316); animation: floatIn 0.4s ease both, glowRed 2.2s ease-in-out infinite; }
.result.safe { background: linear-gradient(135deg, #047857, #14b8a6); animation: floatIn 0.4s ease both, glowGreen 2.6s ease-in-out infinite; }
.gauge { width: 100%; max-width: 250px; display: block; margin: 6px auto 0 auto; }
.drivers { animation: floatIn 0.5s ease both; }
.drivers td.bar { width: 38%; padding-left: 10px; }
.drivers .track { height: 8px; background: #e2e8f0; border-radius: 999px; overflow: hidden; }
.drivers .track > div { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #4f46e5, #0d9488); }

/* empty state with a turning gear */
.empty .gear { width: 74px; height: 74px; display: block; margin: 0 auto 8px auto; animation: spin 9s linear infinite; }

/* =====================================================
   Single-view layout: drift strip + fit-to-screen zoom
   ===================================================== */
[data-testid="stForm"] [data-testid="stVerticalBlock"] { gap: 0.35rem; }
[data-testid="stNumberInput"] label, [data-testid="stSelectbox"] label { margin-bottom: 2px; }

/* shrink the whole panel a little on shorter screens so nothing scrolls */
@media (max-height: 859px) { .block-container { zoom: 0.92; } }
@media (max-height: 779px) { .block-container { zoom: 0.84; } }
@media (max-height: 699px) { .block-container { zoom: 0.76; } }
@media (max-height: 640px) { .block-container { zoom: 1; } }

.drift-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 10px 16px 12px 16px;
    min-height: 168px;
    height: 100%;
}
.drift-head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 8px; }
.drift-title { font-family: 'Space Grotesk', 'Inter', sans-serif; font-size: 1.05rem; font-weight: 700; color: #0f172a; }
.pill { display: inline-block; padding: 3px 12px; border-radius: 999px; font-size: 0.85rem; font-weight: 700; }
.pill.ok   { background: #d1fae5; color: #065f46; }
.pill.bad  { background: #fee2e2; color: #991b1b; }
.pill.info { background: #e0f2fe; color: #075985; }
.drift-stats { display: flex; gap: 26px; margin-bottom: 6px; }
.drift-stats b { display: block; font-family: 'Space Grotesk', 'Inter', sans-serif; font-size: 1.5rem; font-weight: 700; color: #0f172a; line-height: 1.15; }
.drift-stats span { display: block; font-size: 0.85rem; color: #64748b; }
.drift-note { font-size: 0.9rem; color: #475569; margin-top: 4px; }
.progress { height: 10px; background: #e2e8f0; border-radius: 999px; overflow: hidden; margin: 8px 0 4px 0; }
.progress > div { height: 100%; background: linear-gradient(90deg, #4f46e5, #0d9488); border-radius: 999px; }
.drow { display: flex; align-items: center; gap: 10px; margin: 6px 0; }
.dname { width: 36%; font-size: 0.9rem; color: #334155; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.dtrack { position: relative; flex: 1; height: 10px; background: #e2e8f0; border-radius: 999px; }
.dfill { height: 100%; border-radius: 999px; }
.dfill.stable  { background: #0d9488; }
.dfill.drifted { background: #dc2626; }
.dmark { position: absolute; top: -4px; width: 2px; height: 18px; background: #dc2626; }
.dval { width: 46px; text-align: right; font-size: 0.9rem; font-weight: 700; color: #0f172a; }

/* =====================================================
   Pastel theme (overrides) + tidy form
   ===================================================== */
@keyframes glowRed   { 0%, 100% { box-shadow: 0 0 0 0 rgba(252, 165, 165, 0.65); } 50% { box-shadow: 0 0 0 12px rgba(252, 165, 165, 0); } }
@keyframes glowGreen { 0%, 100% { box-shadow: 0 0 0 0 rgba(110, 231, 183, 0.65); } 50% { box-shadow: 0 0 0 12px rgba(110, 231, 183, 0); } }

.block-container {
    background: rgba(255, 255, 255, 0.74) !important;
    border: 1px solid rgba(255, 255, 255, 0.95) !important;
    box-shadow: 0 16px 40px rgba(99, 102, 241, 0.18) !important;
}

/* header */
.hero {
    background: linear-gradient(120deg, #e0e7ff, #cffafe, #d1fae5, #e0e7ff) !important;
    background-size: 300% 300% !important;
    box-shadow: 0 6px 18px rgba(129, 140, 248, 0.22) !important;
    padding: 10px 18px !important;
}
.hero h1 { color: #312e81 !important; font-size: 1.5rem !important; }
.chip { border: 1px solid transparent; }
.chip-ok   { background: #ffffff !important; color: #047857 !important; border-color: #a7f3d0 !important; }
.chip-warn { background: #fffbeb !important; color: #92400e !important; border-color: #fde68a !important; }
.chip-bad  { background: #fff1f2 !important; color: #9f1239 !important; border-color: #fecdd3 !important; }
.chip-info { background: rgba(255, 255, 255, 0.75) !important; color: #4338ca !important; border-color: #c7d2fe !important; }

/* page buttons (radio circle hidden) */
.st-key-page label[data-baseweb="radio"] > div:first-child,
.st-key-page [role="radiogroup"] label > div:first-child { display: none !important; }
.st-key-page [role="radiogroup"] label {
    background: #ffffff !important;
    border: 1px solid #ddd6fe !important;
    padding: 5px 18px !important;
}
.st-key-page [role="radiogroup"] label p { color: #4338ca !important; font-size: 0.95rem !important; }
.st-key-page [role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(90deg, #c7d2fe, #a7f3d0) !important;
    border-color: transparent !important;
    box-shadow: 0 4px 12px rgba(129, 140, 248, 0.30) !important;
}
.st-key-page [role="radiogroup"] label:has(input:checked) p { color: #312e81 !important; }

/* form */
[data-testid="stForm"] {
    background: rgba(255, 255, 255, 0.92) !important;
    border: 1px solid #e0e7ff !important;
    border-top: 4px solid #c7d2fe !important;
    border-image: none !important;
    border-radius: 16px !important;
    box-shadow: 0 6px 18px rgba(129, 140, 248, 0.12) !important;
}
.group-title { color: #3730a3 !important; border-left-color: #a5b4fc !important; }
.group-sensors { border-left-color: #99f6e4 !important; }
.stApp label p, .stApp [data-testid="stWidgetLabel"] p {
    font-size: 0.82rem !important;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.stApp [data-testid="stRadio"] label p { font-size: 0.95rem !important; }
.stApp [data-baseweb="input"] { border: 1px solid #ddd6fe !important; }
.stApp [data-baseweb="select"] > div { border: 1px solid #ddd6fe !important; }
[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(90deg, #c7d2fe, #a7f3d0) !important;
    color: #312e81 !important;
    box-shadow: 0 6px 16px rgba(129, 140, 248, 0.28) !important;
}
[data-testid="stFormSubmitButton"] button p { color: #312e81 !important; }
[data-testid="stFormSubmitButton"] button:hover {
    background: linear-gradient(90deg, #c7d2fe, #a7f3d0) !important;
    filter: brightness(0.97);
}

/* result */
.result { padding: 14px 20px !important; }
.result.safe {
    background: linear-gradient(135deg, #d1fae5, #a7f3d0) !important;
    color: #065f46 !important;
}
.result.risk {
    background: linear-gradient(135deg, #fee2e2, #fed7aa) !important;
    color: #991b1b !important;
}
.result .headline { color: inherit !important; font-size: 1.4rem !important; }
.result .message  { color: #334155 !important; font-size: 0.95rem !important; margin-top: 2px; }
.result .note     { color: #475569 !important; opacity: 1 !important; font-size: 0.85rem !important; margin-top: 4px; }
.gauge { max-width: 210px !important; margin-top: 2px !important; }

.drivers { padding: 8px 14px !important; border-color: #e0e7ff !important; }
.drivers td { padding: 3px 0 !important; }
.drivers .track > div { background: linear-gradient(90deg, #a5b4fc, #99f6e4) !important; }

/* drift */
.drift-card { min-height: 128px !important; border-color: #e0e7ff !important; padding: 8px 14px 10px 14px !important; }
.pill.ok   { background: #dcfce7 !important; color: #166534 !important; }
.pill.bad  { background: #ffe4e6 !important; color: #9f1239 !important; }
.pill.info { background: #e0f2fe !important; color: #075985 !important; }
.progress > div { background: linear-gradient(90deg, #a5b4fc, #99f6e4) !important; }
.dfill.stable  { background: #5eead4 !important; }
.dfill.drifted { background: #fb7185 !important; }
.dmark { background: #f43f5e !important; }
.drow { margin: 4px 0 !important; }
.drift-stats b { font-size: 1.35rem !important; }

.kpi { border-color: #e0e7ff !important; }
.empty { border-color: #c7d2fe !important; background: rgba(255, 255, 255, 0.9) !important; }
.footer { background: rgba(255, 255, 255, 0.75) !important; color: #4338ca !important; }

/* keep the helper iframe (auto-fit script) out of the layout */
[data-testid="stElementContainer"]:has(iframe[height="0"]) {
    position: absolute; width: 1px; height: 1px; overflow: hidden; opacity: 0; margin: 0;
}

/* =====================================================
   Full-screen layout: the panel fills the whole window
   ===================================================== */
.block-container {
    max-width: 100% !important;
    width: calc(100% - 16px) !important;
    margin: 8px !important;
    padding: 12px 20px 12px 20px !important;
    border-radius: 18px !important;
    min-height: calc((100vh - 16px) / var(--fit-zoom, 1));
}
</style>
"""

CSS = CSS.replace("__BG__", background_css())
CSS = CSS.replace("__GEAR__", quote(GEAR_SVG, safe=""))

st.markdown(CSS, unsafe_allow_html=True)


def render(markup: str):
    """Render an HTML snippet (whitespace collapsed so Markdown never
    mistakes indented HTML for a code block)."""
    st.markdown(" ".join(markup.split()), unsafe_allow_html=True)


def section_header(icon, title, description, color, anchor):
    render(
        f"""
        <div id="{anchor}"></div>
        <div class="section">
            <div class="badge" style="background:{color};">{icon}</div>
            <div>
                <div class="title">{escape(title)}</div>
                <div class="desc">{escape(description)}</div>
            </div>
        </div>
        """
    )


def kpi_tile(label, value, color=INDIGO):
    return (
        f'<div class="kpi" style="border-top-color:{color};">'
        f'<div class="label">{escape(str(label))}</div>'
        f'<div class="value">{escape(str(value))}</div>'
        f"</div>"
    )


def kpi_row(items):
    columns = st.columns(len(items))
    for column, (label, value, color) in zip(columns, items):
        column.markdown(
            kpi_tile(label, value, color),
            unsafe_allow_html=True,
        )


# ============================================================
# SESSION STATE
# ============================================================

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []


# ============================================================
# LOAD MODEL BUNDLE
# ============================================================

@st.cache_resource
def load_model_bundle():

    model_path = MODEL_PATH

    if not model_path.exists():
        model_path = MODEL_PATH_ALT

    if not model_path.exists():
        return None, (
            "Champion model bundle not found. "
            "Expected models/champion_bundle.joblib"
        )

    try:
        bundle = joblib.load(model_path)

        if not isinstance(bundle, dict):
            return None, "Invalid champion bundle format."

        if bundle.get("model") is None:
            return None, "Champion bundle does not contain a model."

        return bundle, None

    except Exception as exc:
        return None, f"Unable to load champion model: {exc}"


bundle, bundle_error = load_model_bundle()


# ============================================================
# LOAD REFERENCE DATA
# ============================================================

@st.cache_data
def load_reference_data():

    for path in DATA_PATHS:

        if not path.exists():
            continue

        try:
            df = pd.read_csv(path)
            df = normalize_installation_year(df)

            required_columns = (
                ALL_NUMERIC_INPUT_COLUMNS + CATEGORICAL_COLUMNS
            )

            missing = [
                column
                for column in required_columns
                if column not in df.columns
            ]

            if missing:
                continue

            return df, path.name

        except Exception:
            continue

    return None, None


reference_df, reference_name = load_reference_data()


# ============================================================
# RAW-VALUE INPUT SUPPORT
# ============================================================
# The model is trained on standardized values: z = (raw - mean) / std.
# models/scaler_stats.json stores each column's mean and std (create it with
# `python -m src.recover_scaler_stats`). With it, users type real readings
# (degrees C, mm/s, %, ...) and the app converts them. Without it, the app
# falls back to the old standardized-value inputs.

@st.cache_resource
def get_scaler_stats():
    return load_scaler_stats()


scaler_stats = get_scaler_stats()
RAW_MODE = scaler_stats is not None and all(
    feature in scaler_stats for feature in ALL_NUMERIC_INPUT_COLUMNS
)

# feature -> (label shown to the user, step, whole number only?)
FEATURE_INFO = {
    "num__Installation_Year": ("Installation year", 1, True),
    "num__Operational_Hours": ("Operational hours (h)", 10.0, False),
    "num__Temperature_C": ("Temperature (°C)", 0.5, False),
    "num__Vibration_mms": ("Vibration (mm/s)", 0.1, False),
    "num__Sound_dB": ("Sound level (dB)", 0.5, False),
    "num__Oil_Level_pct": ("Oil level (%)", 1.0, False),
    "num__Coolant_Level_pct": ("Coolant level (%)", 1.0, False),
    "num__Power_Consumption_kW": ("Power consumption (kW)", 0.5, False),
    "num__Last_Maintenance_Days_Ago": ("Days since last maintenance", 1, True),
    "num__Maintenance_History_Count": ("Past maintenance events", 1, True),
    "num__Failure_History_Count": ("Past failures", 1, True),
    "num__Error_Codes_Last_30_Days": ("Error codes (last 30 days)", 1, True),
    "num__AI_Override_Events": ("AI override events", 1, True),
}


def _raw_reference_range(feature):
    """(median, min, max) of a feature in REAL units, from the training data."""
    if reference_df is not None and feature in reference_df.columns:
        z = pd.to_numeric(reference_df[feature], errors="coerce").dropna()
        if not z.empty:
            return tuple(
                standardized_to_raw(value, feature, scaler_stats)
                for value in (z.median(), z.min(), z.max())
            )
    mean = float(scaler_stats[feature]["mean"])
    return mean, mean, mean


RAW_RANGES = (
    {feature: _raw_reference_range(feature) for feature in ALL_NUMERIC_INPUT_COLUMNS}
    if RAW_MODE
    else {}
)


# ============================================================
# GET REFERENCE MEDIAN
# ============================================================

def get_reference_median(feature):

    if reference_df is None:
        return 0.0

    if feature not in reference_df.columns:
        return 0.0

    values = pd.to_numeric(
        reference_df[feature],
        errors="coerce",
    ).dropna()

    if values.empty:
        return 0.0

    median_value = float(values.median())

    if not np.isfinite(median_value):
        return 0.0

    return median_value


# ============================================================
# VALIDATE INPUT DATA
# ============================================================

def validate_input_data(input_df):

    missing = [
        column
        for column in ALL_INPUT_COLUMNS
        if column not in input_df.columns
    ]

    if missing:
        raise ValueError(f"Missing input columns: {missing}")

    for column in ALL_NUMERIC_INPUT_COLUMNS:
        input_df[column] = pd.to_numeric(
            input_df[column],
            errors="coerce",
        )

    invalid_numeric = [
        column
        for column in ALL_NUMERIC_INPUT_COLUMNS
        if input_df[column].isna().any()
    ]

    if invalid_numeric:
        raise ValueError(
            "Invalid or missing numeric input values: "
            f"{invalid_numeric}"
        )

    for column in CATEGORICAL_COLUMNS:

        input_df[column] = pd.to_numeric(
            input_df[column],
            errors="coerce",
        )

        if input_df[column].isna().any():
            raise ValueError(f"Invalid categorical input: {column}")

        if not input_df[column].isin([0, 1]).all():
            raise ValueError(f"{column} must contain only 0 or 1.")

    return input_df


# ============================================================
# PREDICTION FUNCTION
# ============================================================

def run_prediction(bundle, input_df):

    if bundle is None:
        raise ValueError("Champion model bundle is unavailable.")

    model = bundle.get("model")

    if model is None:
        raise ValueError("Model is missing from the bundle.")

    input_df = normalize_installation_year(input_df)
    input_df = validate_input_data(input_df.copy())

    # Recreate training-time engineered features.
    engineered_df = add_engineered_features(input_df)

    missing_features = [
        feature
        for feature in SELECTED_FEATURES
        if feature not in engineered_df.columns
    ]

    if missing_features:
        raise ValueError(
            "Required model features are missing: "
            f"{missing_features}"
        )

    X = engineered_df[SELECTED_FEATURES].copy()

    expected_features = getattr(model, "n_features_in_", None)

    if (
        expected_features is not None
        and expected_features != X.shape[1]
    ):
        raise ValueError(
            "Model feature count mismatch. "
            f"Model expects {expected_features} features, "
            f"but the app provides {X.shape[1]}."
        )

    model_feature_names = getattr(model, "feature_names_in_", None)

    if model_feature_names is not None:
        if list(model_feature_names) != list(X.columns):
            raise ValueError(
                "Feature names or order do not match the "
                "features used during model training."
            )

    if hasattr(model, "predict_proba"):
        score = float(model.predict_proba(X)[0, 1])
        score_kind = "Probability"

    elif hasattr(model, "decision_function"):
        score = float(model.decision_function(X)[0])
        score_kind = "Decision score"

    else:
        raise ValueError(
            "Champion model does not support "
            "predict_proba or decision_function."
        )

    threshold = float(bundle.get("threshold", 0.5))
    prediction = int(score >= threshold)

    return prediction, score, score_kind, engineered_df


# ============================================================
# SAVE PREDICTION HISTORY
# ============================================================

def save_prediction(input_df, prediction, score, threshold, raw_values=None):
    """Append one prediction to the CSV log.

    The whole log is rewritten through a temporary file, so a changed column
    set can never misalign old rows and a crash cannot leave a half-written
    file. Real-unit readings are stored too (columns starting with raw__).
    """

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    record = input_df.iloc[0].to_dict()

    if raw_values:
        for feature in ALL_NUMERIC_INPUT_COLUMNS:
            if feature in raw_values:
                name = feature.replace("num__", "")
                record[f"{RAW_PREFIX}{name}"] = raw_values[feature]

    record.update({
        "Timestamp": datetime.now().isoformat(timespec="seconds"),
        "Prediction": prediction,
        "Model_Score": score,
        "Threshold": threshold,
    })

    new_row = pd.DataFrame([record])

    try:
        if PREDICTION_LOG.exists():
            existing = pd.read_csv(PREDICTION_LOG)
            combined = pd.concat(
                [existing, new_row], ignore_index=True, sort=False
            )
        else:
            combined = new_row

        temp_path = PREDICTION_LOG.with_suffix(".csv.tmp")
        combined.to_csv(temp_path, index=False)
        os.replace(temp_path, PREDICTION_LOG)

    except Exception:
        # Last resort: plain append so the prediction is never lost.
        new_row.to_csv(
            PREDICTION_LOG,
            mode="a",
            header=not PREDICTION_LOG.exists(),
            index=False,
        )

    st.session_state.prediction_history.append(record)


# ============================================================
# HEADER BAR + PAGE NAVIGATION
# ============================================================

header_chips = [
    (
        '<span class="chip chip-ok">✅ Model ready</span>'
        if bundle is not None
        else '<span class="chip chip-bad">⛔ Model not loaded</span>'
    ),
    (
        '<span class="chip chip-ok">✅ Reference data ready</span>'
        if reference_df is not None
        else '<span class="chip chip-warn">⚠️ Reference data missing</span>'
    ),
]

if RAW_MODE:
    header_chips.append(
        '<span class="chip chip-ok">✅ Real readings</span>'
    )
else:
    header_chips.append(
        '<span class="chip chip-warn" title="models/scaler_stats.json was not '
        'found, so fields expect standardized values.">⚠️ Standardized inputs</span>'
    )

if TRACKING_AVAILABLE:
    if mlflow_installed():
        header_chips.append('<span class="chip chip-info">📊 MLflow tracking</span>')
    else:
        header_chips.append(
            '<span class="chip chip-warn" title="pip install mlflow">'
            "📊 MLflow not installed</span>"
        )

if bundle is not None:
    header_model_name = bundle.get("model_name", type(bundle["model"]).__name__)
    header_threshold = float(bundle.get("threshold", 0.5))
    header_chips.append(
        f'<span class="chip chip-info">{escape(str(header_model_name))}</span>'
    )
    header_chips.append(
        f'<span class="chip chip-info">Threshold {header_threshold:.4f}</span>'
    )

render(
    f"""
    <div class="hero">
        <div>
            <h1>⚙️ Machinery Failure Prediction</h1>
        </div>
        <div class="hero-chips">{''.join(header_chips)}</div>
    </div>
    """
)

PAGES = ["🔮 Predict & drift", "📋 Monitoring details", "🧠 About the model"]

page = st.radio(
    "Page",
    PAGES,
    horizontal=True,
    label_visibility="collapsed",
    key="page",
)

SHORT_LABELS = {
    "num__Installation_Year": "Install year",
    "num__Operational_Hours": "Op. hours (h)",
    "num__Temperature_C": "Temp (°C)",
    "num__Vibration_mms": "Vibration mm/s",
    "num__Sound_dB": "Sound (dB)",
    "num__Oil_Level_pct": "Oil level (%)",
    "num__Coolant_Level_pct": "Coolant (%)",
    "num__Power_Consumption_kW": "Power (kW)",
    "num__Last_Maintenance_Days_Ago": "Days since maint.",
    "num__Maintenance_History_Count": "Maint. events",
    "num__Failure_History_Count": "Past failures",
    "num__Error_Codes_Last_30_Days": "Errors (30 d)",
    "num__AI_Override_Events": "AI overrides",
}

ICONS = {
    "num__Installation_Year": "📅",
    "num__Operational_Hours": "⏱️",
    "num__Temperature_C": "🌡️",
    "num__Vibration_mms": "📳",
    "num__Sound_dB": "🔊",
    "num__Oil_Level_pct": "🛢️",
    "num__Coolant_Level_pct": "💧",
    "num__Power_Consumption_kW": "⚡",
    "num__Last_Maintenance_Days_Ago": "🛠️",
    "num__Maintenance_History_Count": "📋",
    "num__Failure_History_Count": "⚠️",
    "num__Error_Codes_Last_30_Days": "🚨",
    "num__AI_Override_Events": "🤖",
}

ENGINEERED_NAMES = [
    "Sensor_Stress_Score",
    "Resource_Depletion_Score",
    "Operational_Stress_Score",
    "Error_Activity_Score",
    "Maintenance_Risk_Score",
]

def risk_gauge_html(score, score_kind, threshold):
    """Semicircle gauge drawn as inline SVG (white on the coloured result card)."""
    if score_kind == "Probability":
        value = min(max(score, 0.0), 1.0)
        mark = min(max(threshold, 0.0), 1.0)
        big = f"{value:.0%}"
        caption = f"failure probability (alert line {mark:.0%})"
    else:
        value = float(1.0 / (1.0 + np.exp(-3.0 * (score - threshold))))
        mark = 0.5
        big = f"{value * 100:.0f}"
        caption = "risk index (0 to 100)"

    cx, cy, radius = 130, 118, 96

    def point(fraction, r):
        angle = np.pi * (1.0 - fraction)
        return cx + r * np.cos(angle), cy - r * np.sin(angle)

    x0, y0 = point(0.0, radius)
    x1, y1 = point(1.0, radius)
    vx, vy = point(value, radius)
    t0x, t0y = point(mark, radius - 15)
    t1x, t1y = point(mark, radius + 15)

    return (
        '<svg class="gauge" viewBox="0 0 260 150">'
        f'<path d="M{x0:.1f} {y0:.1f} A{radius} {radius} 0 0 1 {x1:.1f} {y1:.1f}" '
        'stroke="rgba(15,23,42,0.10)" stroke-width="16" fill="none" stroke-linecap="round"/>'
        f'<path d="M{x0:.1f} {y0:.1f} A{radius} {radius} 0 0 1 {vx:.1f} {vy:.1f}" '
        'stroke="currentColor" stroke-width="16" fill="none" stroke-linecap="round"/>'
        f'<line x1="{t0x:.1f}" y1="{t0y:.1f}" x2="{t1x:.1f}" y2="{t1y:.1f}" '
        'stroke="#475569" stroke-width="4" stroke-linecap="round"/>'
        f'<text class="gauge-big" x="130" y="106" text-anchor="middle" font-size="36" '
        f'font-weight="700" fill="currentColor">{big}</text>'
        f'<text x="130" y="130" text-anchor="middle" font-size="11.5" fill="#475569">'
        f'{escape(caption)}</text>'
        "</svg>"
    )


def load_current_history():
    """Predictions logged so far (CSV log, or this session if the CSV is unreadable)."""
    if PREDICTION_LOG.exists():
        try:
            return pd.read_csv(PREDICTION_LOG)
        except Exception:
            pass
    return pd.DataFrame(st.session_state.prediction_history)


def compute_drift(current_df):
    """Compare logged inputs with the training data, feature by feature."""
    drift_results = []

    if reference_df is None or current_df.empty:
        return drift_results, pd.DataFrame(drift_results)

    for feature in SOURCE_COLUMNS:

        if feature not in current_df.columns or feature not in reference_df.columns:
            continue

        reference_values = pd.to_numeric(
            reference_df[feature], errors="coerce"
        ).dropna()

        current_values = pd.to_numeric(
            current_df[feature], errors="coerce"
        ).dropna()

        if len(reference_values) < 2 or len(current_values) < MIN_DRIFT_SAMPLES:
            continue

        reference_mean = float(reference_values.mean())
        current_mean = float(current_values.mean())
        reference_std = float(reference_values.std())

        if reference_std == 0 or not np.isfinite(reference_std):
            drift_score = 0.0
        else:
            drift_score = abs(current_mean - reference_mean) / reference_std

        drift_results.append({
            "Feature": feature.replace("num__", "").replace("_", " "),
            "Reference Mean": reference_mean,
            "Current Mean": current_mean,
            "Standardized Mean Difference": drift_score,
            "Drift Flag": drift_score > DRIFT_THRESHOLD,
        })

    return drift_results, pd.DataFrame(drift_results)


def render_drift_strip():
    """Compact data-drift panel shown under the prediction form (same screen)."""

    if reference_df is None:
        render(
            """
            <div class="banner warn">
                ⚠️ Reference data was not found, so data drift is unavailable.
            </div>
            """
        )
        return

    current_df = load_current_history()
    recorded = len(current_df)
    drift_results, drift_df = compute_drift(current_df)

    col_summary, col_features = st.columns([4, 6], gap="medium")

    # ---------- Summary card ----------
    with col_summary:

        if drift_results:

            drifted = int(drift_df["Drift Flag"].sum())
            total = len(drift_df)
            share = drifted / total if total else 0.0

            if share >= DRIFT_SHARE_ALERT:
                pill_class, pill_text = "bad", "⚠️ Drift warning"
                note = (
                    "Many readings differ noticeably from the training data. "
                    "Treat predictions with care."
                )
            else:
                pill_class, pill_text = "ok", "✅ Stable"
                note = "Recent inputs look similar to the training data."

            stats = (
                f"<div><b>{recorded:,}</b><span>Predictions</span></div>"
                f"<div><b>{drifted}</b><span>Drifted features</span></div>"
                f"<div><b>{share:.0%}</b><span>Drift share</span></div>"
            )
            progress = ""

        else:

            pill_class, pill_text = "info", "⏳ Collecting data"
            remaining = max(MIN_DRIFT_SAMPLES - recorded, 0)
            note = (
                f"Make {remaining} more prediction"
                f"{'s' if remaining != 1 else ''} to start the drift check."
            )
            stats = (
                f"<div><b>{recorded}/{MIN_DRIFT_SAMPLES}</b>"
                "<span>Predictions needed</span></div>"
            )
            fill = min(recorded / MIN_DRIFT_SAMPLES, 1.0) * 100
            progress = (
                f'<div class="progress"><div style="width:{fill:.0f}%;"></div></div>'
            )

        render(
            f"""
            <div class="drift-card">
                <div class="drift-head">
                    <span class="drift-title">📈 Data drift</span>
                    <span class="pill {pill_class}">{pill_text}</span>
                </div>
                <div class="drift-stats">{stats}</div>
                {progress}
                <div class="drift-note">{note}</div>
            </div>
            """
        )

    # ---------- Top drifting features ----------
    with col_features:

        if drift_results:

            top = drift_df.sort_values(
                "Standardized Mean Difference", ascending=False
            ).head(4)

            scale = max(
                float(top["Standardized Mean Difference"].max()),
                DRIFT_THRESHOLD * 1.6,
            )
            mark = DRIFT_THRESHOLD / scale * 100

            rows = ""
            for _, row in top.iterrows():
                value = float(row["Standardized Mean Difference"])
                width = min(value / scale, 1.0) * 100
                css = "drifted" if row["Drift Flag"] else "stable"
                rows += (
                    '<div class="drow">'
                    f'<span class="dname">{escape(str(row["Feature"]))}</span>'
                    '<div class="dtrack">'
                    f'<div class="dfill {css}" style="width:{width:.0f}%;"></div>'
                    f'<div class="dmark" style="left:{mark:.0f}%;"></div>'
                    "</div>"
                    f'<span class="dval">{value:.2f}</span>'
                    "</div>"
                )

            body = rows
            title = (
                "Top drifting features "
                f"(red line = limit {DRIFT_THRESHOLD:g})"
            )

        else:
            body = (
                '<div class="drift-note">Once enough predictions are recorded, '
                "the four readings that differ most from the training data "
                "appear here.</div>"
            )
            title = "Top drifting features"

        render(
            f"""
            <div class="drift-card">
                <div class="drift-head">
                    <span class="drift-title">🔎 {escape(title)}</span>
                </div>
                {body}
            </div>
            """
        )


CHART_HEIGHT = 250
TABLE_HEIGHT = 250
BOX_HEIGHT = 380


# ============================================================
# PAGE 1: PREDICTION
# ============================================================

if page == PAGES[0]:

    left, right = st.columns([3, 2], gap="medium")

    # ---------- Left: form ----------
    with left:

        if not RAW_MODE and SCALING_AVAILABLE:

            with st.container(border=True):

                st.markdown("**Want to enter real readings (°C, mm/s, %)?**")
                st.caption(
                    "Upload your raw dataset (CSV with real values such as "
                    "Temperature_C). The app learns the scale once and "
                    "remembers it."
                )

                raw_file = st.file_uploader(
                    "Raw data CSV",
                    type="csv",
                    key="raw_upload",
                    label_visibility="collapsed",
                )

                if raw_file is not None:
                    try:
                        uploaded_df = pd.read_csv(raw_file)
                        new_stats, _ = stats_from_frames(uploaded_df, reference_df)
                        missing_cols = [
                            feature.replace("num__", "")
                            for feature in ALL_NUMERIC_INPUT_COLUMNS
                            if feature not in new_stats
                        ]

                        if missing_cols:
                            render(
                                '<div class="banner warn">⚠️ These columns are '
                                "missing in the file: "
                                f"{escape(', '.join(missing_cols))}</div>"
                            )
                        else:
                            save_scaler_stats(new_stats)
                            get_scaler_stats.clear()
                            st.rerun()

                    except Exception as exc:
                        render(
                            '<div class="banner bad">⛔ Could not use that '
                            f"file: {escape(str(exc))}</div>"
                        )

        if reference_df is None:
            render(
                """
                <div class="banner warn">
                    ⚠️ Reference data could not be loaded, so every field
                    starts at zero.
                </div>
                """
            )

        if bundle is None:

            render(
                f'<div class="banner bad">⛔ {escape(str(bundle_error))}</div>'
            )

        else:

            with st.form("prediction_form"):

                render('<div class="group-title">🏭 Machine setup</div>')

                setup_col1, setup_col2 = st.columns(2)

                input_values = {}

                with setup_col1:
                    machine_type = st.selectbox(
                        "Machine type",
                        ALL_MACHINE_TYPES + ["Other"],
                        format_func=lambda name: (
                            "Other (not listed)"
                            if name == "Other"
                            else name.replace("_", " ")
                        ),
                        help=(
                            "The model tracks CNC Mill, Carton Former, Robot Arm, "
                            "Forklift Electric and Laser Cutter individually. Every "
                            "other type is scored as a general machine, because "
                            "failure rates barely differ between machine types."
                        ),
                    )

                with setup_col2:
                    ai_supervision = st.radio(
                        "AI supervision",
                        ["True", "False"],
                        format_func=lambda value: (
                            "Yes, supervised" if value == "True" else "No"
                        ),
                        horizontal=True,
                    )

                render(
                    '<div class="group-title group-sensors">'
                    "📡 Sensor readings</div>"
                )

                sensor_columns = st.columns(5)

                numeric_input_columns = (
                    SOURCE_COLUMNS + [INSTALLATION_YEAR_COLUMN]
                )

                for index, feature in enumerate(numeric_input_columns):

                    with sensor_columns[index % 5]:

                        if RAW_MODE:
                            label, step, is_integer = FEATURE_INFO.get(
                                feature,
                                (
                                    feature.replace("num__", "").replace("_", " "),
                                    1.0,
                                    False,
                                ),
                            )
                            median_raw, min_raw, max_raw = RAW_RANGES[feature]
                            full_label = label
                            label = SHORT_LABELS.get(feature, label)
                            range_hint = (
                                f"Range seen in training data: "
                                f"{min_raw:,.2f} to {max_raw:,.2f}"
                                if max_raw > min_raw
                                else "Enter the real reading."
                            )

                            if is_integer:
                                input_values[feature] = st.number_input(
                                    label,
                                    value=int(round(median_raw)),
                                    step=1,
                                    format="%d",
                                    key=f"raw_input_{feature}",
                                    help=f"{full_label}. {range_hint}",
                                )
                            else:
                                input_values[feature] = st.number_input(
                                    label,
                                    value=float(median_raw),
                                    step=float(step),
                                    format="%.2f",
                                    key=f"raw_input_{feature}",
                                    help=f"{full_label}. {range_hint}",
                                )

                        else:
                            default_value = get_reference_median(feature)

                            input_values[feature] = st.number_input(
                                SHORT_LABELS.get(
                                    feature,
                                    feature.replace("num__", "").replace("_", " "),
                                ),
                                value=float(default_value),
                                format="%.5f",
                                key=f"input_{feature}",
                                help=(
                                    "Use the standardized value from "
                                    "your training dataset."
                                ),
                            )

                # Machine type one-hot encoding
                for feature in MACHINE_TYPE_COLUMNS:
                    input_values[feature] = int(
                        machine_type != "Other"
                        and feature == f"cat__Machine_Type_{machine_type}"
                    )

                # AI supervision one-hot encoding
                input_values[AI_SUPERVISION_COLUMN] = int(
                    ai_supervision == "True"
                )

                submitted = st.form_submit_button(
                    "🔮 Predict machinery failure",
                    use_container_width=True,
                )

            if submitted:

                try:

                    out_of_range = []

                    if RAW_MODE:
                        # Flag readings outside anything the model has seen.
                        for feature in numeric_input_columns:
                            _, low, high = RAW_RANGES[feature]
                            if high > low and not (
                                low <= input_values[feature] <= high
                            ):
                                out_of_range.append(
                                    FEATURE_INFO.get(
                                        feature,
                                        (feature.replace("num__", "").replace("_", " "),),
                                    )[0]
                                )

                        # Real readings -> the standardized scale the model expects.
                        model_inputs = raw_to_standardized(
                            input_values, scaler_stats
                        )
                    else:
                        model_inputs = input_values

                    input_df = pd.DataFrame([model_inputs])

                    prediction, score, score_kind, engineered_df = run_prediction(
                        bundle,
                        input_df,
                    )

                    threshold = float(bundle.get("threshold", 0.5))

                    save_prediction(
                        input_df,
                        prediction,
                        score,
                        threshold,
                        raw_values=input_values if RAW_MODE else None,
                    )

                    # ---------- MLflow tracking ----------
                    drivers_now = {
                        name: float(engineered_df[name].iloc[0])
                        for name in ENGINEERED_NAMES
                        if name in engineered_df.columns
                    }

                    drift_now, drift_now_df = compute_drift(load_current_history())
                    tracking_metrics = {
                        "model_score": score,
                        "prediction": prediction,
                        "threshold": threshold,
                        "predictions_recorded": len(load_current_history()),
                    }
                    for name, value in drivers_now.items():
                        tracking_metrics[f"driver_{name}"] = value
                    if drift_now:
                        tracking_metrics["drift_share"] = float(
                            drift_now_df["Drift Flag"].mean()
                        )
                        tracking_metrics["drifted_features"] = float(
                            drift_now_df["Drift Flag"].sum()
                        )
                        tracking_metrics["features_monitored"] = float(len(drift_now_df))
                        for _, drift_row in drift_now_df.iterrows():
                            feature_key = str(drift_row["Feature"]).replace(" ", "_")
                            tracking_metrics[f"drift_{feature_key}"] = float(
                                drift_row["Standardized Mean Difference"]
                            )

                    tracking_params = {
                        "machine_type": machine_type,
                        "ai_supervision": ai_supervision,
                        "input_mode": "real_readings" if RAW_MODE else "standardized",
                        "model_name": header_model_name,
                        "threshold_method": bundle.get("threshold_method", "n/a"),
                    }
                    for feature in numeric_input_columns:
                        tracking_params["in_" + feature.replace("num__", "")] = (
                            input_values[feature]
                        )

                    mlflow_info = log_prediction_run(
                        params=tracking_params,
                        metrics=tracking_metrics,
                        tags={
                            "source": "streamlit_app",
                            "score_kind": score_kind,
                            "prediction_label": (
                                "failure_risk" if prediction == 1 else "no_failure"
                            ),
                        },
                    )

                    st.session_state.last_result = {
                        "prediction": prediction,
                        "score": score,
                        "score_kind": score_kind,
                        "threshold": threshold,
                        "out_of_range": out_of_range,
                        "mlflow": mlflow_info,
                        "drivers": {
                            name: float(engineered_df[name].iloc[0])
                            for name in ENGINEERED_NAMES
                            if name in engineered_df.columns
                        },
                    }

                except Exception as exc:

                    st.session_state.last_result = {"error": str(exc)}

    # ---------- Right: result ----------
    with right:

        result = st.session_state.get("last_result")

        if result is None:

            render(
                """
                <div class="empty">
                    <svg class="gear" viewBox="0 0 200 200"><g fill="none">
                    <circle cx="100" cy="100" r="84" stroke="#818cf8" stroke-width="20" stroke-dasharray="17.6 13.2"/>
                    <circle cx="100" cy="100" r="70" stroke="#c7d2fe" stroke-width="5"/>
                    <circle cx="100" cy="100" r="26" stroke="#14b8a6" stroke-width="7"/>
                    </g></svg>
                    Fill in the readings and press<br>
                    <b>Predict machinery failure</b>.<br>
                    The result will appear here.
                </div>
                """
            )

        elif "error" in result:

            render(
                f'<div class="banner bad">⛔ Prediction failed: '
                f"{escape(result['error'])}</div>"
            )

        else:

            prediction = result["prediction"]
            score = result["score"]
            score_kind = result["score_kind"]
            threshold = result["threshold"]

            if result["out_of_range"]:
                render(
                    '<div class="banner warn">⚠️ Outside the range seen in '
                    "training data (result may be unreliable): "
                    f"{escape(', '.join(result['out_of_range']))}</div>"
                )

            if prediction == 1:
                css_class = "risk"
                headline = "⚠️ Failure risk detected"
                message = (
                    "The model expects a failure within the next 7 days. "
                    "Schedule an inspection."
                )
            else:
                css_class = "safe"
                headline = "✅ No failure risk detected"
                message = (
                    "The model does not see a failure coming in the "
                    "next 7 days."
                )

            meter_html = risk_gauge_html(score, score_kind, threshold)
            note_html = (
                f'<div class="note">Model score {score:.4f} · '
                f"alert threshold {threshold:.4f}</div>"
            )

            if score_kind != "Probability":
                note_html += (
                    '<div class="note">Linear SVM scores are not probabilities, '
                    "so the gauge shows a risk index.</div>"
                )

            tracking = result.get("mlflow")
            if tracking:
                if tracking.get("run_id"):
                    note_html += (
                        '<div class="note">📊 Logged to MLflow · run '
                        f"{escape(tracking['run_id'][:8])}</div>"
                    )
                elif tracking.get("error"):
                    note_html += (
                        '<div class="note">📊 MLflow not logged: '
                        f"{escape(str(tracking['error'])[:80])}</div>"
                    )

            render(
                f"""
                <div class="result {css_class}">
                    <div class="headline">{headline}</div>
                    <div class="message">{message}</div>
                    {meter_html}
                    {note_html}
                </div>
                """
            )

            if result["drivers"]:
                top = max(abs(v) for v in result["drivers"].values()) or 1.0
                rows = "".join(
                    f"<tr><td>{escape(name.replace('_', ' '))}</td>"
                    f'<td class="bar"><div class="track"><div style="width:'
                    f'{min(abs(value) / top, 1.0) * 100:.0f}%;"></div></div></td>'
                    f'<td class="num">{value:.3f}</td></tr>'
                    for name, value in result["drivers"].items()
                )
                render(
                    '<div class="drivers">'
                    '<div class="drivers-title">📊 What drove this result</div>'
                    f"<table>{rows}</table></div>"
                )


    # ---------- Data drift, on the same screen ----------
    render_drift_strip()


# ============================================================
# PAGE 2: MONITORING
# ============================================================

elif page == PAGES[1]:

    if reference_df is None:

        render(
            """
            <div class="banner warn">
                ⚠️ Reference data was not found or is missing required columns,
                so monitoring is unavailable.
            </div>
            """
        )

    else:

        current_df = load_current_history()

        if current_df.empty:

            render(
                """
                <div class="empty">
                    📭 No predictions yet.<br>
                    Run a prediction on the Predict & drift page and monitoring
                    will appear here.
                </div>
                """
            )

        else:

            drift_results, drift_df = compute_drift(current_df)

            # ---------- Summary tiles + status ----------
            if drift_results:

                drifted_count = int(drift_df["Drift Flag"].sum())
                total_features = len(drift_df)
                drift_share = (
                    drifted_count / total_features if total_features else 0
                )

                kpi_row([
                    ("Predictions recorded", f"{len(current_df):,}", AMBER),
                    ("Features monitored", total_features, SKY),
                    (
                        "Drifted features",
                        drifted_count,
                        RED if drifted_count else GREEN,
                    ),
                    (
                        "Drift share",
                        f"{drift_share:.1%}",
                        RED if drift_share >= DRIFT_SHARE_ALERT else GREEN,
                    ),
                ])

                if drift_share >= DRIFT_SHARE_ALERT:
                    render(
                        """
                        <div class="banner bad">
                            ⚠️ Drift warning: at least 30% of monitored
                            features differ noticeably from the training data.
                        </div>
                        """
                    )
                else:
                    render(
                        """
                        <div class="banner ok">
                            ✅ No drift warning. Recent inputs look similar
                            to the training data.
                        </div>
                        """
                    )

            else:

                kpi_row([
                    ("Reference dataset", reference_name, INDIGO),
                    ("Reference rows", f"{len(reference_df):,}", TEAL),
                    ("Predictions recorded", f"{len(current_df):,}", AMBER),
                ])

                render(
                    f"""
                    <div class="banner info">
                        ℹ️ Drift needs at least {MIN_DRIFT_SAMPLES} predictions
                        to be meaningful. Recorded so far: {len(current_df)}.
                    </div>
                    """
                )

            # ---------- Chart + tables ----------
            col_chart, col_tables = st.columns([2, 3], gap="medium")

            with col_chart:

                with st.container(border=True):

                    st.markdown("#### Prediction distribution")

                    if "Prediction" in current_df.columns:

                        counts = current_df["Prediction"].value_counts()

                        chart_df = pd.DataFrame({
                            "Prediction": ["No failure", "Failure risk"],
                            "Count": [
                                int(counts.get(0, 0)),
                                int(counts.get(1, 0)),
                            ],
                        })

                        st.bar_chart(
                            chart_df.set_index("Prediction"),
                            color=INDIGO,
                            height=CHART_HEIGHT,
                        )

                    else:
                        st.caption("No prediction column in the history yet.")

            with col_tables:

                with st.container(border=True):

                    tab_drift, tab_history, tab_mlflow = st.tabs(
                        ["Feature drift", "Recent history (last 20)", "MLflow runs"]
                    )

                    with tab_drift:

                        if drift_results:

                            shown_df = drift_df.copy()
                            shown_df["Status"] = shown_df["Drift Flag"].map(
                                {True: "🔴 Drifted", False: "🟢 Stable"}
                            )

                            st.dataframe(
                                shown_df.drop(columns=["Drift Flag"]),
                                use_container_width=True,
                                hide_index=True,
                                height=TABLE_HEIGHT,
                            )

                        else:
                            st.caption(
                                f"Drift appears here once at least "
                                f"{MIN_DRIFT_SAMPLES} predictions are recorded."
                            )

                    with tab_history:

                        history_view = current_df.tail(20).iloc[::-1]
                        raw_columns = [
                            column
                            for column in current_df.columns
                            if column.startswith(RAW_PREFIX)
                        ]

                        if raw_columns:
                            keep = (
                                ["Timestamp"]
                                + raw_columns
                                + ["Prediction", "Model_Score"]
                            )
                            keep = [c for c in keep if c in current_df.columns]
                            history_view = history_view[keep].rename(
                                columns=lambda c: c.replace(RAW_PREFIX, "").replace("_", " ")
                            )

                        st.dataframe(
                            history_view,
                            use_container_width=True,
                            hide_index=True,
                            height=TABLE_HEIGHT - 50,
                        )

                        st.download_button(
                            "⬇️ Download full history (CSV)",
                            current_df.to_csv(index=False).encode("utf-8"),
                            file_name="prediction_history.csv",
                            mime="text/csv",
                        )

                    with tab_mlflow:

                        runs_table = recent_runs(20)

                        if runs_table is None:
                            st.caption(
                                "MLflow is not available. Install it with "
                                "`pip install mlflow` and make a prediction."
                            )
                        elif runs_table.empty:
                            st.caption("No MLflow runs yet. Make a prediction first.")
                        else:
                            st.dataframe(
                                runs_table,
                                use_container_width=True,
                                hide_index=True,
                                height=TABLE_HEIGHT - 50,
                            )

                        st.caption(
                            "Open the MLflow UI from the project folder: "
                            f"`{ui_command()}`"
                        )


# ============================================================
# PAGE 3: ABOUT THE MODEL
# ============================================================

else:

    if bundle is None:

        render(f'<div class="banner bad">⛔ {escape(str(bundle_error))}</div>')

    else:

        model_name = bundle.get("model_name", type(bundle["model"]).__name__)
        threshold = bundle.get("threshold", 0.5)
        score_method = bundle.get("score_method", "Not available")
        threshold_method = bundle.get("threshold_method", "Not available")

        kpi_row([
            ("Champion model", model_name, INDIGO),
            ("Decision threshold", f"{float(threshold):.4f}", TEAL),
            ("Scoring method", score_method, AMBER),
            (
                "Reference rows",
                f"{len(reference_df):,}" if reference_df is not None else "n/a",
                PINK,
            ),
        ])

        col_config, col_features, col_reports = st.columns(3, gap="medium")

        with col_config:

            with st.container(border=True, height=BOX_HEIGHT):

                st.markdown("#### ⚙️ Model configuration")

                st.json({
                    "Model Name": model_name,
                    "Model Class": type(bundle["model"]).__name__,
                    "Threshold": threshold,
                    "Threshold Method": threshold_method,
                    "Score Method": score_method,
                    "Target": bundle.get("target_name", TARGET),
                    "Feature Count": len(SELECTED_FEATURES),
                })

        with col_features:

            with st.container(border=True, height=BOX_HEIGHT):

                st.markdown(
                    f"#### 🧩 Features used ({len(SELECTED_FEATURES)})"
                )

                palette = [
                    ("#e0e7ff", "#3730a3"),
                    ("#ccfbf1", "#115e59"),
                    ("#fef3c7", "#92400e"),
                    ("#fce7f3", "#9d174d"),
                    ("#e0f2fe", "#075985"),
                ]

                chips = "".join(
                    f'<span class="feat" style="background:{palette[i % 5][0]};'
                    f'color:{palette[i % 5][1]};">{escape(str(name))}</span>'
                    for i, name in enumerate(SELECTED_FEATURES)
                )

                render(chips)

        with col_reports:

            with st.container(border=True, height=BOX_HEIGHT):

                st.markdown("#### 📑 Evaluation reports")

                report_files = [
                    REPORT_DIR / "model_selection.json",
                    REPORT_DIR / "model_comparison.csv",
                    REPORT_DIR / "threshold_tuning.json",
                ]

                for report in report_files:

                    if not report.exists():
                        render(
                            f'<div class="banner info">Not available: '
                            f"{escape(report.name)}</div>"
                        )
                        continue

                    try:
                        if report.suffix == ".json":
                            with open(report, "r", encoding="utf-8") as file:
                                report_data = json.load(file)
                            st.markdown(f"**{report.name}**")
                            st.json(report_data, expanded=False)

                        elif report.suffix == ".csv":
                            report_df = pd.read_csv(report)
                            st.markdown(f"**{report.name}**")
                            st.dataframe(
                                report_df,
                                use_container_width=True,
                                height=160,
                            )

                    except Exception:
                        render(
                            f'<div class="banner warn">Unable to read '
                            f"{escape(report.name)}</div>"
                        )


FIT_SCRIPT = """<script>
(function () {
  var win = window.parent;
  var doc = win.document;
  var timer = null;

  function fit() {
    var box = doc.querySelector('.block-container');
    if (!box) { return; }
    var available = win.innerHeight - 16;
    var z = 1;
    for (; z >= 0.55; z -= 0.03) {
      box.style.zoom = z;
      box.style.setProperty('--fit-zoom', z);
      if (box.getBoundingClientRect().height <= available + 1) { break; }
    }
  }

  function schedule() {
    if (timer) { win.clearTimeout(timer); }
    timer = win.setTimeout(fit, 120);
  }

  fit();
  win.addEventListener('resize', schedule);
  new win.MutationObserver(schedule).observe(doc.body, { childList: true, subtree: true });
  [300, 800, 1600, 3000].forEach(function (ms) { win.setTimeout(fit, ms); });
})();
</script>
"""


# ============================================================
# FOOTER (pinned to the bottom, takes no space)
# ============================================================

render(
    """
    <div class="footer">
        Machinery Failure Prediction · Predictive Maintenance · MLOps
    </div>
    """
)


# ============================================================
# AUTO-FIT: scales the panel so the whole page fits the window
# ============================================================

try:
    import streamlit.components.v1 as components

    components.html(FIT_SCRIPT, height=0)
except Exception:
    pass