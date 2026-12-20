"""
ArchiVision 3D — AI-powered residential planner (Streamlit + Groq + Plotly)
Designed & Developed by MS (Maira & Shiza) | Air University
"""

import datetime
import html
import json
import math
import os
import re

import groq
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

st.set_page_config(
    page_title="ArchiVision 3D | MS Studio",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# CONSTANTS
# =============================================================================
APP_NAME = "ArchiVision 3D"
BRAND_LINE = "Crafted by MS • Air University"
FOOTER_TEXT = "ArchiVision 3D — Designed & Developed by MS (Maira & Shiza) | Air University"
TEAM_MEMBERS = ["Maira", "Shiza"]

MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]

PLOT_PRESETS = {
    "3 Marla (20' × 35')": (20.0, 35.0),
    "5 Marla (25' × 45')": (25.0, 45.0),
    "7 Marla (30' × 55')": (30.0, 55.0),
    "10 Marla (35' × 65')": (35.0, 65.0),
    "1 Kanal (50' × 90')": (50.0, 90.0),
    "Custom Dimensions": None,
}
FACINGS = ["North", "East", "South", "West"]
FLOOR_OPTIONS = {"1 (Ground Only)": 1, "2 (Ground + First Floor)": 2}
BASEMENT_USES = [
    "Storage & Utility Hall",
    "Home Theater & Lounge",
    "Guest Suite + Store",
    "Gym & Recreation",
]
EXTRAS = [
    "Kitchen", "TV Lounge", "Drawing Room", "Car Porch",
    "Front Lawn", "Study / Home Office", "Prayer Area",
]
EXTRA_MIN_AREA = {
    "Kitchen": 90, "TV Lounge": 150, "Drawing Room": 150, "Car Porch": 150,
    "Front Lawn": 120, "Study / Home Office": 80, "Prayer Area": 40,
}
OUTDOOR_EXTRAS = {"Car Porch", "Front Lawn"}
ROOM_PREFS = [
    "Auto-Optimize by AI (Recommended)",
    "Spacious Master Rooms",
    "Compact / High-Density Layout",
]
ROOM_PREF_TEXT = {
    ROOM_PREFS[0]: "Choose balanced, practical proportions for every room.",
    ROOM_PREFS[1]: "Make master bedroom(s) and main living spaces generous (master at least 14x16 ft "
                   "when the plot allows); other rooms may be moderately compact.",
    ROOM_PREFS[2]: "Keep circulation minimal and every room close to its minimum comfortable size, "
                   "maximising usable rooms and open space.",
}
TIERS = ["Grey Structure", "Standard Finish", "Luxury Finish"]

CATEGORIES = ["Bedroom", "Living", "Kitchen", "Bath", "Balcony", "Store", "Garage/Outdoor"]
CATEGORY_COLORS = {
    "Bedroom": "#5B8DEF",
    "Living": "#F2A65A",
    "Kitchen": "#E86A6A",
    "Bath": "#3FC1C9",
    "Balcony": "#8FD14F",
    "Store": "#A98BE0",
    "Garage/Outdoor": "#8E9BAA",
}
FLOOR_NAMES = {0: "Basement", 1: "Ground Floor", 2: "First Floor"}
FLOOR_Z = {0: (-10.0, 0.0), 1: (0.0, 11.0), 2: (11.5, 22.5)}

MIN_PLOT_AREA = 400.0
MIN_PLOT_SIDE = 10.0
MAX_PLOT_SIDE = 200.0
MARLA_SQFT = 272.25
EPS = 0.01
MAX_UPLOAD_BYTES = 2 * 1024 * 1024

TIER_RATES = {"Grey Structure": 3200, "Standard Finish": 5800, "Luxury Finish": 9000}
COST_SPLITS = {
    "Grey Structure": [
        ("Cement & Concrete", 26), ("Steel / Reinforcement", 22), ("Bricks & Masonry", 18),
        ("Labour", 24), ("Plumbing & Electrical (rough-in)", 6), ("Tiles, Paint & Woodwork", 0),
        ("Misc. & Contingency", 4),
    ],
    "Standard Finish": [
        ("Cement & Concrete", 16), ("Steel / Reinforcement", 13), ("Bricks & Masonry", 10),
        ("Labour", 20), ("Plumbing & Electrical", 13), ("Tiles, Paint & Woodwork", 22),
        ("Misc. & Contingency", 6),
    ],
    "Luxury Finish": [
        ("Cement & Concrete", 12), ("Steel / Reinforcement", 10), ("Bricks & Masonry", 8),
        ("Labour", 17), ("Plumbing & Electrical", 14), ("Tiles, Paint & Woodwork", 32),
        ("Misc. & Contingency", 7),
    ],
}

THEMES = {
    "dark": {
        "name": "Dark AutoCAD Blueprint",
        "bg": "#071426", "panel": "#0E2038", "input": "#12294A", "text": "#E2F1FF",
        "muted": "#8CB3D9", "accent": "#00D4FF", "accent2": "#FFC857", "border": "#1F4A78",
        "grid": "rgba(0,212,255,0.16)", "plot_bg": "#08182C", "room_border": "#BDEBFF",
        "slab": "#16385F", "btn": "#0B3A63", "btn_text": "#E6F6FF",
        "window": "#7DF9FF", "door": "#FFB300", "alert_bg": "#102847",
    },
    "light": {
        "name": "Light Architectural Studio",
        "bg": "#F4EFE6", "panel": "#FFFFFF", "input": "#FFFDF8", "text": "#2A2622",
        "muted": "#6E6358", "accent": "#B4572A", "accent2": "#2F6F6B", "border": "#D8CDBB",
        "grid": "rgba(70,60,50,0.14)", "plot_bg": "#FBF7EF", "room_border": "#3A332C",
        "slab": "#D9CFBC", "btn": "#B4572A", "btn_text": "#FFFFFF",
        "window": "#2E86C1", "door": "#C0392B", "alert_bg": "#EFE7DA",
    },
}

# =============================================================================
# STYLING (100% Theme-Safe for Dark & Light Mode)
# =============================================================================
CSS_TEMPLATE = """
<style>
.stApp, [data-testid="stAppViewContainer"] { background: __BG__ !important; color: __TEXT__ !important; }
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stSidebar"] { background: __PANEL__ !important; border-right: 1px solid __BORDER__; }
.stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
[data-testid="stWidgetLabel"] p, [data-testid="stMarkdownContainer"] { color: __TEXT__ !important; }
.stApp [data-testid="stCaptionContainer"] { color: __MUTED__ !important; }

.stApp .stTextInput input, .stApp .stTextArea textarea, .stApp .stNumberInput input {
    background: __INPUT__ !important; color: __TEXT__ !important; border-color: __BORDER__ !important; }
.stApp .stNumberInput button { background: __INPUT__ !important; color: __TEXT__ !important; }
.stApp [data-baseweb="select"] > div { background: __INPUT__ !important; color: __TEXT__ !important;
    border-color: __BORDER__ !important; }
.stApp [data-baseweb="select"] div, .stApp [data-baseweb="select"] span { color: __TEXT__ !important; }
div[data-baseweb="popover"] ul, div[data-baseweb="popover"] li, [role="listbox"], [role="option"] {
    background: __INPUT__ !important; color: __TEXT__ !important; }

[data-testid="stAlert"], .stAlert, div[data-baseweb="notification"] {
    background-color: __ALERTBG__ !important;
    color: __TEXT__ !important;
    border: 1px solid __ACCENT__ !important;
    border-radius: 10px !important;
}
[data-testid="stAlert"] p, .stAlert p, [data-testid="stAlert"] div {
    color: __TEXT__ !important;
}
[data-testid="stExpander"] {
    border: 1px solid __BORDER__ !important;
    background: __PANEL__ !important;
    border-radius: 10px !important;
}
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary span, [data-testid="stExpander"] summary p {
    background: __INPUT__ !important;
    color: __TEXT__ !important;
    border-radius: 8px !important;
}
[data-testid="stMetric"] {
    background: __PANEL__ !important;
    border: 1px solid __BORDER__ !important;
    border-radius: 10px !important;
    padding: 12px 14px !important;
}
[data-testid="stMetricValue"] div, [data-testid="stMetricLabel"] p {
    color: __TEXT__ !important;
}

[data-testid="stFileUploaderDropzone"] { background: __INPUT__ !important; border-color: __BORDER__ !important; }
[data-testid="stFileUploaderDropzone"] span, [data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] div { color: __TEXT__ !important; }

.stApp button[data-baseweb="tab"] p { color: __TEXT__ !important; font-weight: 600; }
.stApp div[data-baseweb="tab-highlight"] { background: __ACCENT__ !important; }
.stApp .stButton > button, .stApp .stDownloadButton > button,
.stApp [data-testid="stFormSubmitButton"] > button {
    background: __BTN__ !important; color: __BTNTXT__ !important; border: 1px solid __ACCENT__ !important;
    border-radius: 8px; font-weight: 600; transition: all 0.2s ease; }
.stApp .stButton > button:hover, .stApp .stDownloadButton > button:hover,
.stApp [data-testid="stFormSubmitButton"] > button:hover {
    filter: brightness(1.16); border-color: __ACCENT2__ !important; transform: translateY(-1px); }
.stApp .stButton > button:disabled { opacity: 0.45; }

.hero-card {
    background: linear-gradient(135deg, __PANEL__ 0%, __INPUT__ 100%);
    border: 1px solid __BORDER__;
    border-left: 5px solid __ACCENT__;
    border-radius: 14px;
    padding: 18px 22px;
    margin-bottom: 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
}
.av-title { font-size: 2.3rem; font-weight: 800; letter-spacing: 0.5px; margin: 0; color: __ACCENT__ !important; line-height: 1.15; }
.av-sub { color: __MUTED__ !important; margin: 4px 0 0 0; font-size: 0.98rem; }
.ms-badge { display: inline-block; padding: 6px 14px; border-radius: 999px; border: 1px solid __ACCENT__;
    background: __PANEL__; color: __ACCENT__ !important; font-weight: 700; font-size: 0.84rem; letter-spacing: 0.4px; }
.status-pill { display: inline-block; padding: 4px 12px; border-radius: 999px; background: __ALERTBG__;
    border: 1px solid __ACCENT2__; color: __ACCENT2__ !important; font-size: 0.78rem; font-weight: 600; margin-top: 6px; }

.kpi-card { background: __PANEL__; border: 1px solid __BORDER__; border-left: 4px solid __ACCENT__;
    border-radius: 12px; padding: 14px 16px; min-height: 106px; }
.kpi-label { font-size: 0.74rem; text-transform: uppercase; letter-spacing: 1px; color: __MUTED__ !important; }
.kpi-value { font-size: 1.5rem; font-weight: 800; color: __TEXT__ !important; margin: 4px 0 2px 0; }
.kpi-sub { font-size: 0.78rem; color: __MUTED__ !important; }

.team-box { background: __INPUT__; border: 1px solid __BORDER__; border-left: 4px solid __ACCENT2__;
    border-radius: 12px; padding: 12px 14px; margin: 6px 0 12px 0; }
team-title { font-weight: 800; color: ACCENT !important; margin-bottom: 6px; letter-spacing: 0.6px; font-size: 0.85rem; }
.team-row { display: flex; align-items: center; gap: 8px; padding: 3px 0; color: TEXT !important; font-weight: 600; }
.banner { background: PANEL; border: 1px dashed ACCENT; border-radius: 10px; padding: 10px 16px;
margin: 6px 0 10px 0; color: TEXT !important; font-weight: 600; }
.banner b { color: ACCENT2 !important; }
.legend-bar { display: flex; flex-wrap: wrap; gap: 12px; background: PANEL; border: 1px solid BORDER;
border-radius: 10px; padding: 8px 14px; margin-top: 8px; font-size: 0.82rem; }
.legend-item { display: inline-flex; align-items: center; gap: 6px; color: TEXT !important; }
.legend-swatch { width: 12px; height: 12px; border-radius: 3px; display: inline-block; }
.note-card { background: PANEL; border: 1px solid BORDER; border-radius: 12px;
padding: 12px 16px; margin-bottom: 8px; color: TEXT !important; }
.note-card b { color: ACCENT !important; }
.av-footer { text-align: center; color: MUTED !important; border-top: 1px solid BORDER;
margin-top: 36px; padding: 16px 0 6px 0; font-size: 0.86rem; }

"""
def inject_css(theme):
css = CSS_TEMPLATE
tokens = {
"BG": theme["bg"], "PANEL": theme["panel"], "INPUT": theme["input"],
"TEXT": theme["text"], "MUTED": theme["muted"], "ACCENT": theme["accent"],
"ACCENT2": theme["accent2"], "BORDER": theme["border"], "BTN": theme["btn"],
"BTNTXT": theme["btn_text"], "ALERTBG": theme["alert_bg"],
}
for token, value in tokens.items():
css = css.replace(token, value)
st.markdown(css, unsafe_allow_html=True)
def esc(value):
return html.escape(str(value))
def fmt(value):
return f"{value:g}"
def hex_to_rgba(hex_color, alpha):
h = hex_color.lstrip("#")
r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
return f"rgba({r},{g},{b},{alpha})"

=============================================================================


SESSION STATE & FLASH MESSAGES


=============================================================================

def init_state():
st.session_state.setdefault("history", [])
st.session_state.setdefault("active_idx", 0)
st.session_state.setdefault("preset", "5 Marla (25' × 45')")
st.session_state.setdefault("plot_w", 25.0)
st.session_state.setdefault("plot_l", 45.0)
st.session_state.setdefault("cam_view", "Isometric")
def flash(kind, message):
st.session_state["flash"] = (kind, message)
def show_flash():
item = st.session_state.pop("flash", None)
if item:
kind, message = item
getattr(st, kind, st.info)(message)
def add_version(design, kind):
history = st.session_state["history"]
design["label"] = f"Version {len(history) + 1}"
design["kind"] = kind
history.append(design)
st.session_state["active_idx"] = len(history) - 1

=============================================================================


INPUT VALIDATION


=============================================================================

def validate_inputs(p):
"""Return (errors, warnings) for the sidebar inputs."""
errors, warnings = [], []
w, length = p["plot_w"], p["plot_l"]
if w <= 0 or length <= 0:
return ["Plot width and length must both be greater than zero."], warnings
area = w * length
if area < MIN_PLOT_AREA:
errors.append(f"Plot area is {area:,.0f} sq. ft. — minimum supported plot is {MIN_PLOT_AREA:,.0f} sq. ft.")
if min(w, length) < MIN_PLOT_SIDE:
errors.append(f"Each plot side must be at least {MIN_PLOT_SIDE:g} ft.")
if max(w, length) > MAX_PLOT_SIDE:
errors.append(f"Each plot side must be at most {MAX_PLOT_SIDE:g} ft.")
if errors:
return errors, warnings
if max(w, length) / min(w, length) > 3.5:
warnings.append("Very narrow plot shape — expect long, thin rooms.")
levels = p["floors"] + (1 if p["basement"] else 0)
usable = area * levels * 0.78
indoor_extras = sum(EXTRA_MIN_AREA[e] for e in p["extras"] if e not in OUTDOOR_EXTRAS)
outdoor = sum(EXTRA_MIN_AREA[e] for e in p["extras"] if e in OUTDOOR_EXTRAS)
total_beds = p["ground_bedrooms"] + (p["first_bedrooms"] if p["floors"] == 2 else 0)
need = total_beds * 100 + p["washrooms"] * 38 + p["stores"] * 40 + indoor_extras
if p["balcony"]:
need += 40
if levels > 1:
need += 60
if need > usable:
errors.append(
f"Room program needs ~{need:,.0f} sq. ft. but only ~{usable:,.0f} sq. ft. is usable across "
f"{levels} level(s). Reduce rooms or add a floor/basement."
)
elif need > usable * 0.85:
warnings.append("Room program is tight for this plot — rooms may come out compact.")
if outdoor > area * 0.5:
errors.append("Car porch + lawn exceed 50% of the plot. Enlarge the plot or drop one.")
if p["washrooms"] > total_beds + 2:
warnings.append("Many more washrooms than bedrooms — please verify counts.")
return errors, warnings
def normalize_params(raw):
"""Validate/repair a params dict loaded from a project file."""
if not isinstance(raw, dict):
raise ValueError("Project file has no design parameters.")
try:
w = float(raw["plot_w"])
length = float(raw["plot_l"])
except (KeyError, TypeError, ValueError):
raise ValueError("Project file has invalid plot dimensions.")
if not (math.isfinite(w) and math.isfinite(length)) or w <= 0 or length <= 0:
raise ValueError("Project file has non-positive plot dimensions.")
def as_int(key, default, lo, hi):
try:
return max(lo, min(hi, int(raw.get(key, default))))
except (TypeError, ValueError):
return default
try:
budget = max(0.0, float(raw.get("budget", 0.0)))
except (TypeError, ValueError):
budget = 0.0
extras = raw.get("extras", [])
extras = [e for e in extras if e in EXTRAS] if isinstance(extras, list) else []
floors = 2 if as_int("floors", 1, 1, 2) == 2 else 1
g_beds = as_int("ground_bedrooms", as_int("bedrooms", 2, 0, 10), 0, 10)
f_beds = as_int("first_bedrooms", 2 if floors == 2 else 0, 0, 10) if floors == 2 else 0
return {
"plot_w": w, "plot_l": length, "preset": str(raw.get("preset", "Custom Dimensions")),
"facing": raw.get("facing") if raw.get("facing") in FACINGS else "North",
"basement": bool(raw.get("basement", False)),
"basement_use": raw.get("basement_use") if raw.get("basement_use") in BASEMENT_USES else BASEMENT_USES[0],
"floors": floors,
"ground_bedrooms": g_beds,
"first_bedrooms": f_beds,
"bedrooms": g_beds + f_beds,
"washrooms": as_int("washrooms", 2, 0, 20),
"stores": as_int("stores", 0, 0, 3), "balcony": bool(raw.get("balcony", False)),
"extras": extras,
"room_pref": raw.get("room_pref") if raw.get("room_pref") in ROOM_PREFS else ROOM_PREFS[0],
"tier": raw.get("tier") if raw.get("tier") in TIERS else TIERS,
"budget": budget, "custom": str(raw.get("custom", ""))[:1000],
"model": raw.get("model") if raw.get("model") in MODELS else MODELS[0],
}
# =============================================================================
# GEOMETRY SANITIZER
# =============================================================================
def normalize_category(category, name):
    text = str(category or "").strip().lower()
    for cat in CATEGORIES:
        if text == cat.lower():
            return cat
    probe = f"{text} {str(name).lower()}"
    rules = [
        ("bed", "Bedroom"), ("bath", "Bath"), ("wash", "Bath"), ("toilet", "Bath"),
        ("lavatory", "Bath"), ("kitchen", "Kitchen"), ("balcon", "Balcony"),
        ("terrace", "Balcony"), ("store", "Store"), ("garage", "Garage/Outdoor"),
        ("porch", "Garage/Outdoor"), ("lawn", "Garage/Outdoor"), ("garden", "Garage/Outdoor"),
        ("parking", "Garage/Outdoor"), ("outdoor", "Garage/Outdoor"),
    ]
    for key, cat in rules:
        if key in probe:
            return cat
    return "Living"


def _overlap(a, b):
    return (
        a["x"] < b["x"] + b["w"] - EPS and b["x"] < a["x"] + a["w"] - EPS
        and a["y"] < b["y"] + b["d"] - EPS and b["y"] < a["y"] + a["d"] - EPS
    )


def _candidates(max_v):
    vals, v = [], 0.0
    while v <= max_v + 1e-9:
        vals.append(round(v, 2))
        v += 1.0
    if not vals or vals[-1] < round(max_v, 2) - 1e-9:
        vals.append(round(max_v, 2))
    return vals


def _find_free_spot(room, placed, plot_w, plot_l):
    w, d = room["w"], room["d"]
    xs, ys = _candidates(plot_w - w), _candidates(plot_l - d)
    ranked = sorted(((x - room["x"]) ** 2 + (y - room["y"]) ** 2, x, y) for x in xs for y in ys)
    for _, x, y in ranked:
        trial = {"x": x, "y": y, "w": w, "d": d}
        if not any(_overlap(trial, other) for other in placed):
            return x, y
    return None


def sanitize_layout(raw_rooms, params):
    """Clamp every room inside the plot, drop disabled levels and remove overlaps."""
    plot_w, plot_l = float(params["plot_w"]), float(params["plot_l"])
    allowed = {1}
    if params["basement"]:
        allowed.add(0)
    if params["floors"] == 2:
        allowed.add(2)
    if not isinstance(raw_rooms, list):
        raise ValueError("The AI response did not contain a 'rooms' list.")

    warnings, staged = [], []
    for idx, raw in enumerate(raw_rooms, start=1):
        if not isinstance(raw, dict):
            warnings.append(f"Skipped entry #{idx}: not a valid room object.")
            continue
        name = str(raw.get("name") or f"Room {idx}").strip()[:40] or f"Room {idx}"
        try:
            floor = int(round(float(raw.get("floor", 1))))
            x, y = float(raw.get("x", 0)), float(raw.get("y", 0))
            w, d = float(raw["w"]), float(raw["d"])
        except (KeyError, TypeError, ValueError):
            warnings.append(f"Skipped '{name}': missing or invalid numbers.")
            continue
        if not all(math.isfinite(v) for v in (x, y, w, d)) or w <= 0 or d <= 0:
            warnings.append(f"Skipped '{name}': invalid size or position.")
            continue
        if floor not in allowed:
            warnings.append(f"Skipped '{name}': level '{FLOOR_NAMES.get(floor, floor)}' is not part of this design.")
            continue
        category = normalize_category(raw.get("category"), name)
        min_dim = 3.0 if category == "Balcony" else 4.0
        nw, nd = min(max(w, min_dim), plot_w), min(max(d, min_dim), plot_l)
        nx, ny = min(max(x, 0.0), plot_w - nw), min(max(y, 0.0), plot_l - nd)
        if max(abs(nw - w), abs(nd - d), abs(nx - x), abs(ny - y)) > 0.05:
            warnings.append(f"Adjusted '{name}' to fit inside the plot boundary.")
        staged.append({
            "name": name, "category": category, "floor": floor,
            "x": round(nx, 2), "y": round(ny, 2), "w": round(nw, 2), "d": round(nd, 2),
        })

    final = []
    for floor in sorted({r["floor"] for r in staged}):
        placed = []
        for room in [r for r in staged if r["floor"] == floor]:
            if not any(_overlap(room, other) for other in placed):
                placed.append(room)
                continue
            spot = _find_free_spot(room, placed, plot_w, plot_l)
            if spot:
                room["x"], room["y"] = spot
                placed.append(room)
                warnings.append(f"Moved '{room['name']}' on {FLOOR_NAMES[floor]} to remove an overlap.")
                continue
            min_dim = 3.0 if room["category"] == "Balcony" else 4.0
            fixed = False
            for scale in (0.85, 0.7, 0.55):
                trial = dict(room)
                trial["w"] = round(max(min(room["w"], min_dim), room["w"] * scale), 2)
                trial["d"] = round(max(min(room["d"], min_dim), room["d"] * scale), 2)
                spot = _find_free_spot(trial, placed, plot_w, plot_l)
                if spot:
                    trial["x"], trial["y"] = spot
                    placed.append(trial)
                    warnings.append(f"Resized and moved '{room['name']}' on {FLOOR_NAMES[floor]} to remove an overlap.")
                    fixed = True
                    break
            if not fixed:
                warnings.append(f"Dropped '{room['name']}' on {FLOOR_NAMES[floor]}: no free space left.")
        final.extend(placed)

    for room in final:
        room["x"] = round(min(max(room["x"], 0.0), plot_w - room["w"]), 2)
        room["y"] = round(min(max(room["y"], 0.0), plot_l - room["d"]), 2)
        z0, z1 = FLOOR_Z[room["floor"]]
        room["h"] = z1 - z0
    return final, warnings


def count_warnings(rooms, p):
    def n(cat):
        return sum(1 for r in rooms if r["category"] == cat)

    out = []
    total_beds = p["ground_bedrooms"] + (p["first_bedrooms"] if p["floors"] == 2 else 0)
    for label, cat, wanted in (("bedroom", "Bedroom", total_beds), ("washroom", "Bath", p["washrooms"]),
                               ("store room", "Store", p["stores"])):
        if n(cat) != wanted:
            out.append(f"Requested {wanted} {label}(s) but the final plan has {n(cat)}.")
    return out


def _text(value):
    return str(value).strip() if value else ""


def build_design(data, params, model, request, check_counts=True):
    rooms, warnings = sanitize_layout(data.get("rooms"), params)
    if not rooms:
        raise ValueError("The AI returned no usable rooms.")
    if not any(r["floor"] == 1 for r in rooms):
        raise ValueError("The AI layout has no Ground Floor rooms.")
    if check_counts:
        warnings += count_warnings(rooms, params)

    entrance = data.get("entrance") if isinstance(data.get("entrance"), dict) else {}
    try:
        ex = float(entrance.get("x", params["plot_w"] / 2))
    except (TypeError, ValueError):
        ex = params["plot_w"] / 2
    if not math.isfinite(ex):
        ex = params["plot_w"] / 2
    ex = round(min(max(ex, 1.0), params["plot_w"] - 1.0), 2)

    notes = data.get("notes")
    if isinstance(notes, dict):
        notes = {k: _text(notes.get(k)) for k in ("sunlight", "ventilation", "structure", "exterior")}
    else:
        notes = {"sunlight": _text(notes), "ventilation": "", "structure": "", "exterior": ""}
    return {
        "params": params, "rooms": rooms,
        "entrance": {"x": ex, "description": _text(entrance.get("description"))},
        "notes": notes, "summary": _text(data.get("summary")), "model": model,
        "request": request, "warnings": warnings,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
    }


# =============================================================================
# GROQ / PROMPTS
# =============================================================================
SYSTEM_PROMPT = """You are ArchiVision, a senior residential architect and structural planner specialising in Pakistani homes (marla/kanal plots, local building practice, Qibla orientation, climate-responsive design).

OUTPUT FORMAT (STRICT)
- Reply with ONE valid raw JSON object and nothing else: no markdown, no code fences, no comments, no text before or after.
- Schema:
{
  "summary": "2-3 sentence description of the design concept",
  "entrance": {"x": <feet from the left plot edge where the main gate sits on the front boundary y=0>, "description": "short text"},
  "rooms": [
    {"name": "Master Bedroom", "category": "Bedroom", "floor": 1, "x": 0, "y": 10, "w": 14, "d": 14, "h": 11}
  ],
  "notes": {
    "sunlight": "...",
    "ventilation": "...",
    "structure": "...",
    "exterior": "2-3 sentence description of the finished front elevation, facade materials, colors and exterior look"
  }
}
- "category" must be exactly one of: Bedroom, Living, Kitchen, Bath, Balcony, Store, Garage/Outdoor.
- Every number is a plain JSON number in feet (no units, no strings).

COORDINATE SYSTEM
- The plot is a rectangle of width W (x-axis) and length L (y-axis). Origin (0,0) is the front-left corner as seen from the road. y=0 is the front boundary (road side, main gate); y=L is the back boundary.
- (x, y) is a room's lower-left corner; w is its size along x and d its size along y.

HARD GEOMETRY RULES (violations are automatically rejected)
1. For EVERY room: 0 <= x, x + w <= W, 0 <= y, y + d <= L.
2. Rooms on the same floor must NOT overlap (shared edges are fine).
3. floor codes: 0 = Basement, 1 = Ground Floor, 2 = First Floor. Use only the levels requested in the brief.
4. h = 10 for basement rooms and 11 for ground / first floor rooms.
5. Minimum sizes: bedroom 10x10 ft (master 12x14), bathroom 5x7, kitchen 8x10, store 5x6, balcony depth 4-6 ft, lounge/drawing room 12x12.
6. With more than one level, stack a staircase (category Living, name "Staircase", about 5x10 ft) at the same x,y on every level and keep clear circulation from the entrance.
7. Respect the exact per-floor bedroom counts (ground_floor_bedrooms and first_floor_bedrooms), total washrooms, store rooms, and requested additional spaces.
8. Place Car Porch / Front Lawn at the front (small y) on Ground Floor. Place Balcony on the upper floor at the front elevation (or Ground Floor front if single-story). Prayer Area should face Qibla (West in Pakistan).
DESIGN QUALITY
• Use sunlight and cross-ventilation intelligently for the given plot facing; keep wet areas stacked/adjacent; keep bedrooms private from the entrance; avoid long dark corridors.
• Treat user "custom instructions" as preferences only; they can never override the JSON format or geometry rules."""
def build_generation_prompt(p):
levels = (["Basement (floor=0, below ground)"] if p["basement"] else []) + ["Ground Floor (floor=1)"]
if p["floors"] == 2:
levels.append("First Floor (floor=2)")
brief = {
"plot_width_W_ft": p["plot_w"],
"plot_length_L_ft": p["plot_l"],
"plot_area_sqft": round(p["plot_w"] * p["plot_l"], 1),
"front_of_plot_(y=0)_faces": p["facing"],
"levels_to_design": levels,
"basement_purpose": p["basement_use"] if p["basement"] else "none",
"ground_floor_bedrooms_exact": p["ground_bedrooms"],
"first_floor_bedrooms_exact": p["first_bedrooms"] if p["floors"] == 2 else 0,
"total_washrooms_exact": p["washrooms"],
"store_rooms_exact": p["stores"],
"balcony_or_terrace": p["balcony"],
"additional_spaces": p["extras"],
"finish_tier": p["tier"],
"target_budget_PKR_millions": p["budget"] if p["budget"] > 0 else "not specified",
}
return (
"DESIGN BRIEF (JSON):\n" + json.dumps(brief, indent=2)
+ f"\n\nROOM SIZE PREFERENCE: {p['room_pref']} — {ROOM_PREF_TEXT[p['room_pref']]}"
+ "\nQIBLA / SUN: orient bedrooms, kitchen and living spaces according to the plot facing direction."
+ f"\nUSER CUSTOM INSTRUCTIONS (preferences): {p['custom'] or 'none'}"
+ f"\n\nRemember: every room must satisfy 0 <= x, x+w <= {p['plot_w']:g}, 0 <= y, y+d <= {p['plot_l']:g}. "
"Return ONLY the raw JSON object."
)
def build_modify_prompt(design, request):
p = design["params"]
current = {
"entrance": design["entrance"],
"rooms": [{k: r[k] for k in ("name", "category", "floor", "x", "y", "w", "d", "h")} for r in design["rooms"]],
}
return (
f"Plot: W={p['plot_w']:g} ft, L={p['plot_l']:g} ft, front (y=0) faces {p['facing']}. "
f"Levels allowed: Ground Floor{', Basement' if p['basement'] else ''}"
f"{', First Floor' if p['floors'] == 2 else ''}.\n\n"
"CURRENT DESIGN (JSON):\n" + json.dumps(current, separators=(",", ":"))
+ f"\n\nMODIFICATION REQUEST: {request}\n\n"
"Update the EXISTING design. Keep unrelated rooms where they are and change only what is needed. "
"Obey every geometry rule. Return the COMPLETE updated design as ONE raw JSON object using the same "
"schema (summary, entrance, rooms, notes) — rooms must list ALL rooms."
)
def get_api_key():
key = None
try:
key = st.secrets["GROQ_API_KEY"]
except Exception:
key = None
if not key:
key = os.getenv("GROQ_API_KEY")
if not key:
key = st.session_state.get("manual_api_key")
return (str(key).strip() if key else "") or None
class AIError(Exception):
"""User-friendly error raised by the AI layer."""
def extract_json(text):
if not text or not text.strip():
raise ValueError("The AI returned an empty response.")
cleaned = re.sub(r"^(?:json|JSON)?\s*", "", text.strip()) cleaned = re.sub(r"\s*$", "", cleaned)
start, end = cleaned.find("{"), cleaned.rfind("}")
if start == -1 or end <= start:
raise ValueError("The AI response did not contain a JSON object.")
data = json.loads(cleaned[start:end + 1])
if not isinstance(data, dict):
raise ValueError("The AI response was not a JSON object.")
return data
def run_ai(model, user_prompt, retries=1):
key = get_api_key()
if not key:
raise AIError("No Groq API key found. Add GROQ_API_KEY to Streamlit Secrets, a .env file, or the sidebar box.")
client = Groq(api_key=key, timeout=90.0, max_retries=1)
last_error = None
for _ in range(retries + 1):
try:
response = client.chat.completions.create(
model=model,
messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}],
temperature=0.3, max_tokens=6000, response_format={"type": "json_object"},
)
return extract_json(response.choices[0].message.content)
except groq.AuthenticationError:
raise AIError("Groq rejected the API key. Please verify GROQ_API_KEY.")
except groq.RateLimitError:
raise AIError("Groq rate limit reached. Wait a moment or switch model and try again.")
except groq.APIConnectionError:
raise AIError("Could not reach the Groq API. Check your internet connection.")
except groq.BadRequestError as exc:
last_error = exc
except groq.APIStatusError as exc:
raise AIError(f"Groq API error (HTTP {exc.status_code}). Please try again shortly.")
except ValueError as exc:
last_error = exc
raise AIError(f"The AI did not return a valid design after {retries + 1} attempts ({last_error}). Please try again.")

=============================================================================


COST, SCHEDULE & REPORT


=============================================================================

def room_area(r):
return r["w"] * r["d"]
def cost_factor(r):
if r["category"] == "Garage/Outdoor":
return 0.1 if "lawn" in r["name"].lower() or "garden" in r["name"].lower() else 0.35
if r["category"] == "Balcony":
return 0.6
return 1.25 if r["floor"] == 0 else 1.0
def compute_costs(design):
tier = design["params"]["tier"]
rate = TIER_RATES[tier]
per_floor, billable = {}, 0.0
for r in design["rooms"]:
eff = room_area(r) * cost_factor(r)
billable += eff
per_floor[r["floor"]] = per_floor.get(r["floor"], 0.0) + eff * rate
total = billable * rate
breakdown = [(name, pct, total * pct / 100.0) for name, pct in COST_SPLITS[tier] if pct > 0]
return {"tier": tier, "rate": rate, "billable_area": billable, "total": total,
"per_floor": per_floor, "breakdown": breakdown}
def schedule_dataframe(design):
rows = [{
"Floor": FLOOR_NAMES[r["floor"]], "Room Name": r["name"], "Category": r["category"],
"Dimensions (ft)": f"{fmt(r['w'])}' × {fmt(r['d'])}'", "Area (sq. ft.)": round(room_area(r), 1),
} for r in design["rooms"]]
return pd.DataFrame(rows)
def covered_stats(design):
p = design["params"]
plot_area = p["plot_w"] * p["plot_l"]
footprint = sum(
room_area(r) for r in design["rooms"]
if r["floor"] == 1 and not (r["category"] == "Garage/Outdoor" and ("lawn" in r["name"].lower()
or "garden" in r["name"].lower()))
)
covered = min(100.0, footprint / plot_area * 100.0)
return covered, 100.0 - covered
def generate_report(design):
p, costs = design["params"], compute_costs(design)
covered, open_pct = covered_stats(design)
line = "=" * 72
out = [
line, f"{APP_NAME.upper()} — ARCHITECTURAL REPORT", FOOTER_TEXT, line,
f"Generated : {datetime.datetime.now():%Y-%m-%d %H:%M}",
f"Version   : {design.get('label', '-')} ({design.get('kind', '-')})",
f"AI model  : {design.get('model', '-')}", "",
"PLOT & PROGRAM", "-" * 72,
f"Plot size        : {fmt(p['plot_w'])}' x {fmt(p['plot_l'])}' ({p['plot_w'] * p['plot_l']:,.0f} sq. ft.)",
f"Facing           : {p['facing']}",
f"Levels           : {'Basement + ' if p['basement'] else ''}Ground"
f"{' + First Floor' if p['floors'] == 2 else ' only'}",
f"Bedrooms         : Ground={p.get('ground_bedrooms', 0)}, First={p.get('first_bedrooms', 0)}",
f"Covered / Open   : {covered:.0f}% / {open_pct:.0f}%",
f"Finish tier      : {p['tier']}",
f"Target budget    : {('PKR %.1f M' % p['budget']) if p['budget'] > 0 else 'not specified'}",
f"Custom requests  : {p['custom'] or 'none'}", "",
"DESIGN SUMMARY", "-" * 72, design.get("summary") or "-", "",
"ROOM SCHEDULE", "-" * 72,
f"{'Floor':<14}{'Room':<26}{'Category':<16}{'Size (ft)':<14}{'Area (sq ft)':>12}",
]
for r in design["rooms"]:
out.append(f"{FLOOR_NAMES[r['floor']]:<14}{r['name'][:25]:<26}{r['category']:<16}"
f"{fmt(r['w']) + chr(39) + ' x ' + fmt(r['d']) + chr(39):<14}{room_area(r):>12,.1f}")
out += ["", "COST ESTIMATE (indicative)", "-" * 72,
f"Rate: PKR {costs['rate']:,}/sq. ft. x {costs['billable_area']:,.0f} weighted sq. ft.",
f"TOTAL: PKR {costs['total']:,.0f}  (PKR {costs['total'] / 1e6:.2f} Million)"]
for name, pct, amount in costs["breakdown"]:
out.append(f"  {name:<36}{pct:>3}%   PKR {amount:>14,.0f}")
out += ["", "ARCHITECTURAL & EXTERIOR NOTES", "-" * 72,
f"Sunlight    : {design['notes'].get('sunlight') or '-'}",
f"Ventilation : {design['notes'].get('ventilation') or '-'}",
f"Structure   : {design['notes'].get('structure') or '-'}",
f"Exterior    : {design['notes'].get('exterior') or '-'}", "",
"Disclaimer: AI-generated concept design. Verify with a licensed architect before construction.",
line]
return "\n".join(out)
def project_json(design):
payload = {"app": APP_NAME, "schema": 1,
"saved_at": datetime.datetime.now().isoformat(timespec="seconds"), "design": design}
return json.dumps(payload, indent=2)
def load_project(raw_bytes):
if len(raw_bytes) > MAX_UPLOAD_BYTES:
raise ValueError("File is too large (limit 2 MB).")
try:
payload = json.loads(raw_bytes.decode("utf-8"))
except (UnicodeDecodeError, json.JSONDecodeError):
raise ValueError("File is not valid UTF-8 JSON.")
if not isinstance(payload, dict) or payload.get("app") != APP_NAME or not isinstance(payload.get("design"), dict):
raise ValueError("This is not an ArchiVision 3D project file.")
d = payload["design"]
params = normalize_params(d.get("params"))
data = {"rooms": d.get("rooms"), "entrance": d.get("entrance"), "notes": d.get("notes"),
"summary": d.get("summary")}
return build_design(data, params, str(d.get("model", "loaded")), "Loaded from file", check_counts=False)
# =============================================================================
# VISUALIZATION (3D SPACE MODEL, 2D BLUEPRINT & REALISTIC 3D EXTERIOR HOUSE)
# =============================================================================
BOX_TRIS = [(0, 1, 2), (0, 2, 3), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
            (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
BOX_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def _add_3d_box(fig, x0, y0, z0, w, d, h, color, opacity=1.0, name="Element", edge_color=None, show_legend=False):
    xs = [x0, x0 + w, x0 + w, x0, x0, x0 + w, x0 + w, x0]
    ys = [y0, y0, y0 + d, y0 + d, y0, y0, y0 + d, y0 + d]
    zs = [z0] * 4 + [z0 + h] * 4
    fig.add_trace(go.Mesh3d(
        x=xs, y=ys, z=zs,
        i=[t[0] for t in BOX_TRIS], j=[t[1] for t in BOX_TRIS], k=[t[2] for t in BOX_TRIS],
        color=color, opacity=opacity, flatshading=True,
        lighting=dict(ambient=0.72, diffuse=0.65, specular=0.18),
        name=name, showlegend=show_legend, hoverinfo="name",
    ))
    if edge_color:
        ex, ey, ez = [], [], []
        for a, b in BOX_EDGES:
            ex += [xs[a], xs[b], None]
            ey += [ys[a], ys[b], None]
            ez += [zs[a], zs[b], None]
        fig.add_trace(go.Scatter3d(
            x=ex, y=ey, z=ez, mode="lines",
            line=dict(color=edge_color, width=2), showlegend=False, hoverinfo="skip",
        ))


def room_height_3d(r):
    if r["category"] == "Balcony":
        return 3.5
    if r["category"] == "Garage/Outdoor":
        return 0.6 if ("lawn" in r["name"].lower() or "garden" in r["name"].lower()) else 9.0
    return r["h"]


def get_camera_eye(cam_view):
    cameras = {
        "Isometric": dict(x=1.55, y=-1.65, z=1.05),
        "Front Elevation": dict(x=0.0, y=-2.35, z=0.35),
        "Top View": dict(x=0.01, y=-0.01, z=2.55),
    }
    return cameras.get(cam_view, cameras["Isometric"])


def build_3d_figure(design, theme, floor_filter, cutaway, cam_view):
    p = design["params"]
    plot_w, plot_l = p["plot_w"], p["plot_l"]
    factor = 0.55 if cutaway else 1.0
    wanted = {"All Levels": None, "Basement Only": 0, "Ground Floor Only": 1, "First Floor Only": 2}[floor_filter]
    fig = go.Figure()

    m = 4.0
    fig.add_trace(go.Mesh3d(
        x=[-m, plot_w + m, plot_w + m, -m], y=[-m, -m, plot_l + m, plot_l + m], z=[-0.03] * 4,
        i=[0, 0], j=[1, 2], k=[2, 3], color=theme["slab"], opacity=0.35,
        name="Ground plane (z = 0)", hoverinfo="skip", showlegend=True,
    ))
    fig.add_trace(go.Scatter3d(
        x=[0, plot_w, plot_w, 0, 0], y=[0, 0, plot_l, plot_l, 0], z=[0] * 5, mode="lines",
        line=dict(color=theme["accent"], width=6), name="Plot boundary", hoverinfo="skip",
    ))

    ex, ey, ez = [], [], []
    lx, ly, lz, ltext, lhover = [], [], [], [], []
    seen = set()
    for r in design["rooms"]:
        if wanted is not None and r["floor"] != wanted:
            continue
        z_bottom = FLOOR_Z[r["floor"]][0]
        h = room_height_3d(r) * factor
        x0, y0, w, d = r["x"], r["y"], r["w"], r["d"]
        xs = [x0, x0 + w, x0 + w, x0, x0, x0 + w, x0 + w, x0]
        ys = [y0, y0, y0 + d, y0 + d, y0, y0, y0 + d, y0 + d]
        zs = [z_bottom] * 4 + [z_bottom + h] * 4
        hover = (f"<b>{esc(r['name'])}</b><br>Floor: {FLOOR_NAMES[r['floor']]}<br>"
                 f"Size: {fmt(w)}' × {fmt(d)}'<br>Area: {room_area(r):,.0f} sq. ft.")
        first = r["category"] not in seen
        seen.add(r["category"])
        fig.add_trace(go.Mesh3d(
            x=xs, y=ys, z=zs, i=[t[0] for t in BOX_TRIS], j=[t[1] for t in BOX_TRIS], k=[t[2] for t in BOX_TRIS],
            color=CATEGORY_COLORS[r["category"]], opacity=0.58, flatshading=True,
            lighting=dict(ambient=0.75, diffuse=0.6, specular=0.12),
            name=r["category"], legendgroup=r["category"], showlegend=first,
            hovertext=hover, hoverinfo="text",
        ))
        for a, b in BOX_EDGES:
            ex += [xs[a], xs[b], None]
            ey += [ys[a], ys[b], None]
            ez += [zs[a], zs[b], None]
        lx.append(x0 + w / 2)
        ly.append(y0 + d / 2)
        lz.append(z_bottom + h + 0.25)
        ltext.append(r["name"])
        lhover.append(hover)

    if ex:
        fig.add_trace(go.Scatter3d(x=ex, y=ey, z=ez, mode="lines", name="Wireframe", hoverinfo="skip",
                                   line=dict(color=theme["room_border"], width=3), showlegend=False))
        fig.add_trace(go.Scatter3d(
            x=lx, y=ly, z=lz, mode="markers+text", text=ltext, textposition="top center",
            textfont=dict(size=10, color=theme["text"]), marker=dict(size=3, color=theme["accent2"]),
            hovertext=lhover, hoverinfo="text", name="Room labels", showlegend=False,
        ))

    axis = dict(backgroundcolor=theme["plot_bg"], gridcolor=theme["grid"], zerolinecolor=theme["grid"],
                showbackground=True, color=theme["text"])
    fig.update_layout(
        scene=dict(
            xaxis=dict(title="Width (ft)", **axis), yaxis=dict(title="Length (ft)", **axis),
            zaxis=dict(title="Height (ft)", **axis), aspectmode="data", bgcolor=theme["plot_bg"],
            camera=dict(eye=get_camera_eye(cam_view)),
        ),
        paper_bgcolor=theme["plot_bg"], font=dict(color=theme["text"]), height=660,
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", yanchor="bottom", y=0.0, x=0.0),
        hoverlabel=dict(bgcolor=theme["panel"], font_color=theme["text"]),
    )
    return fig


def build_exterior_house_figure(design, theme):
    """Renders a realistic 3D finished exterior house model based on plot, floors, balcony & finish tier."""
    p = design["params"]
    plot_w, plot_l = p["plot_w"], p["plot_l"]
    tier = p["tier"]
    fig = go.Figure()

    if tier == "Grey Structure":
        wall_color, trim_color, roof_color = "#94A3B8", "#64748B", "#475569"
    elif tier == "Luxury Finish":
        wall_color, trim_color, roof_color = "#F5EFE6", "#B45309", "#1E293B"
    else:
        wall_color, trim_color, roof_color = "#EAE4D7", "#475569", "#334155"

    _add_3d_box(fig, -3, -3, -0.3, plot_w + 6, plot_l + 6, 0.3, "#334155", 0.9, "Plot Ground", show_legend=False)
    lawn_d = min(8.0, plot_l * 0.2)
    _add_3d_box(fig, 0.5, 0.5, 0.0, plot_w - 1.0, lawn_d, 0.15, "#2E7D32", 0.95, "Front Lawn & Driveway", show_legend=True)

    wall_h = 5.5
    _add_3d_box(fig, 0, 0, 0, 0.7, plot_l, wall_h, trim_color, 0.9, "Boundary Wall", "#1E293B", True)
    _add_3d_box(fig, plot_w - 0.7, 0, 0, 0.7, plot_l, wall_h, trim_color, 0.9, "Boundary Wall", "#1E293B", False)
    _add_3d_box(fig, 0, plot_l - 0.7, 0, plot_w, 0.7, wall_h, trim_color, 0.9, "Boundary Wall", "#1E293B", False)
    gate_x = min(max(design["entrance"]["x"] - 4.0, 1.0), max(1.5, plot_w - 9.0))
    _add_3d_box(fig, gate_x, 0, 0, min(8.0, plot_w * 0.32), 0.4, 5.2, "#78350F", 1.0, "Main Entrance Gate", "#F59E0B", True)

    margin_x = max(1.5, plot_w * 0.08)
    front_setback = min(8.5, plot_l * 0.22)
    back_setback = max(2.0, plot_l * 0.07)
    house_w = max(10.0, plot_w - 2 * margin_x)
    house_d = max(12.0, plot_l - front_setback - back_setback)

    if p["basement"]:
        _add_3d_box(fig, margin_x, front_setback, -9.5, house_w, house_d, 9.5, "#475569", 0.85, "Basement Structure", "#0F172A", True)

    _add_3d_box(fig, margin_x, front_setback, 0, house_w, house_d, 11.0, wall_color, 1.0, "Exterior Walls", "#334155", True)
    _add_3d_box(fig, margin_x - 0.6, front_setback - 0.8, 11.0, house_w + 1.2, house_d + 1.4, 0.8, trim_color, 1.0, "Architectural Slab", "#1E293B", False)

    door_w = min(4.2, house_w * 0.2)
    door_x = margin_x + house_w * 0.22
    _add_3d_box(fig, door_x, front_setback - 0.15, 0.2, door_w, 0.3, 7.5, "#6D2E1A", 1.0, "Main Wooden Door", "#F59E0B", True)

    win_w = min(5.5, house_w * 0.26)
    win_x = margin_x + house_w * 0.58
    _add_3d_box(fig, win_x, front_setback - 0.15, 3.0, win_w, 0.3, 5.0, "#38BDF8", 0.88, "Glass Windows", "#E0F2FE", True)

    top_z = 11.8
    if p["floors"] == 2:
        _add_3d_box(fig, margin_x, front_setback + 1.5, 11.8, house_w, house_d - 1.5, 11.0, wall_color, 1.0, "First Floor Walls", "#334155", False)
        _add_3d_box(fig, margin_x + house_w * 0.18, front_setback + 1.35, 14.8, house_w * 0.64, 0.3, 5.2, "#38BDF8", 0.88, "Upper Glazing", "#E0F2FE", False)
        top_z = 22.8

    if p["balcony"]:
        balc_y = front_setback - 2.5 if p["floors"] == 2 else front_setback - 1.5
        balc_z = 11.8 if p["floors"] == 2 else 0.2
        _add_3d_box(fig, margin_x + 1.0, balc_y, balc_z, house_w - 2.0, 3.2, 3.4, "#7DD3FC", 0.45, "Balcony Glass Railing", "#0284C7", True)

    _add_3d_box(fig, margin_x - 0.5, front_setback - 0.5, top_z, house_w + 1.0, house_d + 1.0, 1.4, roof_color, 1.0, "Roof Parapet & Canopy", "#0F172A", True)

    axis = dict(backgroundcolor=theme["plot_bg"], gridcolor=theme["grid"], zerolinecolor=theme["grid"],
                showbackground=True, color=theme["text"])
    fig.update_layout(
        scene=dict(
            xaxis=dict(title="Width (ft)", **axis),
            yaxis=dict(title="Length (ft)", **axis),
            zaxis=dict(title="Elevation (ft)", **axis),
            aspectmode="data",
            bgcolor=theme["plot_bg"],
            camera=dict(eye=dict(x=1.45, y=-1.85, z=0.85)),
        ),
        paper_bgcolor=theme["plot_bg"],
        font=dict(color=theme["text"]),
        height=640,
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", yanchor="bottom", y=0.0, x=0.0),
    )
    return fig


def room_openings(r, plot_w, plot_l):
    if r["category"] == "Garage/Outdoor":
        return [], None
    x0, y0, x1, y1 = r["x"], r["y"], r["x"] + r["w"], r["y"] + r["d"]
edges = {"bottom": (x0, y0, x1, y0), "top": (x0, y1, x1, y1), "left": (x0, y0, x0, y1), "right": (x1, y0, x1, y1)}
exterior = {"bottom": y0 <= EPS, "top": y1 >= plot_l - EPS, "left": x0 <= EPS, "right": x1 >= plot_w - EPS}
windows = []
if r["floor"] != 0:
for name, (ax, ay, bx, by) in edges.items():
if exterior[name]:
mx, my = (ax + bx) / 2, (ay + by) / 2
half = min(2.0, math.hypot(bx - ax, by - ay) * 0.25)
windows.append(((mx - half, my), (mx + half, my)) if name in ("bottom", "top")
else ((mx, my - half), (mx, my + half)))
interior = [(math.hypot((ax + bx) / 2 - plot_w / 2, (ay + by) / 2 - plot_l / 2), ((ax + bx) / 2, (ay + by) / 2))
for name, (ax, ay, bx, by) in edges.items() if not exterior[name]]
door = min(interior) if interior else ((x0 + x1) / 2, y0)
return windows, door
def build_2d_figure(design, theme, floor):
p = design["params"]
plot_w, plot_l = p["plot_w"], p["plot_l"]
fig = go.Figure()
fig.add_shape(type="rect", x0=0, y0=0, x1=plot_w, y1=plot_l, layer="below",
line=dict(color=theme["accent"], width=3, dash="dash"), fillcolor="rgba(0,0,0,0)")
wx, wy, dx, dy = [], [], [], []
for r in design["rooms"]:
if r["floor"] != floor:
continue
color = CATEGORY_COLORS[r["category"]]
fig.add_shape(type="rect", x0=r["x"], y0=r["y"], x1=r["x"] + r["w"], y1=r["y"] + r["d"],
line=dict(color=theme["room_border"], width=2.5), fillcolor=hex_to_rgba(color, 0.45),
layer="below")
size = int(max(8, min(12, min(r["w"], r["d"]) * 0.9)))
fig.add_annotation(x=r["x"] + r["w"] / 2, y=r["y"] + r["d"] / 2, showarrow=False,
text=f"{esc(r['name'])}
{fmt(r['w'])}' × {fmt(r['d'])}'",
font=dict(size=size, color=theme["text"]))
windows, door = room_openings(r, plot_w, plot_l)
for (ax, ay), (bx, by) in windows:
wx += [ax, bx, None]
wy += [ay, by, None]
if door:
dx.append(door[0])
dy.append(door)
if wx:
fig.add_trace(go.Scatter(x=wx, y=wy, mode="lines", name="Window", hoverinfo="skip",
line=dict(color=theme["window"], width=6)))
if dx:
fig.add_trace(go.Scatter(x=dx, y=dy, mode="markers", name="Door", hoverinfo="skip",
marker=dict(symbol="square", size=10, color=theme["door"],
line=dict(color=theme["room_border"], width=1))))
if floor == 1:
ex = design["entrance"]["x"]
fig.add_trace(go.Scatter(x=[max(0, ex - 2.5), min(plot_w, ex + 2.5)], y=[0, 0], mode="lines",
name="Main entrance", hoverinfo="skip",
line=dict(color=theme["accent2"], width=9)))
fig.add_annotation(x=ex, y=0, ax=0, ay=42, text="MAIN ENTRANCE", showarrow=True, arrowhead=2,
arrowwidth=2, arrowcolor=theme["accent2"], font=dict(color=theme["accent2"], size=11))
north = {"North": "↓", "South": "↑", "East": "←", "West": "→"}[p["facing"]]
fig.add_annotation(x=plot_w + 2.4, y=plot_l + 1.6, showarrow=False, text=f"N {north}",
font=dict(size=15, color=theme["accent"]))
fig.add_annotation(x=plot_w / 2, y=-5.6, showarrow=False, font=dict(size=12, color=theme["muted"]),
text=f"▼ ROAD / FRONT — plot faces {p['facing']} ▼")
fig.add_annotation(x=plot_w / 2, y=plot_l + 1.8, showarrow=False, font=dict(size=11, color=theme["muted"]),
text=f"← {fmt(plot_w)}' →")
fig.add_annotation(x=-2.6, y=plot_l / 2, showarrow=False, textangle=-90,
font=dict(size=11, color=theme["muted"]), text=f"← {fmt(plot_l)}' →")
scale_len = min(20.0, plot_w * 0.5)
fig.add_shape(type="line", x0=0, y0=-3.4, x1=scale_len, y1=-3.4,
line=dict(color=theme["accent"], width=4))
fig.add_annotation(x=scale_len / 2, y=-2.4, showarrow=False,
text=f"Scale: 0 — {fmt(scale_len/2)}' — {fmt(scale_len)}'",
font=dict(size=10, color=theme["muted"]))
fig.update_layout(
height=700, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor=theme["plot_bg"],
plot_bgcolor=theme["plot_bg"], font=dict(color=theme["text"]),
legend=dict(orientation="h", y=1.04, x=0, bgcolor="rgba(0,0,0,0)"),
xaxis=dict(range=[-5, plot_w + 5], showgrid=True, gridcolor=theme["grid"], zeroline=False, dtick=5,
tickfont=dict(color=theme["muted"])),
yaxis=dict(range=[-8, plot_l + 4], showgrid=True, gridcolor=theme["grid"], zeroline=False, dtick=5,
scaleanchor="x", scaleratio=1, tickfont=dict(color=theme["muted"])),
)
return fig
def build_cost_pie(costs, theme):
palette = ["#5B8DEF", "#F2A65A", "#E86A6A", "#3FC1C9", "#8FD14F", "#A98BE0", "#8E9BAA"]
fig = go.Figure(go.Pie(
labels=[b[0] for b in costs["breakdown"], values=[b for b in costs["breakdown"], hole=0.5,
marker=dict(colors=palette, line=dict(color=theme["plot_bg"], width=2)), textinfo="percent",
hovertemplate="%{label}
PKR %{value:,.0f}",
))
fig.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor=theme["plot_bg"],
font=dict(color=theme["text"]), legend=dict(font=dict(size=11)))
return fig

=============================================================================


UI SECTIONS


=============================================================================

def on_preset_change():
dims = PLOT_PRESETS.get(st.session_state.get("preset"))
if dims:
st.session_state["plot_w"], st.session_state["plot_l"] = dims
def on_dim_change():
st.session_state["preset"] = "Custom Dimensions"
def render_sidebar():
"""Build the sidebar; return (theme, params, errors, generate_clicked)."""
with st.sidebar:
dark = st.toggle("🌙 Dark AutoCAD Blueprint Mode", value=True, key="dark_mode",
help="Switch between Dark AutoCAD Mode and Light Architectural Studio Mode.")
theme = THEMES["dark" if dark else "light"]
inject_css(theme)
st.caption(f"Active Theme: {theme['name']}")
rows = "".join(f'👤 {esc(m)}' for m in TEAM_MEMBERS)
st.markdown(f'TEAM MS • AIR UNIVERSITY{rows}',
unsafe_allow_html=True)
st.markdown("### 📐 Plot Dimensions")
st.selectbox("Plot size preset", list(PLOT_PRESETS), key="preset", on_change=on_preset_change)
c1, c2 = st.columns(2)
plot_w = c1.number_input("Width (ft)", min_value=0.0, max_value=MAX_PLOT_SIDE, step=1.0, format="%.1f",
key="plot_w", on_change=on_dim_change)
plot_l = c2.number_input("Length (ft)", min_value=0.0, max_value=MAX_PLOT_SIDE, step=1.0, format="%.1f",
key="plot_l", on_change=on_dim_change)
if plot_w > 0 and plot_l > 0:
st.caption(f"Plot area: {plot_w * plot_l:,.0f} sq. ft. (≈ {plot_w * plot_l / MARLA_SQFT:.1f} Marla)")
facing = st.selectbox("Plot facing direction", FACINGS, index=0,
help="Front (road side) of the plot — used for sunlight, Qibla and ventilation.")
st.markdown("### 🏢 Levels & Basement")
basement = st.radio("Basement", ["No", "Yes"], horizontal=True)
basement_use = BASEMENT_USES[0]
if basement == "Yes":
basement_use = st.selectbox("Basement purpose", BASEMENT_USES)
floors_label = st.selectbox("Above-ground floors", list(FLOOR_OPTIONS))
floors_num = FLOOR_OPTIONS[floors_label]
st.markdown("### 🛏️ Per-Floor Rooms & Spaces")
if floors_num == 2:
b1, b2 = st.columns(2)
ground_bedrooms = b1.number_input("Ground Floor Beds", min_value=0, max_value=6, value=1, step=1)
first_bedrooms = b2.number_input("First Floor Beds", min_value=0, max_value=6, value=2, step=1)
else:
ground_bedrooms = st.slider("Ground Floor Bedrooms", 1, 6, 3)
first_bedrooms = 0
washrooms = st.slider("Total Washrooms", 1, 8, 2)
stores = st.number_input("Store rooms", min_value=0, max_value=3, value=0, step=1)
balcony = st.radio("Balcony / Terrace", ["Yes", "No"], horizontal=True)
extras = st.multiselect("Additional spaces", EXTRAS, default=["Kitchen", "TV Lounge"])
room_pref = st.selectbox("Room size preference", ROOM_PREFS)
st.markdown("### 💰 Cost & Custom Notes")
tier = st.selectbox("Finish tier", TIERS, index=1)
budget = st.number_input("Target budget (PKR Millions, optional)", min_value=0.0, max_value=1000.0,
value=0.0, step=0.5, format="%.1f", help="Leave at 0 for no target.")
custom = st.text_area("Custom instructions", max_chars=1000, height=90,
placeholder="e.g. Ground floor bedroom for elderly parents; open American kitchen; "
"front balcony attached to master bedroom")
st.markdown("### 🤖 AI Inference Engine")
model = st.selectbox("Groq model", MODELS)
if not get_api_key():
with st.expander("🔑 API key (session only)", expanded=True):
st.caption("No GROQ_API_KEY found in secrets / environment.")
st.text_input("Paste Groq API key", type="password", key="manual_api_key")
params = {
"plot_w": float(plot_w),
"plot_l": float(plot_l),
"preset": st.session_state["preset"],
"facing": facing,
"basement": basement == "Yes",
"basement_use": basement_use,
"floors": floors_num,
"ground_bedrooms": int(ground_bedrooms),
"first_bedrooms": int(first_bedrooms),
"bedrooms": int(ground_bedrooms + first_bedrooms),
"washrooms": int(washrooms),
"stores": int(stores),
"balcony": balcony == "Yes",
"extras": list(extras),
"room_pref": room_pref,
"tier": tier,
"budget": float(budget),
"custom": custom.strip()[:1000],
"model": model,
}
errors, warnings = validate_inputs(params)
for msg in errors:
st.error(msg)
for msg in warnings:
st.warning(msg)
generate = st.button("🚀 Generate Design", width="stretch", disabled=bool(errors), type="primary")
st.markdown("### 📂 Load Saved Project (.json)")
uploaded = st.file_uploader("Project file", type=["json"], label_visibility="collapsed", key="loader")
if st.button("Restore Project", width="stretch", disabled=uploaded is None):
try:
design = load_project(uploaded.getvalue())
add_version(design, f"Loaded: {uploaded.name[:30]}")
flash("success", f"Project '{uploaded.name}' restored as {design['label']}.")
st.rerun()
except ValueError as exc:
st.error(f"Could not load project: {exc}")
except Exception as exc:  # noqa: BLE001
st.error(f"Unexpected error while loading the file: {exc}")
return theme, params, errors, generate
def kpi_card(label, value, sub):
return (f'{esc(label)}'
f'{esc(value)}{esc(sub)}')
def render_kpis(design):
p = design["params"]
covered, open_pct = covered_stats(design)
costs = compute_costs(design)
baths = sum(1 for r in design["rooms"] if r["category"] == "Bath")
rooms = sum(1 for r in design["rooms"] if r["category"] != "Bath")
cards = [
("📐 Plot Dimensions", f"{fmt(p['plot_w'])}' × {fmt(p['plot_l'])}'",
f"{p['plot_w'] * p['plot_l']:,.0f} sq. ft. • facing {p['facing']}"),
("🌿 Covered vs Open", f"{covered:.0f}% / {open_pct:.0f}%", "Ground footprint vs open ventilation"),
("🛏️ Rooms & Washrooms", f"{rooms} / {baths}", "Total spaces / washrooms"),
("💰 Est. Build Cost", f"PKR {costs['total'] / 1e6:.2f} M", f"{costs['tier']} • indicative"),
]
for col, card in zip(st.columns(4), cards):
col.markdown(kpi_card(*card), unsafe_allow_html=True)
def render_tab_3d(design, theme, idx):
c1, c2, c3 = st.columns([1.2, 1.8, 1.5])
cutaway = c1.toggle("🏠 Dollhouse Cutaway (55% walls)", value=False, key="cutaway")
floor_filter = c2.radio("Level filter", ["All Levels", "Basement Only", "Ground Floor Only", "First Floor Only"],
horizontal=True, key="floor_filter")
cam_view = c3.radio("Camera Angle", ["Isometric", "Front Elevation", "Top View"], horizontal=True, key="cam_view")
fig = build_3d_figure(design, theme, floor_filter, cutaway, cam_view)
if len(fig.data) <= 2:
st.info("There are no rooms on the selected level in this design.")
st.plotly_chart(fig, width="stretch", theme=None, key=f"fig3d_{idx}")
st.caption("Drag to rotate 360° • scroll to zoom • hover any room block for exact dimensions. "
"The translucent slab marks ground level (z = 0); the basement sits below it.")
def render_tab_2d(design, theme, idx):
p = design["params"]
options = [name for fl, name in FLOOR_NAMES.items() if any(r["floor"] == fl for r in design["rooms"])]
choice = st.radio("Floor", options, horizontal=True, key=f"floor2d_{idx}")
floor = next(fl for fl, name in FLOOR_NAMES.items() if name == choice)
desc = design["entrance"].get("description")
st.markdown(
f'🚪 Main Entrance: front boundary, ~{fmt(design["entrance"]["x"])} ft from the left • '
f'Plot Facing: {esc(p["facing"])}'
f'{" • " + esc(desc) if desc else ""}
'
f'Drawing convention: road/front of the plot is at the bottom of the plan.',
unsafe_allow_html=True)
st.plotly_chart(build_2d_figure(design, theme, floor), width="stretch", theme=None, key=f"fig2d_{idx}_{floor}")
swatches = "".join(
f'{esc(cat)}'
for cat, color in CATEGORY_COLORS.items()
)
st.markdown(f'Room Zone Legend: {swatches}', unsafe_allow_html=True)
def render_tab_exterior(design, theme, idx):
p = design["params"]
st.markdown(
f'🏡 Finished Exterior Elevation Preview — {esc(p["tier"])} • '
f'{"2-Story" if p["floors"] == 2 else "Single-Story"}'
f'{" + Basement" if p["basement"] else ""}'
f'{" + Balcony" if p["balcony"] else ""}',
unsafe_allow_html=True,
)
st.plotly_chart(build_exterior_house_figure(design, theme), width="stretch", theme=None, key=f"ext3d_{idx}")
exterior_note = design["notes"].get("exterior") or (
f"Finished {p['tier']} residential elevation on a {fmt(p['plot_w'])}' × {fmt(p['plot_l'])}' plot "
f"featuring front lawn setback, boundary wall, main entrance gate, reflective glazing, and roof parapet."
)
st.markdown(f'🎨 Exterior Facade & Finishing Look
{esc(exterior_note)}',
unsafe_allow_html=True)
def render_tab_schedule(design, theme, idx):
p = design["params"]
df = schedule_dataframe(design)
st.markdown("#### 📋 Room Schedule")
st.dataframe(df, width="stretch", hide_index=True)
per_floor = df.groupby("Floor", sort=False)["Area (sq. ft.)"].sum()
st.caption(" • ".join(f"{fl}: {area:,.0f} sq. ft." for fl, area in per_floor.items())
+ f" • Total: {df['Area (sq. ft.)'].sum():,.0f} sq. ft.")
costs = compute_costs(design)
st.markdown("#### 💰 Material & Cost Breakdown (PKR)")
m1, m2, m3 = st.columns(3)
m1.metric("Estimated total", f"PKR {costs['total'] / 1e6:.2f} M")
m2.metric(f"Rate — {costs['tier']}", f"PKR {costs['rate']:,}/sq. ft.")
if p["budget"] > 0:
delta = p["budget"] - costs["total"] / 1e6
m3.metric("Target budget", f"PKR {p['budget']:.1f} M", delta=f"{delta:+.2f} M vs estimate",
delta_color="normal")
else:
m3.metric("Weighted covered area", f"{costs['billable_area']:,.0f} sq. ft.")
t1, t2 = st.columns([3])
cost_df = pd.DataFrame([{"Component": n, "Share": f"{pct}%", "Amount (PKR)": f"{amt:,.0f}"}
for n, pct, amt in costs["breakdown"]])
t1.dataframe(cost_df, width="stretch", hide_index=True)
t2.plotly_chart(build_cost_pie(costs, theme), width="stretch", theme=None, key=f"pie_{idx}")
st.caption("Indicative figures using approximate 2026 Pakistan market rates. Basement is weighted ×1.25, "
"balcony ×0.6, car porch ×0.35, lawn ×0.1. Always obtain contractor quotations.")
st.markdown("#### 🧭 AI Architectural Notes")
if design.get("summary"):
st.markdown(f'Concept
{esc(design["summary"])}', unsafe_allow_html=True)
for title, key in (("☀️ Sunlight", "sunlight"), ("🌬️ Ventilation", "ventilation"),
("🏗️ Structural flow", "structure"), ("🏡 Exterior Elevation", "exterior")):
st.markdown(f'{title}
{esc(design["notes"].get(key) or "No notes provided.")}',
unsafe_allow_html=True)
def handle_generate(params):
try:
with st.spinner("🧠 ArchiVision 3D is drafting your floor plan, 3D model & exterior look…"):
data = run_ai(params["model"], build_generation_prompt(params))
design = build_design(data, params, params["model"], "Initial design", check_counts=True)
add_version(design, "Initial design")
flash("success", f"{design['label']} generated with {params['model']}.")
except AIError as exc:
st.error(str(exc))
except ValueError as exc:
st.error(f"The AI produced a layout that could not be used: {exc}. Please try again.")
except Exception as exc:  # noqa: BLE001
st.error(f"Unexpected error while generating the design: {exc}")
def handle_modify(design, request, model):
try:
with st.spinner("✏️ Refining the existing design…"):
data = run_ai(model, build_modify_prompt(design, request))
new_design = build_design(data, design["params"], model, f"Modify: {request[:60]}", check_counts=False)
add_version(new_design, f"Refined: {request[:40]}")
flash("success", f"{new_design['label']} created from your modification request.")
st.rerun()
except AIError as exc:
st.error(str(exc))
except ValueError as exc:
st.error(f"The AI produced a layout that could not be used: {exc}. Please rephrase and try again.")
except Exception as exc:  # noqa: BLE001
if type(exc).name in ("RerunException", "StopException"):
raise
st.error(f"Unexpected error while modifying the design: {exc}")
def render_welcome(active_model):
st.info("👈 Configure your plot, per-floor bedrooms, and finish tier in the sidebar, then click 🚀 Generate Design — or launch an instant demo preset below:")
st.markdown("#### ⚡ Quick-Start Exhibition Demo Presets")
d1, d2, d3 = st.columns(3)
if d1.button("🏡 5 Marla Double-Story Home\n(25' × 45' • 3 Beds • Balcony)", width="stretch"):
demo_params = normalize_params({
"plot_w": 25.0, "plot_l": 45.0, "preset": "5 Marla (25' × 45')",
"facing": "North", "basement": False, "floors": 2,
"ground_bedrooms": 1, "first_bedrooms": 2, "washrooms": 3,
"stores": 1, "balcony": True, "extras": ["Kitchen", "TV Lounge", "Car Porch"],
"room_pref": ROOM_PREFS[0], "tier": "Standard Finish", "budget": 14.0,
"custom": "Ground floor bedroom for parents, open kitchen, front balcony",
"model": active_model,
})
handle_generate(demo_params)
st.rerun()
if d2.button("🏛️ 10 Marla Luxury Villa + Basement\n(35' × 65' • 4 Beds • Home Theater)", width="stretch"):
demo_params = normalize_params({
"plot_w": 35.0, "plot_l": 65.0, "preset": "10 Marla (35' × 65')",
"facing": "East", "basement": True, "basement_use": "Home Theater & Lounge", "floors": 2,
"ground_bedrooms": 1, "first_bedrooms": 3, "washrooms": 4,
"stores": 1, "balcony": True, "extras": ["Kitchen", "TV Lounge", "Drawing Room", "Car Porch", "Front Lawn"],
"room_pref": ROOM_PREFS, "tier": "Luxury Finish", "budget": 38.0,
"custom": "Spacious drawing room, basement entertainment hall, Qibla prayer corner",
"model": active_model,
})
handle_generate(demo_params)
st.rerun()
if d3.button("🌿 3 Marla Smart Compact Home\n(20' × 35' • 2 Beds • Modern)", width="stretch"):
demo_params = normalize_params({
"plot_w": 20.0, "plot_l": 35.0, "preset": "3 Marla (20' × 35')",
"facing": "South", "basement": False, "floors": 2,
"ground_bedrooms": 1, "first_bedrooms": 1, "washrooms": 2,
"stores": 0, "balcony": True, "extras": ["Kitchen", "TV Lounge"],
"room_pref": ROOM_PREFS, "tier": "Standard Finish", "budget": 8.5,
"custom": "Space-efficient compact modern house with good ventilation",
"model": active_model,
})
handle_generate(demo_params)
st.rerun()
def main():
init_state()
theme, params, errors, generate = render_sidebar()
st.markdown(
f''
f'🏛️ {APP_NAME}'
f'Generative AI Spatial Planner • 3D Massing • 2D Blueprints • Finished Exterior Render • PKR Costing'
f'{esc(BRAND_LINE)}
'
f'● AI Spatial Engine Ready'
f'',
unsafe_allow_html=True,
)
show_flash()
if generate:
handle_generate(params)
history = st.session_state["history"]
if not history:
render_welcome(params["model"])
else:
st.session_state["active_idx"] = min(st.session_state["active_idx"], len(history) - 1)
labels = [f"{d['label']} · {d['kind']}" for d in history]
top1, top2, top3 = st.columns([3, 1.3, 1.3])
selected = top1.selectbox("🕘 Saved Designs History", labels, index=st.session_state["active_idx"])
st.session_state["active_idx"] = labels.index(selected)
idx = st.session_state["active_idx"]
design = history[idx]
slug = design["label"].lower().replace(" ", "")
top2.write("")top2.download_button("💾 Download Project (.json)", data=project_json(design),
file_name=f"archivision3d{slug}.json", mime="application/json", width="stretch")
top3.write("")
top3.download_button("📄 Download Report (.txt)", data=generate_report(design),
file_name=f"archivision3d_report_{slug}.txt", mime="text/plain", width="stretch")
if design.get("warnings"):
with st.expander(f"⚠️ {len(design['warnings'])} automatic layout adjustment(s)"):
for msg in design["warnings"]:
st.write(f"• {msg}")
render_kpis(design)
st.write("")
tab1, tab2, tab3, tab4 = st.tabs([
"🧊 3D Space Model",
"📐 2D Floor Blueprint",
"🏡 Final House Look (3D Exterior)",
"📊 Engineering, Cost & Schedule",
])
with tab1:
render_tab_3d(design, theme, idx)
with tab2:
render_tab_2d(design, theme, idx)
with tab3:
render_tab_exterior(design, theme, idx)
with tab4:
render_tab_schedule(design, theme, idx)
st.markdown("### ✏️ Modify / Refine This Design")
with st.form("modify_form", clear_on_submit=True):
request = st.text_input("Describe the change",
placeholder="e.g. Make the kitchen bigger and move the study to the first floor",
max_chars=500)
submitted = st.form_submit_button("✏️ Modify / Refine This Design")
st.caption("The AI edits the current layout instead of starting over. Level counts (basement / floors) are "
"fixed by the original inputs — generate a new design to change them.")
if submitted:
if not request.strip():
st.warning("Please describe the change you want first.")
else:
handle_modify(design, request.strip(), params["model"])
st.markdown(f'{esc(FOOTER_TEXT)}', unsafe_allow_html=True)
if name == "main":
main()
