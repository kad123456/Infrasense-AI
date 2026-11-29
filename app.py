"""
InfraWatch AI — Infrastructure Delay & Budget Overrun Prevention Engine
-----------------------------------------------------------------------
Data sources:
  1. Live IPMD API     (dpiit.gov.in)
  2. data.gov.in API   (open government data)
  3. CSV upload        (user's own data)
  4. Improved synthetic data (fallback / demo)

Run:  python -m streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import requests
from datetime import datetime
from pathlib import Path
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings("ignore")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="InfraWatch AI", page_icon="🏗️",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
    .risk-high { background:#fff0f0;color:#c0392b;padding:4px 12px;border-radius:20px;font-size:13px;font-weight:600; }
    .risk-med  { background:#fff8e1;color:#e67e22;padding:4px 12px;border-radius:20px;font-size:13px;font-weight:600; }
    .risk-low  { background:#f0fff4;color:#27ae60;padding:4px 12px;border-radius:20px;font-size:13px;font-weight:600; }
    .src-badge { background:#e8f4fd;color:#1a6fa8;padding:3px 10px;border-radius:12px;font-size:11px;font-weight:600; }
    .stButton>button { border-radius:8px; }
    div[data-testid="stSidebarNav"] { display:none; }
    .opt-result-box {
        background: linear-gradient(135deg, #f0fff4 0%, #e8f8f0 100%);
        border: 2px solid #27ae60;
        border-radius: 12px;
        padding: 16px 20px;
        margin: 8px 0;
    }
    .gd-badge {
        background: linear-gradient(90deg, #1a6fa8, #2ecc71);
        color: white;
        padding: 4px 14px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.5px;
    }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  DATA SOURCE 1 — IMPROVED SYNTHETIC DATA (1000 projects)
# ═══════════════════════════════════════════════════════════════════════════════
@st.cache_data
def generate_synthetic_data(n=1000):
    np.random.seed(42)
    project_types = ["Highway","Metro Rail","Bridge","Urban Road","Flyover","Tunnel","Port","Airport"]
    states = ["Maharashtra","Karnataka","Delhi","Tamil Nadu","Uttar Pradesh",
              "Telangana","Gujarat","Rajasthan","West Bengal","Punjab",
              "Madhya Pradesh","Bihar","Odisha","Kerala","Haryana"]
    ministries = ["MoRTH","CPWD","NHAI","State PWD","DMRC","AAI","MoPSW"]
    contractors = ["L&T","Shapoorji","Dilip Buildcon","PNC Infratech","MEIL","Afcons","NCC Ltd","KEC Intl"]
    c_ratings = {"L&T":4.6,"Shapoorji":4.1,"Dilip Buildcon":3.4,"PNC Infratech":3.1,
                 "MEIL":2.4,"Afcons":2.8,"NCC Ltd":3.7,"KEC Intl":4.0}

    chosen = np.random.choice(contractors, n)
    base_r = np.array([c_ratings[c] for c in chosen])
    noisy_r = np.clip(base_r + np.random.normal(0, 0.3, n), 1.0, 5.0).round(2)

    elapsed_pct = np.random.uniform(5, 100, n).round(1)
    land_acq = np.clip(np.random.beta(2,1.5,n)*100 + np.random.normal(0,8,n), 5, 100).round(1)
    env_clear = np.clip(land_acq*0.8 + np.random.normal(10,15,n), 10, 100).round(1)
    budget_util = np.clip(elapsed_pct*0.9 + np.random.normal(5,12,n), 10, 120).round(1)
    funding_rel = np.clip(budget_util*0.95 + np.random.normal(0,8,n), 20, 100).round(1)

    df = pd.DataFrame({
        "project_name":         [f"PROJ-{i:04d}" for i in range(n)],
        "project_type":         np.random.choice(project_types, n),
        "state":                np.random.choice(states, n),
        "ministry":             np.random.choice(ministries, n),
        "contractor":           chosen,
        "sanctioned_budget_cr": np.random.randint(200, 30000, n),
        "budget_utilised_pct":  budget_util,
        "planned_duration_mo":  np.random.randint(12, 84, n),
        "elapsed_pct":          elapsed_pct,
        "land_acquisition_pct": land_acq,
        "env_clearance_pct":    env_clear,
        "contractor_rating":    noisy_r,
        "num_past_delays":      np.random.choice([0,0,1,1,2,3,4,5], n),
        "timeline_buffer_mo":   np.random.randint(0, 20, n),
        "funding_released_pct": funding_rel,
        "revision_count":       np.random.choice([0,0,0,1,1,2,3,4], n),
        "data_source":          "Synthetic",
    })

    def label(row):
        score = 0
        if row.budget_utilised_pct > 90:   score += 28
        if row.land_acquisition_pct < 60:  score += 22
        if row.contractor_rating < 2.5:    score += 20
        if row.num_past_delays > 3:        score += 15
        if row.timeline_buffer_mo < 3:     score += 10
        if row.env_clearance_pct < 50:     score += 12
        if row.revision_count > 2:         score += 10
        if row.funding_released_pct < 50:  score += 10
        if row.elapsed_pct > 80 and row.land_acquisition_pct < 70: score += 15
        return "High" if score >= 50 else ("Medium" if score >= 25 else "Low")

    df["risk_label"] = df.apply(label, axis=1)
    return df


# ═══════════════════════════════════════════════════════════════════════════════
#  DATA SOURCE 2 — IPMD API (with realistic fallback)
# ═══════════════════════════════════════════════════════════════════════════════
IPMD_MOCK = [
    {"project_name":"NH-48 Bengaluru–Chennai Expressway","project_type":"Highway","state":"Karnataka","ministry":"NHAI","sanctioned_budget_cr":12400,"budget_utilised_pct":94,"planned_duration_mo":48,"elapsed_pct":71,"land_acquisition_pct":38,"env_clearance_pct":65,"contractor_rating":3.2,"num_past_delays":3,"timeline_buffer_mo":2,"funding_released_pct":78,"revision_count":2,"contractor":"Dilip Buildcon"},
    {"project_name":"Mumbai Coastal Road Ph.2","project_type":"Urban Road","state":"Maharashtra","ministry":"CPWD","sanctioned_budget_cr":8200,"budget_utilised_pct":88,"planned_duration_mo":36,"elapsed_pct":65,"land_acquisition_pct":72,"env_clearance_pct":42,"contractor_rating":3.8,"num_past_delays":2,"timeline_buffer_mo":3,"funding_released_pct":85,"revision_count":1,"contractor":"Afcons"},
    {"project_name":"Delhi Metro Line 9","project_type":"Metro Rail","state":"Delhi","ministry":"DMRC","sanctioned_budget_cr":18900,"budget_utilised_pct":62,"planned_duration_mo":60,"elapsed_pct":40,"land_acquisition_pct":85,"env_clearance_pct":90,"contractor_rating":4.1,"num_past_delays":1,"timeline_buffer_mo":8,"funding_released_pct":92,"revision_count":0,"contractor":"Shapoorji"},
    {"project_name":"Navi Mumbai Airport Access Road","project_type":"Highway","state":"Maharashtra","ministry":"MoRTH","sanctioned_budget_cr":3100,"budget_utilised_pct":75,"planned_duration_mo":24,"elapsed_pct":55,"land_acquisition_pct":63,"env_clearance_pct":78,"contractor_rating":3.5,"num_past_delays":2,"timeline_buffer_mo":4,"funding_released_pct":70,"revision_count":1,"contractor":"NCC Ltd"},
    {"project_name":"Pune Ring Road Corridor","project_type":"Urban Road","state":"Maharashtra","ministry":"State PWD","sanctioned_budget_cr":6700,"budget_utilised_pct":97,"planned_duration_mo":42,"elapsed_pct":82,"land_acquisition_pct":44,"env_clearance_pct":55,"contractor_rating":2.4,"num_past_delays":5,"timeline_buffer_mo":1,"funding_released_pct":60,"revision_count":3,"contractor":"MEIL"},
    {"project_name":"Hyderabad ORR Extension","project_type":"Highway","state":"Telangana","ministry":"State PWD","sanctioned_budget_cr":4500,"budget_utilised_pct":55,"planned_duration_mo":30,"elapsed_pct":35,"land_acquisition_pct":91,"env_clearance_pct":95,"contractor_rating":4.5,"num_past_delays":0,"timeline_buffer_mo":9,"funding_released_pct":95,"revision_count":0,"contractor":"L&T"},
    {"project_name":"Chennai Port Connectivity Bridge","project_type":"Bridge","state":"Tamil Nadu","ministry":"MoRTH","sanctioned_budget_cr":2800,"budget_utilised_pct":48,"planned_duration_mo":28,"elapsed_pct":30,"land_acquisition_pct":95,"env_clearance_pct":88,"contractor_rating":4.6,"num_past_delays":0,"timeline_buffer_mo":11,"funding_released_pct":98,"revision_count":0,"contractor":"L&T"},
    {"project_name":"Ahmedabad BRTS Phase 3","project_type":"Urban Road","state":"Gujarat","ministry":"State PWD","sanctioned_budget_cr":1900,"budget_utilised_pct":72,"planned_duration_mo":18,"elapsed_pct":58,"land_acquisition_pct":67,"env_clearance_pct":72,"contractor_rating":3.1,"num_past_delays":2,"timeline_buffer_mo":3,"funding_released_pct":74,"revision_count":1,"contractor":"PNC Infratech"},
    {"project_name":"Kolkata East-West Metro","project_type":"Metro Rail","state":"West Bengal","ministry":"DMRC","sanctioned_budget_cr":9800,"budget_utilised_pct":103,"planned_duration_mo":54,"elapsed_pct":91,"land_acquisition_pct":55,"env_clearance_pct":60,"contractor_rating":2.8,"num_past_delays":4,"timeline_buffer_mo":0,"funding_released_pct":55,"revision_count":4,"contractor":"Afcons"},
    {"project_name":"Lucknow Ring Road Phase 1","project_type":"Highway","state":"Uttar Pradesh","ministry":"NHAI","sanctioned_budget_cr":5600,"budget_utilised_pct":68,"planned_duration_mo":36,"elapsed_pct":48,"land_acquisition_pct":74,"env_clearance_pct":80,"contractor_rating":3.9,"num_past_delays":1,"timeline_buffer_mo":6,"funding_released_pct":82,"revision_count":0,"contractor":"KEC Intl"},
    {"project_name":"Jaipur Metro Phase 2","project_type":"Metro Rail","state":"Rajasthan","ministry":"State PWD","sanctioned_budget_cr":4200,"budget_utilised_pct":81,"planned_duration_mo":42,"elapsed_pct":70,"land_acquisition_pct":48,"env_clearance_pct":58,"contractor_rating":2.6,"num_past_delays":3,"timeline_buffer_mo":2,"funding_released_pct":65,"revision_count":2,"contractor":"MEIL"},
    {"project_name":"Vizag Port Access Flyover","project_type":"Flyover","state":"Telangana","ministry":"MoPSW","sanctioned_budget_cr":1100,"budget_utilised_pct":45,"planned_duration_mo":18,"elapsed_pct":25,"land_acquisition_pct":88,"env_clearance_pct":92,"contractor_rating":4.3,"num_past_delays":0,"timeline_buffer_mo":7,"funding_released_pct":90,"revision_count":0,"contractor":"NCC Ltd"},
]

def fetch_ipmd_data():
    try:
        resp = requests.get("https://ipmd.gov.in/api/projects",
                            headers={"Accept":"application/json"}, timeout=8)
        if resp.status_code == 200:
            data = resp.json()
            records = data.get("projects", data if isinstance(data, list) else [])
            if records:
                df = pd.DataFrame(records)
                df["data_source"] = "IPMD (Live)"
                return df, True, "IPMD live data loaded"
    except Exception:
        pass
    df = pd.DataFrame(IPMD_MOCK)
    df["data_source"] = "IPMD (Demo)"
    return df, False, "IPMD API unavailable — showing representative demo data"


# ═══════════════════════════════════════════════════════════════════════════════
#  DATA SOURCE 3 — data.gov.in API (with realistic fallback)
# ═══════════════════════════════════════════════════════════════════════════════
DATAGOV_MOCK = [
    {"project_name":"PMGSY Phase III — Bihar","project_type":"Highway","state":"Bihar","ministry":"MoRTH","sanctioned_budget_cr":3200,"budget_utilised_pct":58,"planned_duration_mo":36,"elapsed_pct":42,"land_acquisition_pct":82,"env_clearance_pct":88,"contractor_rating":3.3,"num_past_delays":1,"timeline_buffer_mo":5,"funding_released_pct":72,"revision_count":1,"contractor":"NCC Ltd"},
    {"project_name":"NH-16 Widening — Odisha","project_type":"Highway","state":"Odisha","ministry":"NHAI","sanctioned_budget_cr":4700,"budget_utilised_pct":85,"planned_duration_mo":30,"elapsed_pct":72,"land_acquisition_pct":52,"env_clearance_pct":60,"contractor_rating":2.9,"num_past_delays":3,"timeline_buffer_mo":2,"funding_released_pct":68,"revision_count":2,"contractor":"PNC Infratech"},
    {"project_name":"Kochi Water Metro","project_type":"Metro Rail","state":"Kerala","ministry":"State PWD","sanctioned_budget_cr":1100,"budget_utilised_pct":72,"planned_duration_mo":24,"elapsed_pct":60,"land_acquisition_pct":90,"env_clearance_pct":85,"contractor_rating":4.0,"num_past_delays":0,"timeline_buffer_mo":6,"funding_released_pct":88,"revision_count":0,"contractor":"KEC Intl"},
    {"project_name":"Nagpur–Mumbai Super Expressway","project_type":"Highway","state":"Maharashtra","ministry":"State PWD","sanctioned_budget_cr":55000,"budget_utilised_pct":91,"planned_duration_mo":60,"elapsed_pct":78,"land_acquisition_pct":88,"env_clearance_pct":92,"contractor_rating":4.2,"num_past_delays":1,"timeline_buffer_mo":4,"funding_released_pct":86,"revision_count":1,"contractor":"L&T"},
    {"project_name":"Surat Diamond Bourse Road","project_type":"Urban Road","state":"Gujarat","ministry":"State PWD","sanctioned_budget_cr":890,"budget_utilised_pct":44,"planned_duration_mo":14,"elapsed_pct":30,"land_acquisition_pct":95,"env_clearance_pct":97,"contractor_rating":4.4,"num_past_delays":0,"timeline_buffer_mo":8,"funding_released_pct":93,"revision_count":0,"contractor":"Shapoorji"},
]

def fetch_datagovin(api_key=""):
    try:
        resource_id = "8f6b9c8a-3e2d-4f1a-9b5c-2d7e8f3a1b4c"
        url = f"https://api.data.gov.in/resource/{resource_id}"
        params = {"api-key": api_key, "format": "json", "limit": 100}
        resp = requests.get(url, params=params, timeout=8)
        if resp.status_code == 200:
            records = resp.json().get("records", [])
            if records:
                df = pd.DataFrame(records)
                df["data_source"] = "data.gov.in (Live)"
                return df, True, f"data.gov.in: {len(df)} records loaded"
    except Exception:
        pass
    df = pd.DataFrame(DATAGOV_MOCK)
    df["data_source"] = "data.gov.in (Demo)"
    return df, False, "data.gov.in API unavailable — showing representative demo data"


# ═══════════════════════════════════════════════════════════════════════════════
#  DATA SOURCE 4 — CSV UPLOAD
# ═══════════════════════════════════════════════════════════════════════════════
REQUIRED_COLS = [
    "project_name","project_type","state","ministry",
    "sanctioned_budget_cr","budget_utilised_pct","planned_duration_mo",
    "elapsed_pct","land_acquisition_pct","env_clearance_pct",
    "contractor_rating","num_past_delays","timeline_buffer_mo",
    "funding_released_pct","revision_count"
]

def parse_csv(file):
    try:
        df = pd.read_csv(file)
        df.columns = df.columns.str.strip().str.lower().str.replace(" ","_")
        missing = [c for c in REQUIRED_COLS if c not in df.columns]
        if missing:
            return None, f"Missing columns: {', '.join(missing)}"
        for col in REQUIRED_COLS[4:]:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
        df["data_source"] = "CSV Upload"
        if "contractor" not in df.columns:
            df["contractor"] = "Unknown"
        return df, None
    except Exception as e:
        return None, str(e)

def csv_template():
    return pd.DataFrame([{
        "project_name":"Example Highway Project","project_type":"Highway",
        "state":"Karnataka","ministry":"NHAI","contractor":"L&T",
        "sanctioned_budget_cr":5000,"budget_utilised_pct":72,
        "planned_duration_mo":36,"elapsed_pct":55,"land_acquisition_pct":68,
        "env_clearance_pct":80,"contractor_rating":4.1,"num_past_delays":1,
        "timeline_buffer_mo":5,"funding_released_pct":85,"revision_count":1,
    }]).to_csv(index=False)


# ═══════════════════════════════════════════════════════════════════════════════
#  ML MODEL
# ═══════════════════════════════════════════════════════════════════════════════
FEATURES = [
    "budget_utilised_pct","land_acquisition_pct","contractor_rating",
    "num_past_delays","timeline_buffer_mo","env_clearance_pct",
    "revision_count","funding_released_pct","elapsed_pct","planned_duration_mo"
]

# The bundled outcome dataset is separate from the synthetic classification
# data above. It supports exploratory analysis and delay/cost scenario forecasts.
OUTCOME_FEATURES = [
    "budget", "timeline", "team_size", "contractor_score", "complexity", "location_risk"
]
OUTCOME_TARGETS = ["delay", "cost_overrun"]
OUTCOME_COLUMNS = OUTCOME_FEATURES + OUTCOME_TARGETS


def prepare_outcome_data(raw_df):
    """Normalize and validate a project outcome CSV for analysis."""
    df = raw_df.copy()
    df.columns = df.columns.astype(str).str.strip().str.lower().str.replace(" ", "_")
    missing = [column for column in OUTCOME_COLUMNS if column not in df.columns]
    if missing:
        return None, 0, f"Missing columns: {', '.join(missing)}"

    display_columns = (["project_name"] if "project_name" in df.columns else []) + OUTCOME_COLUMNS
    df = df[display_columns].copy()
    if "project_name" in df.columns:
        df["project_name"] = df["project_name"].fillna("").astype(str)
    for column in OUTCOME_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    original_count = len(df)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=OUTCOME_COLUMNS).reset_index(drop=True)
    return df, original_count - len(df), None


@st.cache_resource
def train_outcome_models(records):
    """Fit smoothed exploratory regressors from a stable, hashable data snapshot."""
    outcome_df = pd.DataFrame(records, columns=OUTCOME_COLUMNS)
    min_leaf = max(1, min(3, len(outcome_df) // 5))
    delay_model = RandomForestRegressor(
        n_estimators=250, min_samples_leaf=min_leaf, random_state=42, n_jobs=-1
    )
    cost_model = RandomForestRegressor(
        n_estimators=250, min_samples_leaf=min_leaf, random_state=42, n_jobs=-1
    )
    delay_model.fit(outcome_df[OUTCOME_FEATURES], outcome_df["delay"])
    cost_model.fit(outcome_df[OUTCOME_FEATURES], outcome_df["cost_overrun"])
    return delay_model, cost_model

# Safe defaults for any missing feature
FEATURE_DEFAULTS = {
    "budget_utilised_pct":  50.0,
    "land_acquisition_pct": 60.0,
    "contractor_rating":    3.5,
    "num_past_delays":      1.0,
    "timeline_buffer_mo":   4.0,
    "env_clearance_pct":    70.0,
    "revision_count":       1.0,
    "funding_released_pct": 70.0,
    "elapsed_pct":          30.0,
    "planned_duration_mo":  36.0,
}

@st.cache_resource
def train_model(df):
    le = LabelEncoder()
    y = le.fit_transform(df["risk_label"])
    X = df[FEATURES]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    m = GradientBoostingClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, random_state=42)
    m.fit(Xtr, ytr)
    return m, le, round(m.score(Xte, yte) * 100, 1)

def _build_feature_dict(vals: dict) -> dict:
    """Merge caller-supplied vals onto safe defaults; ensures all FEATURES are present."""
    merged = dict(FEATURE_DEFAULTS)
    merged.update({k: float(v) for k, v in vals.items() if k in FEATURES})
    return merged

def predict(model, le, vals: dict):
    """Safe predict: fills missing features with defaults before calling the model."""
    full_vals = _build_feature_dict(vals)
    X = pd.DataFrame([full_vals])[FEATURES]
    pred = model.predict(X)[0]
    prob = model.predict_proba(X)[0]
    label = le.inverse_transform([pred])[0]
    classes = le.inverse_transform(model.classes_)
    return label, {c: round(float(p) * 100, 1) for c, p in zip(classes, prob)}

def score_df(df, model, le):
    """Score every row in df, safely handling missing columns."""
    df = df.copy()
    results = df.apply(
        lambda row: predict(model, le, {f: row[f] for f in FEATURES if f in row.index}),
        axis=1
    )
    df["risk_label"] = [r[0] for r in results]
    df["risk_score"]  = [round(r[1].get("High", 0), 1) for r in results]
    return df

def feature_importance(model):
    labels = {
        "budget_utilised_pct":  "Budget utilisation",
        "land_acquisition_pct": "Land acquisition",
        "contractor_rating":    "Contractor rating",
        "num_past_delays":      "Past delays",
        "timeline_buffer_mo":   "Timeline buffer",
        "env_clearance_pct":    "Env. clearance",
        "revision_count":       "Revision count",
        "funding_released_pct": "Funding released",
        "elapsed_pct":          "Elapsed %",
        "planned_duration_mo":  "Planned duration",
    }
    fi = sorted(zip(FEATURES, model.feature_importances_), key=lambda x: -x[1])
    return [(labels.get(f, f), round(i * 100, 1)) for f, i in fi[:6]]

def risk_badge(label):
    cls = {"High": "risk-high", "Medium": "risk-med", "Low": "risk-low"}.get(label, "risk-low")
    return f'<span class="{cls}">{label}</span>'

def project_risk_signals(row):
    """Return simple, reviewable thresholds that help explain a demo prediction."""
    signals = []
    if row.get("budget_utilised_pct", 0) - row.get("elapsed_pct", 0) >= 20:
        signals.append("Spend is at least 20 points ahead of schedule")
    if row.get("land_acquisition_pct", 100) < 60:
        signals.append("Land acquisition below 60%")
    if row.get("env_clearance_pct", 100) < 50:
        signals.append("Environmental clearance below 50%")
    if row.get("contractor_rating", 5) < 3:
        signals.append("Contractor rating below 3/5")
    if row.get("num_past_delays", 0) > 3:
        signals.append("More than 3 past delays")
    if row.get("timeline_buffer_mo", 24) < 3:
        signals.append("Less than 3 months of schedule buffer")
    if row.get("funding_released_pct", 100) < 50:
        signals.append("Less than half of funding released")
    if row.get("revision_count", 0) > 2:
        signals.append("More than 2 project revisions")
    return signals or ["No major threshold flags in the current inputs"]

CONTRACTORS_META = pd.DataFrame([
    {"name":"L&T",           "ontime":92,"budget_adh":89,"quality":95,"projects":48,"rating":4.6},
    {"name":"Shapoorji",     "ontime":84,"budget_adh":82,"quality":88,"projects":31,"rating":4.1},
    {"name":"KEC Intl",      "ontime":80,"budget_adh":79,"quality":84,"projects":22,"rating":4.0},
    {"name":"NCC Ltd",       "ontime":76,"budget_adh":75,"quality":80,"projects":18,"rating":3.7},
    {"name":"Dilip Buildcon","ontime":71,"budget_adh":74,"quality":78,"projects":27,"rating":3.4},
    {"name":"PNC Infratech", "ontime":65,"budget_adh":70,"quality":72,"projects":19,"rating":3.1},
    {"name":"Afcons",        "ontime":59,"budget_adh":63,"quality":69,"projects":14,"rating":2.8},
    {"name":"MEIL",          "ontime":51,"budget_adh":58,"quality":63,"projects":11,"rating":2.4},
])


# ═══════════════════════════════════════════════════════════════════════════════
#  GRADIENT DESCENT OPTIMIZER
#  Minimises P(High) by numerically differentiating across actionable params.
# ═══════════════════════════════════════════════════════════════════════════════
ACTIONABLE_PARAMS = {
    "land_acquisition_pct":  (10.0, 100.0),
    "env_clearance_pct":     (10.0, 100.0),
    "funding_released_pct":  (20.0, 100.0),
    "timeline_buffer_mo":    (0.0,  24.0),
    "contractor_rating":     (1.0,  5.0),
}


def domain_risk_score(vals: dict) -> float:
    """
    Smooth, continuous risk score (0–100) used as the gradient descent objective.

    WHY NOT model.predict_proba?
    GradientBoostingClassifier with 300 trees on rule-based labels produces HARD 0/1
    probabilities — the finite-difference gradient is always exactly 0, so gradient
    descent never moves.  This sigmoid-based formulation mirrors the same domain rules
    but is fully differentiable, giving non-zero gradients everywhere.

    The ML classifier (predict()) is still used for all DISPLAY labels; this function
    is used ONLY as the GD loss surface.
    """
    def sp(x, t, k=0.3):
        """Sigmoid that rises at threshold t (high x = high risk)."""
        return 1.0 / (1.0 + np.exp(-k * (x - t)))

    def sn(x, t, k=0.3):
        """Sigmoid that falls at threshold t (low x = high risk)."""
        return 1.0 / (1.0 + np.exp(k * (x - t)))

    s  = 28 * sp(vals["budget_utilised_pct"],  90)          # >90% budget used → risky
    s += 22 * sn(vals["land_acquisition_pct"],  60)          # <60% land → risky
    s += 20 * (1.0 - (vals["contractor_rating"] - 1.0) / 4.0)  # low rating → risky
    s += 15 * min(vals["num_past_delays"] / 5.0, 1.0)       # past delays
    s += 10 * sn(vals["timeline_buffer_mo"],    3,  k=0.5)  # tiny buffer → risky
    s += 12 * sn(vals["env_clearance_pct"],     50)          # low clearance → risky
    s += 10 * min(vals["revision_count"] / 4.0, 1.0)        # revisions
    s += 10 * sn(vals["funding_released_pct"],  50)          # low funding → risky
    s += 15 * sp(vals["elapsed_pct"], 80) * sn(vals["land_acquisition_pct"], 70)  # late + low land

    return float(np.clip(s / 127.0 * 100.0, 0.0, 100.0))   # normalise to 0–100


def gradient_descent_optimize(model, le, base_vals: dict, lr=1.5, iterations=120):
    """
    Numerical gradient descent minimising domain_risk_score (smooth surrogate for P(High)).

    Fixed inputs  : budget_utilised_pct, elapsed_pct, num_past_delays,
                    planned_duration_mo, revision_count.
    Actionable    : land_acquisition_pct, env_clearance_pct, funding_released_pct,
                    timeline_buffer_mo, contractor_rating.

    Returns: (optimized_params dict, loss_history list, param_history dict)
    """
    EPSILON = 0.3

    # Initialise actionable params from base values (clamped to bounds)
    params = {
        k: float(np.clip(base_vals.get(k, FEATURE_DEFAULTS[k]), lo, hi))
        for k, (lo, hi) in ACTIONABLE_PARAMS.items()
    }

    # Fixed context (everything not in ACTIONABLE_PARAMS)
    fixed = {k: base_vals.get(k, FEATURE_DEFAULTS[k]) for k in FEATURES if k not in ACTIONABLE_PARAMS}

    def loss(p: dict) -> float:
        return domain_risk_score({**fixed, **p})

    loss_history  = [loss(params)]
    param_history = {k: [params[k]] for k in ACTIONABLE_PARAMS}

    for _ in range(iterations):
        current_loss = loss(params)
        grad = {}
        for key, (lo, hi) in ACTIONABLE_PARAMS.items():
            p_plus  = dict(params); p_plus[key]  = min(params[key] + EPSILON, hi)
            p_minus = dict(params); p_minus[key] = max(params[key] - EPSILON, lo)
            grad[key] = (loss(p_plus) - loss(p_minus)) / (2.0 * EPSILON)

        # Gradient step with clipping to valid bounds
        for key, (lo, hi) in ACTIONABLE_PARAMS.items():
            params[key] = float(np.clip(params[key] - lr * grad[key], lo, hi))

        new_loss = loss(params)
        loss_history.append(new_loss)
        for k in ACTIONABLE_PARAMS:
            param_history[k].append(params[k])

        if abs(new_loss - current_loss) < 1e-5:
            break

    return params, loss_history, param_history


# ═══════════════════════════════════════════════════════════════════════════════
#  BOOT — train model, seed a deterministic demo portfolio
#  Keep first load independent of external API availability for live demos.
# ═══════════════════════════════════════════════════════════════════════════════
synthetic_df = generate_synthetic_data(1000)
model, le, accuracy = train_model(synthetic_df)

if "demo_portfolio_initialized" not in st.session_state:
    ipmd_df = pd.DataFrame(IPMD_MOCK)
    ipmd_df["data_source"] = "Illustrative demo · Central projects"
    gov_df = pd.DataFrame(DATAGOV_MOCK)
    gov_df["data_source"] = "Illustrative demo · State projects"
    st.session_state["ipmd_df"]   = score_df(ipmd_df, model, le)
    st.session_state["gov_df"]    = score_df(gov_df,  model, le)
    st.session_state["ipmd_live"] = False
    st.session_state["gov_live"]  = False
    st.session_state["demo_portfolio_initialized"] = True

def get_projects():
    dfs = [st.session_state["ipmd_df"], st.session_state["gov_df"]]
    if "csv_df" in st.session_state:
        dfs.append(st.session_state["csv_df"])
    return pd.concat(dfs, ignore_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🏗️ InfraWatch AI")
    st.caption("Delay & Budget Overrun Prevention")
    st.caption("INTERVIEW DEMO · Illustrative sample data")
    st.divider()
    page = st.radio("Navigate", [
        "📊 Dashboard",
        "📈 Outcome Analysis",
        "🔌 Data Sources",
        "📋 Project Registry",
        "🔮 What-If Simulator",
        "👷 Contractor Profiles",
        "➕ Add New Project",
    ])
    st.divider()
    st.markdown("**Model**")
    st.caption(f"Gradient Boosting · 1,000 samples")
    st.caption(f"Synthetic holdout accuracy: {accuracy}%")
    st.caption(f"Updated: {datetime.now().strftime('%d %b %Y')}")
    st.divider()
    st.markdown("**Active sources**")
    st.caption("🟢 Synthetic (training)")
    ipmd_status = "✓ Live" if st.session_state.get("ipmd_live") else "(Demo)"
    st.caption(f"🔵 IPMD {ipmd_status}")
    gov_status = "✓ Live" if st.session_state.get("gov_live") else "(Demo)"
    st.caption(f"🔵 data.gov.in {gov_status}")
    csv_loaded = "csv_df" in st.session_state
    st.caption("🟢 CSV Upload ✓" if csv_loaded else "⚪ CSV Upload (none)")


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE — DATA SOURCES
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🔌 Data Sources":
    st.title("🔌 Data Sources")
    st.caption("The app starts with a stable illustrative portfolio. Refresh a connector to try its live endpoint, or upload your own project CSV.")
    st.info("Demo values are illustrative and are not official government project status. The model is trained on generated sample data.")

    with st.expander("1. IPMD — Infrastructure Projects Monitoring Dashboard", expanded=True):
        c1, c2 = st.columns([3,1])
        c1.markdown("""
**Ministry:** MoSPI · **Covers:** Central sector projects ≥ ₹150 Cr  
**Contains:** Project name, ministry, state, original vs revised cost & schedule, delay reasons  
**Endpoint:** `https://ipmd.gov.in/api/projects`
        """)
        if c2.button("🔄 Refresh IPMD", use_container_width=True):
            with st.spinner("Connecting to IPMD..."):
                df_, ok, msg = fetch_ipmd_data()
            st.session_state["ipmd_df"]   = score_df(df_, model, le)
            st.session_state["ipmd_live"] = ok
            st.success(msg) if ok else st.warning(msg)

        df_show = st.session_state["ipmd_df"]
        st.caption(f"{len(df_show)} projects · Source: {df_show['data_source'].iloc[0]}")
        st.dataframe(df_show[["project_name","state","ministry","risk_label","risk_score","data_source"]],
                     use_container_width=True, height=200)

    st.divider()

    with st.expander("2. data.gov.in — Open Government Data Platform", expanded=True):
        c1, c2 = st.columns([3,1])
        api_key = c1.text_input("API key (free from data.gov.in/user/register)",
                                 type="password", placeholder="Paste your API key here")
        c1.markdown("""
**Covers:** PMGSY rural roads, state highway inventory, contractor award history  
**Endpoint:** `https://api.data.gov.in/resource/{id}?api-key=YOUR_KEY`  
**Get free key:** [data.gov.in/user/register](https://data.gov.in/user/register)
        """)
        if c2.button("🔄 Refresh data.gov.in", use_container_width=True):
            with st.spinner("Connecting to data.gov.in..."):
                df_, ok, msg = fetch_datagovin(api_key)
            st.session_state["gov_df"]   = score_df(df_, model, le)
            st.session_state["gov_live"] = ok
            st.success(msg) if ok else st.warning(msg)

        df_show = st.session_state["gov_df"]
        st.caption(f"{len(df_show)} projects · Source: {df_show['data_source'].iloc[0]}")
        st.dataframe(df_show[["project_name","state","ministry","risk_label","risk_score","data_source"]],
                     use_container_width=True, height=180)

    st.divider()

    with st.expander("3. CSV Upload — Your Own Project Data", expanded=True):
        c1, c2 = st.columns([3,1])
        with c1:
            uploaded = st.file_uploader("Upload project CSV", type=["csv"])
            if uploaded:
                csv_df, err = parse_csv(uploaded)
                if err:
                    st.error(f"Error: {err}")
                else:
                    csv_df = score_df(csv_df, model, le)
                    st.session_state["csv_df"] = csv_df
                    st.success(f"✅ {len(csv_df)} projects loaded and scored!")
                    st.dataframe(csv_df[["project_name","state","risk_label","risk_score"]],
                                 use_container_width=True)
        with c2:
            st.markdown("**Need the format?**")
            st.download_button("📥 Download template", csv_template(),
                               "infrawatch_template.csv", "text/csv", use_container_width=True)
            st.caption("Fill & re-upload for instant AI scoring")

    st.divider()

    with st.expander("4. Synthetic Data — Training Dataset", expanded=False):
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Total",  1000)
        c2.metric("High",   len(synthetic_df[synthetic_df.risk_label=="High"]))
        c3.metric("Medium", len(synthetic_df[synthetic_df.risk_label=="Medium"]))
        c4.metric("Low",    len(synthetic_df[synthetic_df.risk_label=="Low"]))
        st.caption("1,000 projects generated using domain rules from CPWD/NHAI patterns. Used only for model training.")
        if st.checkbox("Preview"):
            st.dataframe(synthetic_df[["project_name","state","contractor","land_acquisition_pct",
                                        "contractor_rating","risk_label"]].head(20))
        st.download_button("📥 Download synthetic CSV", synthetic_df.to_csv(index=False),
                           "synthetic_data.csv","text/csv")

    st.divider()
    st.subheader("Combined portfolio overview")
    combined = get_projects()
    src_risk = combined.groupby(["data_source","risk_label"]).size().reset_index(name="count")
    fig = px.bar(src_risk, x="data_source", y="count", color="risk_label", barmode="stack",
                 color_discrete_map={"High":"#e74c3c","Medium":"#f39c12","Low":"#2ecc71"},
                 labels={"data_source":"Source","count":"Projects","risk_label":"Risk"})
    fig.update_layout(height=280, margin=dict(t=10,b=10), xaxis_title=None)
    st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE — DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Dashboard":
    st.title("📊 Infrastructure Risk Dashboard")
    st.caption("A quick portfolio view: see which demo projects need review, inspect the signals, then change assumptions in the What-If Simulator.")
    projects = get_projects()

    high   = len(projects[projects.risk_label=="High"])
    medium = len(projects[projects.risk_label=="Medium"])
    low    = len(projects[projects.risk_label=="Low"])

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Total projects", len(projects), help="Illustrative portfolio records loaded for the walkthrough.")
    c2.metric("High risk 🔴", high, help="Projects whose predicted risk category is High.")
    c3.metric("Medium risk 🟡", medium, help="Projects whose predicted risk category is Medium.")
    c4.metric("Portfolio budget", f"₹{int(projects['sanctioned_budget_cr'].sum()):,} Cr", help="Sum of sanctioned budgets across the visible demo portfolio.")

    st.warning("DEMO DATA · Project values are illustrative. Risk labels are model predictions, not audited outcomes or official project updates.")
    with st.expander("How to walk through this project", expanded=True):
        st.markdown(
            "1. **Dashboard:** scan the risk mix and review the projects flagged first.\n"
            "2. **Project Registry:** filter the portfolio and see each project's high-risk probability.\n"
            "3. **What-If Simulator:** adjust land, funding, clearance, or schedule inputs and observe how the prediction changes.\n"
            "4. **Outcome Analysis:** explore a separate sample dataset for delay and cost-overrun patterns.\n"
            "5. **Add New Project:** screen a proposed project before it enters the portfolio."
        )
    st.caption("Risk category is the model's predicted class. High-risk probability is its estimated probability for the High class. Feature importance shows model reliance, not causation.")

    st.subheader("Projects to review first")
    watchlist = projects.sort_values("risk_score", ascending=False).head(5).copy()
    watchlist["Review signals"] = watchlist.apply(lambda row: "; ".join(project_risk_signals(row)[:3]), axis=1)
    watchlist = watchlist.rename(columns={
        "project_name": "Project", "state": "State", "risk_label": "Predicted risk",
        "risk_score": "High-risk probability (%)",
    })
    st.dataframe(
        watchlist[["Project", "State", "Predicted risk", "High-risk probability (%)", "Review signals"]],
        use_container_width=True,
        hide_index=True,
    )
    st.caption("Review signals are transparent threshold checks to help explain why a project deserves attention; the risk label itself comes from the classifier.")

    st.divider()
    col1,col2 = st.columns(2)

    with col1:
        st.subheader("Risk distribution")
        fig = px.pie(values=[high,medium,low], names=["High","Medium","Low"],
                     color=["High","Medium","Low"],
                     color_discrete_map={"High":"#e74c3c","Medium":"#f39c12","Low":"#2ecc71"},
                     hole=0.45)
        fig.update_layout(margin=dict(t=20,b=20),height=280)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("By data source")
        src = projects.groupby(["data_source","risk_label"]).size().reset_index(name="n")
        fig = px.bar(src, x="data_source", y="n", color="risk_label", barmode="stack",
                     color_discrete_map={"High":"#e74c3c","Medium":"#f39c12","Low":"#2ecc71"})
        fig.update_layout(height=280, margin=dict(t=20,b=10), xaxis_title=None, yaxis_title="Projects")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Budget pressure vs land acquisition")
    st.caption("Each point is a project. Larger points have larger budgets; colors show the predicted risk category.")
    p = projects.copy()
    p["name_short"] = p["project_name"].str[:28]
    fig = px.scatter(p, x="budget_utilised_pct", y="land_acquisition_pct",
                     size="sanctioned_budget_cr", color="risk_label",
                     hover_name="name_short", hover_data=["state","ministry"],
                     color_discrete_map={"High":"#e74c3c","Medium":"#f39c12","Low":"#2ecc71"},
                     size_max=45)
    fig.add_hline(y=60, line_dash="dash", line_color="#aaa", annotation_text="60% land threshold")
    fig.add_vline(x=85, line_dash="dash", line_color="#aaa", annotation_text="85% budget alert")
    fig.update_layout(height=380)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Model feature importance")
    st.caption("Relative importance inside the classifier; it is descriptive, not a causal explanation.")
    fi = feature_importance(model)
    fi_df = pd.DataFrame(fi, columns=["Factor","Importance"])
    fig = px.bar(fi_df.sort_values("Importance"), x="Importance", y="Factor",
                 orientation="h", text="Importance", color_discrete_sequence=["#3498db"])
    fig.update_layout(height=280, margin=dict(t=5,b=5), xaxis_title="Importance (%)", yaxis_title=None)
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE — PROJECT OUTCOME ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Outcome Analysis":
    st.title("📈 Project Outcome Analysis")
    st.caption("Explore the bundled project history or upload a matching CSV to examine delay and cost-overrun patterns.")

    uploaded_outcomes = st.file_uploader(
        "Use another outcome dataset (CSV)",
        type=["csv"],
        help="Required columns: budget, timeline, team_size, contractor_score, complexity, location_risk, delay, cost_overrun.",
        key="outcome_csv_upload",
    )

    if uploaded_outcomes:
        source_label = "Uploaded CSV"
        try:
            raw_outcomes = pd.read_csv(uploaded_outcomes)
            outcomes, dropped_rows, data_error = prepare_outcome_data(raw_outcomes)
        except Exception as exc:
            outcomes, dropped_rows, data_error = None, 0, f"Could not read this CSV: {exc}"
    else:
        outcome_path = Path(__file__).resolve().parent / "project_data.csv"
        source_label = "Bundled project_data.csv"
        try:
            raw_outcomes = pd.read_csv(outcome_path)
            outcomes, dropped_rows, data_error = prepare_outcome_data(raw_outcomes)
        except Exception as exc:
            outcomes, dropped_rows, data_error = None, 0, f"Could not load {outcome_path.name}: {exc}"

    if data_error:
        st.error(data_error)
        st.info("The analysis CSV needs six input fields (budget, timeline, team_size, contractor_score, complexity, location_risk) and two numeric outcomes (delay, cost_overrun).")
    elif outcomes is None or outcomes.empty:
        st.warning("No complete numeric rows are available to analyze.")
    else:
        if dropped_rows:
            st.warning(f"Skipped {dropped_rows} row(s) with missing or non-numeric values.")

        records = tuple(tuple(float(value) for value in row) for row in outcomes[OUTCOME_COLUMNS].itertuples(index=False, name=None))
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Projects analyzed", f"{len(outcomes):,}")
        c2.metric("Average delay", f"{outcomes['delay'].mean():.1f}", help="In the units used by the input dataset.")
        c3.metric("Average cost overrun", f"{outcomes['cost_overrun'].mean():.1f}", help="In the units used by the input dataset.")
        c4.metric("Maximum complexity", f"{outcomes['complexity'].max():.1f}")
        st.caption(f"Source: {source_label} · Outcome units are not specified in the bundled sample, so figures use the dataset's original units.")

        summary = outcomes[OUTCOME_COLUMNS].describe().T.rename_axis("Measure").reset_index()
        with st.expander("Summary statistics", expanded=False):
            st.dataframe(summary.round(2), use_container_width=True, hide_index=True)

        st.subheader("Explore factor relationships")
        chart_controls = st.columns(3)
        factor = chart_controls[0].selectbox("Compare against", OUTCOME_FEATURES)
        outcome = chart_controls[1].selectbox("Outcome", OUTCOME_TARGETS)
        chart_kind = chart_controls[2].selectbox("View", ["Scatter", "Trend line"])

        if len(outcomes) >= 2:
            fig = px.scatter(
                outcomes,
                x=factor,
                y=outcome,
                color="complexity",
                hover_name="project_name" if "project_name" in outcomes.columns else None,
                hover_data=OUTCOME_FEATURES,
                trendline="ols" if chart_kind == "Trend line" and len(outcomes) >= 3 else None,
                color_continuous_scale="YlOrRd",
                labels={"delay": "Delay (dataset units)", "cost_overrun": "Cost overrun (dataset units)"},
            )
            fig.update_layout(height=390, margin=dict(t=15, b=10))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Add at least two complete records to plot factor relationships.")

        corr = outcomes[OUTCOME_COLUMNS].corr(numeric_only=True)
        corr_outcome = corr[OUTCOME_TARGETS].drop(index=OUTCOME_TARGETS, errors="ignore")
        left, right = st.columns([1.1, 1])
        with left:
            st.markdown("**Correlation map**")
            heat = px.imshow(
                corr,
                text_auto=".2f",
                zmin=-1,
                zmax=1,
                color_continuous_scale="RdBu_r",
                aspect="auto",
                labels={"color": "Correlation"},
            )
            heat.update_layout(height=390, margin=dict(t=15, b=10))
            st.plotly_chart(heat, use_container_width=True)
        with right:
            st.markdown("**Strongest observed associations**")
            assoc_rows = []
            for target in OUTCOME_TARGETS:
                ranked = corr_outcome[target].dropna().sort_values(key=lambda values: values.abs(), ascending=False)
                if not ranked.empty:
                    assoc_rows.append({
                        "Outcome": target.replace("_", " ").title(),
                        "Factor": ranked.index[0].replace("_", " ").title(),
                        "Correlation": round(float(ranked.iloc[0]), 2),
                    })
            if assoc_rows:
                st.dataframe(pd.DataFrame(assoc_rows), use_container_width=True, hide_index=True)
            st.caption("Correlation shows association in this sample; it does not establish that a factor caused the outcome.")
            st.markdown("**Project records**")
            st.dataframe(outcomes, use_container_width=True, height=235, hide_index=True)

        st.divider()
        st.subheader("Estimate a project scenario")
        st.caption("The estimates use a random-forest regressor fitted to the selected rows. Treat them as exploratory until you have a larger, representative history.")
        input_cols = st.columns(3)
        scenario = {}
        scenario_dataset_key = abs(hash(records))
        for index, feature in enumerate(OUTCOME_FEATURES):
            values = outcomes[feature].astype(float)
            low, high = float(values.min()), float(values.max())
            step = max((high - low) / 100, 0.1)
            scenario[feature] = input_cols[index % 3].number_input(
                feature.replace("_", " ").title(),
                min_value=low,
                max_value=high if high > low else low + 0.1,
                value=float(values.median()),
                step=step,
                key=f"outcome_scenario_{scenario_dataset_key}_{feature}",
                help=f"Observed range in this dataset: {low:g} to {high:g}.",
            )

        if len(outcomes) < 5:
            st.warning("At least five complete records are needed for the scenario model.")
        else:
            delay_model, cost_model = train_outcome_models(records)
            scenario_df = pd.DataFrame([scenario], columns=OUTCOME_FEATURES)
            delay_estimate = float(delay_model.predict(scenario_df)[0])
            cost_estimate = float(cost_model.predict(scenario_df)[0])
            p1, p2 = st.columns(2)
            p1.metric("Estimated delay", f"{delay_estimate:.1f}", help="In the units used by the dataset.")
            p2.metric("Estimated cost overrun", f"{cost_estimate:.1f}", help="In the units used by the dataset.")

            scale = (outcomes[OUTCOME_FEATURES].max() - outcomes[OUTCOME_FEATURES].min()).replace(0, 1)
            distances = (((outcomes[OUTCOME_FEATURES] - pd.Series(scenario)) / scale) ** 2).sum(axis=1) ** 0.5
            nearest = outcomes.loc[distances.nsmallest(min(3, len(outcomes))).index].copy()
            nearest.insert(0, "Similarity rank", range(1, len(nearest) + 1))
            st.markdown("**Closest historical records**")
            st.dataframe(nearest, use_container_width=True, hide_index=True)

        st.download_button(
            "📥 Download analyzed data",
            outcomes.to_csv(index=False),
            "project_outcome_analysis.csv",
            "text/csv",
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE — PROJECT REGISTRY
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📋 Project Registry":
    st.title("📋 Project Registry")
    projects = get_projects()

    c1,c2,c3,c4 = st.columns(4)
    rf    = c1.selectbox("Risk",   ["All","High","Medium","Low"])
    tf    = c2.selectbox("Type",   ["All"]+sorted(projects["project_type"].dropna().unique().tolist()))
    sf    = c3.selectbox("State",  ["All"]+sorted(projects["state"].dropna().unique().tolist()))
    df_src = c4.selectbox("Source",["All"]+sorted(projects["data_source"].dropna().unique().tolist()))

    fdf = projects.copy()
    if rf     != "All": fdf = fdf[fdf.risk_label==rf]
    if tf     != "All": fdf = fdf[fdf.project_type==tf]
    if sf     != "All": fdf = fdf[fdf.state==sf]
    if df_src != "All": fdf = fdf[fdf.data_source==df_src]

    st.caption(f"Showing {len(fdf)} of {len(projects)} projects")
    st.divider()

    for _, row in fdf.iterrows():
        c1,c2,c3,c4,c5 = st.columns([3,1.2,1,1.4,1.5])
        c1.markdown(f"**{row['project_name']}**  \n`{row.get('project_type','')}` · {row.get('state','')}")
        c2.markdown(f"**₹{int(row.get('sanctioned_budget_cr',0)):,} Cr**  \n<small>sanctioned</small>", unsafe_allow_html=True)
        c3.markdown(f"**{int(row.get('planned_duration_mo',0))} mo**  \n<small>duration</small>", unsafe_allow_html=True)
        c4.markdown(risk_badge(row["risk_label"]) + f"  \n<small><span class='src-badge'>{row.get('data_source','')}</span></small>", unsafe_allow_html=True)
        c5.progress(int(min(row.get("risk_score",30),100)), text=f"High-risk probability: {row.get('risk_score',0)}%")
        st.divider()

    st.download_button("📥 Export filtered list", fdf.to_csv(index=False),
                       "filtered_projects.csv","text/csv")


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE — WHAT-IF SIMULATOR
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔮 What-If Simulator":
    st.title("🔮 What-If Simulator")
    st.caption("Manually tune parameters, find the lowest-risk configuration instantly, or let the AI optimizer trace the gradient path automatically.")
    projects = get_projects()

    sel  = st.selectbox("Select project", projects["project_name"].tolist())
    base = projects[projects["project_name"] == sel].iloc[0]
    orig = base.get("risk_label", "Medium")

    # Clear stale gradient-descent results when the user switches project
    if st.session_state.get("gd_project") != sel:
        st.session_state.pop("gd_result", None)
        st.session_state.pop("gd_project", None)
        st.session_state.pop("lowest_risk_result", None)

    sim_tab, opt_tab = st.tabs(["🎛️ Manual simulator", "🤖 Gradient descent optimizer"])

    # ── TAB 1 — MANUAL SIMULATOR ──────────────────────────────────────────────
    with sim_tab:
        col_in, col_out = st.columns(2)

        with col_in:
            st.subheader("Adjust parameters")
            budget_util  = st.slider("Budget utilisation (%)",      20, 115, int(base.get("budget_utilised_pct",  70)),  key="s1")
            land_acq     = st.slider("Land acquisition (%)",        10, 100, int(base.get("land_acquisition_pct", 60)),  key="s2")
            env_clear    = st.slider("Environmental clearance (%)", 10, 100, int(base.get("env_clearance_pct",    70)),  key="s3")
            c_rating     = st.slider("Contractor rating",           1.0, 5.0, float(base.get("contractor_rating", 3.5)), key="s4", step=0.1)
            timeline_buf = st.slider("Timeline buffer (months)",    0,  24,  int(base.get("timeline_buffer_mo",   4)),   key="s5")
            funding_rel  = st.slider("Funding released (%)",        20, 100, int(base.get("funding_released_pct", 75)),  key="s6")
            rev_count    = st.slider("Revision count",              0,   5,  int(base.get("revision_count",       1)),   key="s7")

            st.divider()

            # ── ✨ LOWEST RISK BUTTON ─────────────────────────────────────────
            st.markdown("**🎯 Instant optimiser**")
            st.caption("Find the lowest-risk parameter combination for the current slider constraints in one click.")
            find_lowest = st.button(
                "🔍 Predict Lowest Risk Configuration",
                type="primary",
                use_container_width=True,
                key="btn_lowest_risk"
            )

            if find_lowest:
                base_vals_lr = {
                    "budget_utilised_pct":  float(budget_util),
                    "land_acquisition_pct": float(land_acq),
                    "env_clearance_pct":    float(env_clear),
                    "funding_released_pct": float(funding_rel),
                    "timeline_buffer_mo":   float(timeline_buf),
                    "contractor_rating":    float(c_rating),
                    "num_past_delays":      float(base.get("num_past_delays", 1)),
                    "elapsed_pct":          float(base.get("elapsed_pct", 50)),
                    "planned_duration_mo":  float(base.get("planned_duration_mo", 36)),
                    "revision_count":       float(rev_count),
                }
                with st.spinner("Running gradient descent to find lowest risk…"):
                    opt_p, loss_h, param_h = gradient_descent_optimize(
                        model, le, base_vals_lr, lr=2.0, iterations=150
                    )
                opt_full = {**base_vals_lr, **opt_p}
                opt_risk, opt_probs  = predict(model, le, opt_full)
                cur_risk, cur_probs  = predict(model, le, base_vals_lr)
                cur_domain = domain_risk_score(base_vals_lr)
                opt_domain = domain_risk_score(opt_full)
                st.session_state["lowest_risk_result"] = {
                    "opt_params":  opt_p,
                    "opt_risk":    opt_risk,
                    "opt_probs":   opt_probs,
                    "cur_risk":    cur_risk,
                    "cur_probs":   cur_probs,
                    "loss_hist":   loss_h,
                    "base_vals":   base_vals_lr,
                    "cur_domain":  cur_domain,
                    "opt_domain":  opt_domain,
                }

        # ── Current manual simulation output ──────────────────────────────────
        vals = {
            "budget_utilised_pct":  budget_util,
            "land_acquisition_pct": land_acq,
            "contractor_rating":    c_rating,
            "num_past_delays":      float(base.get("num_past_delays", 1)),
            "timeline_buffer_mo":   timeline_buf,
            "env_clearance_pct":    env_clear,
            "revision_count":       rev_count,
            "funding_released_pct": funding_rel,
            "elapsed_pct":          float(base.get("elapsed_pct", 50)),
            "planned_duration_mo":  float(base.get("planned_duration_mo", 36)),
        }
        new_risk, probs = predict(model, le, vals)

        with col_out:
            st.subheader("Live prediction")
            oc1, oc2 = st.columns(2)
            oc1.markdown(f"**Original**  \n{risk_badge(orig)}", unsafe_allow_html=True)
            oc2.markdown(f"**Simulated**  \n{risk_badge(new_risk)}", unsafe_allow_html=True)

            if orig != new_risk:
                if new_risk == "Low":    st.success("✅ Risk reduced with these changes!")
                elif new_risk == "High": st.error("⚠️ Risk increased with these parameters.")
                else:                    st.warning("🟡 Moderate — further improvements possible.")

            st.divider()
            st.markdown("**Probability breakdown**")
            for lvl in ["High", "Medium", "Low"]:
                v = probs.get(lvl, 0)
                st.markdown(f"`{lvl:6s}` {v:.1f}%")
                st.progress(int(v))

            st.divider()
            st.markdown("**Recommended actions**")
            recos = []
            if budget_util > 90:   recos.append("🔴 Request supplementary budget immediately")
            if land_acq    < 60:   recos.append("🔴 Escalate land acquisition to district collector")
            if c_rating    < 2.5:  recos.append("🟡 Issue contractor performance notice")
            if env_clear   < 50:   recos.append("🟡 Fast-track MoEF clearance via single-window")
            if timeline_buf < 3:   recos.append("🟡 Extend deadline or reduce current scope")
            if funding_rel  < 50:  recos.append("🟡 Follow up with Finance Ministry")
            if not recos:          recos.append("✅ No critical interventions required")
            for rec in recos:
                st.markdown(f"- {rec}")

        # ── Lowest Risk Result Panel (shown below full width) ─────────────────
        if "lowest_risk_result" in st.session_state:
            lr_res = st.session_state["lowest_risk_result"]
            st.divider()
            st.subheader("🎯 Lowest-Risk Configuration Found")
            st.markdown(
                '<span class="gd-badge">Gradient Descent · Optimal Parameters</span>',
                unsafe_allow_html=True
            )
            st.markdown("")

            lc1, lc2, lc3 = st.columns(3)
            lc1.markdown(f"**Current risk**  \n{risk_badge(lr_res['cur_risk'])}", unsafe_allow_html=True)
            lc2.markdown(f"**Optimal risk**  \n{risk_badge(lr_res['opt_risk'])}", unsafe_allow_html=True)
            # Use domain score reduction (smooth 0-100) — P(High) from classifier is always hard 0/1
            score_reduction = lr_res.get("cur_domain", 0) - lr_res.get("opt_domain", 0)
            lc3.metric("Risk score reduced by", f"{score_reduction:.1f} pts",
                       delta=f"-{score_reduction:.1f}", delta_color="inverse")

            # Convergence mini-chart — loss_hist is domain_risk_score values (0-100)
            loss_df = pd.DataFrame({
                "Iteration":    list(range(len(lr_res["loss_hist"]))),
                "Risk score": [round(v, 2) for v in lr_res["loss_hist"]]
            })
            fig_conv = px.area(loss_df, x="Iteration", y="Risk score",
                               color_discrete_sequence=["#2ecc71"])
            fig_conv.add_hline(
                y=lr_res["loss_hist"][-1], line_dash="dash", line_color="#27ae60",
                annotation_text=f"Converged at {lr_res['loss_hist'][-1]:.1f}"
            )
            fig_conv.update_layout(height=200, margin=dict(t=10, b=5),
                                   xaxis_title="Iteration", yaxis_title="Domain risk score (0–100)")
            st.plotly_chart(fig_conv, use_container_width=True)

            # Parameter change table
            PARAM_LABELS = {
                "land_acquisition_pct":  ("Land acquisition",  "%"),
                "env_clearance_pct":     ("Env. clearance",    "%"),
                "funding_released_pct":  ("Funding released",  "%"),
                "timeline_buffer_mo":    ("Timeline buffer",   " mo"),
                "contractor_rating":     ("Contractor rating", "/5"),
            }
            opt_rows = []
            for key, (label, unit) in PARAM_LABELS.items():
                original = lr_res["base_vals"].get(key, 0)
                optimal  = lr_res["opt_params"].get(key, original)
                change   = optimal - original
                opt_rows.append({
                    "Parameter": label,
                    "Current":   f"{original:.1f}{unit}",
                    "Optimal":   f"{optimal:.1f}{unit}",
                    "Change":    f"{'+' if change>=0 else ''}{change:.1f}{unit}",
                    "Action":    "↑ Increase" if change > 0.5 else ("↓ Decrease" if change < -0.5 else "→ No change"),
                })
            opt_param_df = pd.DataFrame(opt_rows)
            st.dataframe(opt_param_df, use_container_width=True, hide_index=True)

            # Action cards
            st.markdown("**📋 Optimal intervention plan**")
            for key, (label, unit) in PARAM_LABELS.items():
                original = lr_res["base_vals"].get(key, 0)
                optimal  = lr_res["opt_params"].get(key, original)
                change   = optimal - original
                if change > 0.5:
                    st.success(f"✅ **{label}**: Increase from {original:.1f}{unit} → {optimal:.1f}{unit}")
                elif change < -0.5:
                    st.warning(f"🟡 **{label}**: Reduce from {original:.1f}{unit} → {optimal:.1f}{unit}")
                else:
                    st.info(f"ℹ️ **{label}**: Already near-optimal ({original:.1f}{unit})")

    # ── TAB 2 — GRADIENT DESCENT (full trace) ────────────────────────────────
    with opt_tab:
        st.subheader("AI-powered parameter optimizer — full gradient trace")
        st.markdown("""
        Uses **numerical gradient descent** to find the combination of actionable parameters
        that minimises the probability of project delay/overrun.

        - **Fixed inputs** (elapsed time, past delays, planned duration, revision count, budget utilisation) are not changed
        - **Optimiser adjusts:** land acquisition, env clearance, funding released, timeline buffer, contractor rating
        - **Algorithm:** finite-difference gradient with configurable learning rate; stops early when gradient < 1e-6
        - Runs up to 200 iterations; the convergence curve and parameter trajectories are plotted in full
        """)

        oc1, oc2 = st.columns(2)
        lr_gd      = oc1.slider("Learning rate", 0.5, 5.0, 1.5, step=0.5,
                                 help="How aggressively the optimizer moves each step.")
        iterations = oc2.slider("Max iterations", 20, 200, 120, step=10,
                                 help="Maximum number of gradient steps.")

        run_opt = st.button("🚀 Run Gradient Descent (Full Trace)", type="primary",
                            use_container_width=True)

        if run_opt:
            base_vals_gd = {
                "budget_utilised_pct":  float(base.get("budget_utilised_pct",  70)),
                "land_acquisition_pct": float(base.get("land_acquisition_pct", 60)),
                "env_clearance_pct":    float(base.get("env_clearance_pct",    70)),
                "funding_released_pct": float(base.get("funding_released_pct", 75)),
                "timeline_buffer_mo":   float(base.get("timeline_buffer_mo",    4)),
                "contractor_rating":    float(base.get("contractor_rating",    3.5)),
                "num_past_delays":      float(base.get("num_past_delays",        1)),
                "elapsed_pct":          float(base.get("elapsed_pct",          50)),
                "planned_duration_mo":  float(base.get("planned_duration_mo",  36)),
                "revision_count":       float(base.get("revision_count",         1)),
            }
            with st.spinner("Running gradient descent…"):
                opt_params, loss_hist, param_hist = gradient_descent_optimize(
                    model, le, base_vals_gd, lr=lr_gd, iterations=iterations
                )
            st.session_state["gd_result"]  = (opt_params, loss_hist, param_hist, base_vals_gd)
            st.session_state["gd_project"] = sel

        if "gd_result" in st.session_state:
            opt_params, loss_hist, param_hist, base_vals_gd = st.session_state["gd_result"]

            orig_risk_lbl, orig_probs_gd = predict(model, le, base_vals_gd)
            opt_vals                      = {**base_vals_gd, **opt_params}
            opt_risk_lbl,  opt_probs_gd   = predict(model, le, opt_vals)
            orig_domain = domain_risk_score(base_vals_gd)
            opt_domain  = domain_risk_score(opt_vals)

            st.divider()
            st.subheader("Before vs after optimization")
            bc1, bc2, bc3 = st.columns(3)
            bc1.markdown(f"**Original risk**  \n{risk_badge(orig_risk_lbl)}", unsafe_allow_html=True)
            bc2.markdown(f"**Optimized risk**  \n{risk_badge(opt_risk_lbl)}", unsafe_allow_html=True)
            # Use smooth domain score reduction — classifier P(High) is always hard 0 or 1
            score_red = orig_domain - opt_domain
            bc3.metric("Risk score reduced by", f"{score_red:.1f} pts",
                       delta=f"-{score_red:.1f}", delta_color="inverse")

            st.divider()
            st.subheader("Gradient descent convergence")
            # loss_hist contains domain_risk_score values (0-100), not probabilities
            loss_df = pd.DataFrame({
                "Iteration":  list(range(len(loss_hist))),
                "Risk score": [round(v, 2) for v in loss_hist]
            })
            fig_loss = px.line(loss_df, x="Iteration", y="Risk score",
                               color_discrete_sequence=["#e74c3c"])
            fig_loss.add_hline(y=loss_hist[-1], line_dash="dash", line_color="#27ae60",
                               annotation_text=f"Converged at {loss_hist[-1]:.1f}")
            fig_loss.update_layout(height=280, margin=dict(t=10, b=10),
                                   yaxis_title="Domain risk score (0–100)")
            st.plotly_chart(fig_loss, use_container_width=True)

            st.divider()
            st.subheader("Optimal parameter values found")
            LABELS = {
                "land_acquisition_pct":  ("Land acquisition",  "%",   base_vals_gd["land_acquisition_pct"]),
                "env_clearance_pct":     ("Env. clearance",    "%",   base_vals_gd["env_clearance_pct"]),
                "funding_released_pct":  ("Funding released",  "%",   base_vals_gd["funding_released_pct"]),
                "timeline_buffer_mo":    ("Timeline buffer",   " mo", base_vals_gd["timeline_buffer_mo"]),
                "contractor_rating":     ("Contractor rating", "/5",  base_vals_gd["contractor_rating"]),
            }
            rows = []
            for key, (label, unit, original) in LABELS.items():
                opt_val = opt_params[key]
                change  = opt_val - original
                rows.append({
                    "Parameter": label,
                    "Current":   f"{original:.1f}{unit}",
                    "Optimal":   f"{opt_val:.1f}{unit}",
                    "Change":    f"{'+' if change >= 0 else ''}{change:.1f}{unit}",
                    "Direction": "↑ Increase" if change > 0.5 else ("↓ Decrease" if change < -0.5 else "→ No change"),
                })
            param_df = pd.DataFrame(rows)
            st.dataframe(param_df, use_container_width=True, hide_index=True)

            st.divider()
            st.subheader("Parameter trajectories during optimization")
            fig_params = go.Figure()
            colors = ["#3498db","#2ecc71","#e67e22","#9b59b6","#e74c3c"]
            for i, (key, vals_hist) in enumerate(param_hist.items()):
                label = LABELS[key][0]
                fig_params.add_trace(go.Scatter(
                    x=list(range(len(vals_hist))),
                    y=[round(v, 2) for v in vals_hist],
                    name=label, mode="lines",
                    line=dict(color=colors[i % len(colors)], width=2)
                ))
            fig_params.update_layout(
                height=300, margin=dict(t=10, b=10),
                xaxis_title="Iteration", yaxis_title="Parameter value",
                legend=dict(orientation="h", yanchor="bottom", y=1.02)
            )
            st.plotly_chart(fig_params, use_container_width=True)

            st.divider()
            st.subheader("Optimal intervention plan")
            for key, (label, unit, original) in LABELS.items():
                change = opt_params[key] - original
                if change > 0.5:
                    st.success(f"✅ **{label}**: Increase from {original:.1f}{unit} → {opt_params[key]:.1f}{unit}")
                elif change < -0.5:
                    st.warning(f"🟡 **{label}**: Reduce from {original:.1f}{unit} → {opt_params[key]:.1f}{unit}")
                else:
                    st.info(f"ℹ️ **{label}**: No significant change needed ({original:.1f}{unit})")
        else:
            st.info("Select a project above and click **Run Gradient Descent (Full Trace)** to visualise the full optimisation path.")


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE — CONTRACTOR PROFILES
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "👷 Contractor Profiles":
    st.title("👷 Contractor Performance Profiles")

    c1,c2,c3 = st.columns(3)
    c1.metric("Contractors tracked", len(CONTRACTORS_META))
    c2.metric("High-risk vendors",   len(CONTRACTORS_META[CONTRACTORS_META.rating < 3.0]))
    c3.metric("Avg. rating",         f"{CONTRACTORS_META['rating'].mean():.2f}/5.0")

    st.subheader("Performance radar comparison")
    fig = go.Figure()
    cats = ["On-time delivery","Budget adherence","Quality score"]
    for _, row in CONTRACTORS_META.iterrows():
        rc = "#27ae60" if row.rating >= 4.0 else ("#e67e22" if row.rating >= 3.0 else "#e74c3c")
        fig.add_trace(go.Scatterpolar(
            r=[row.ontime, row.budget_adh, row.quality, row.ontime],
            theta=cats+[cats[0]], fill="toself",
            name=row["name"], line_color=rc, opacity=0.65
        ))
    fig.update_layout(polar=dict(radialaxis=dict(visible=True,range=[0,100])), height=400)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Individual profiles")
    for _, row in CONTRACTORS_META.iterrows():
        rl = "Low" if row.rating >= 4.0 else ("Medium" if row.rating >= 3.0 else "High")
        with st.expander(f"{row['name']}  ·  {row.rating}/5.0  [{rl} risk]"):
            e1,e2,e3,e4 = st.columns(4)
            e1.metric("On-time",  f"{row.ontime}%")
            e2.metric("Budget",   f"{row.budget_adh}%")
            e3.metric("Quality",  f"{row.quality}%")
            e4.metric("Projects", row.projects)
            bdf = pd.DataFrame({"Metric":["On-time","Budget","Quality"],
                                 "Score":[row.ontime, row.budget_adh, row.quality]})
            fig = px.bar(bdf, x="Metric", y="Score", color="Score",
                         color_continuous_scale=["#e74c3c","#f39c12","#2ecc71"],
                         range_y=[0,100], text="Score")
            fig.update_layout(height=200, margin=dict(t=10,b=10),
                               coloraxis_showscale=False, yaxis_title=None)
            fig.update_traces(textposition="outside")
            st.plotly_chart(fig, use_container_width=True)
            if rl == "High":     st.error("⚠️ Do not assign to critical projects without enhanced monitoring.")
            elif rl == "Medium": st.warning("🟡 Use milestone-based payments and monthly reviews.")
            else:                st.success("✅ Reliable. Suitable for high-value assignments.")


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE — ADD NEW PROJECT
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "➕ Add New Project":
    st.title("➕ Add New Project")
    st.caption("Pre-sanction AI screening — catch risk before public funds are committed.")

    fc1,fc2 = st.columns(2)
    name  = fc1.text_input("Project name", placeholder="e.g. NH-66 Coastal Highway")
    ptype = fc2.selectbox("Type", ["Highway","Metro Rail","Bridge","Urban Road","Flyover","Tunnel","Port","Airport"])

    fc3,fc4 = st.columns(2)
    state    = fc3.selectbox("State", ["Maharashtra","Karnataka","Delhi","Tamil Nadu","Uttar Pradesh",
                                        "Telangana","Gujarat","Rajasthan","West Bengal","Punjab","Kerala","Bihar"])
    ministry = fc4.selectbox("Ministry", ["MoRTH","CPWD","NHAI","State PWD","DMRC","AAI","MoPSW"])

    fc5,fc6 = st.columns(2)
    budget = fc5.number_input("Sanctioned budget (₹ Cr)", 100, 200000, 5000, step=100)
    dur    = fc6.number_input("Planned duration (months)", 6, 120, 36)

    rc1,rc2 = st.columns(2)
    land = rc1.slider("Land acquisition (%)",        0, 100, 50)
    env  = rc2.slider("Environmental clearance (%)", 0, 100, 60)

    rc3,rc4 = st.columns(2)
    cr  = rc3.slider("Contractor rating",          1.0, 5.0, 3.5, step=0.1)
    buf = rc4.slider("Timeline buffer (months)",   0, 24, 6)

    rc5,rc6 = st.columns(2)
    fund = rc5.slider("Funding released (%)",  0, 100, 70)
    rev  = rc6.slider("Expected revisions",    0,   5,  1)

    st.markdown("")
    predict_btn = st.button("🔮 Predict Risk", use_container_width=True, type="primary")

    if predict_btn:
        if not name.strip():
            st.error("Please enter a project name above before predicting.")
            st.session_state.pop("new_proj_result", None)
        else:
            input_vals = {
                "budget_utilised_pct":  20.0,
                "land_acquisition_pct": float(land),
                "contractor_rating":    float(cr),
                "num_past_delays":      0.0,
                "timeline_buffer_mo":   float(buf),
                "env_clearance_pct":    float(env),
                "revision_count":       float(rev),
                "funding_released_pct": float(fund),
                "elapsed_pct":          0.0,
                "planned_duration_mo":  float(dur),
            }
            rl, probs = predict(model, le, input_vals)
            st.session_state["new_proj_result"] = {
                "name": name, "rl": rl, "probs": probs,
                "land": land, "env": env, "cr": cr, "buf": buf, "fund": fund,
            }

    if "new_proj_result" in st.session_state:
        res   = st.session_state["new_proj_result"]
        rl    = res["rl"]
        probs = res["probs"]
        land  = res["land"]
        env   = res["env"]
        cr    = res["cr"]
        buf   = res["buf"]
        fund  = res["fund"]

        st.divider()
        st.subheader(f"Risk assessment: {res['name']}")

        r1, r2, r3 = st.columns(3)
        r1.markdown(f"**Predicted risk**  \n{risk_badge(rl)}", unsafe_allow_html=True)
        r2.metric("High probability",   f"{probs.get('High',   0):.1f}%")
        r3.metric("Medium probability", f"{probs.get('Medium', 0):.1f}%")

        st.divider()
        st.markdown("**Probability breakdown**")
        for lvl in ["High", "Medium", "Low"]:
            v = probs.get(lvl, 0)
            st.markdown(f"`{lvl:6s}` {v:.1f}%")
            st.progress(int(v))

        recos = []
        if land < 60:  recos.append("Ensure land acquisition ≥80% before commencement")
        if env  < 60:  recos.append("Obtain all clearances before tender award")
        if cr   < 3.0: recos.append("Select contractor with rating ≥3.5")
        if buf  < 4:   recos.append("Add minimum 6-month timeline buffer")
        if fund < 60:  recos.append("Secure full funding commitment before start")

        st.divider()
        if recos:
            reco_text = "\n".join(f"- {rec}" for rec in recos)
            st.warning(f"**Pre-sanction recommendations:**\n{reco_text}")
        else:
            st.success("✅ Parameters look healthy. Proceed with standard monitoring.")
