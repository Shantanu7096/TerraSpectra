import streamlit as st
import numpy as np
import pandas as pd
import pydeck as pdk
import plotly.graph_objects as go
import requests
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

st.set_page_config(
    page_title="TerraSpectra | Field Intelligence Platform",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- COMMERCIAL AGRONOMY THEME (FIELDVIEW / EOSDA STYLE) ---
st.markdown("""
<style>
    /* Hide default Streamlit header/footer clutter */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Clean daylight background */
    .stApp {
        background-color: #F3F6F4;
        color: #1E293B;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 1.5rem;
        max-width: 1440px;
    }

    /* Top Brand Bar */
    .top-navbar {
        background: linear-gradient(90deg, #143626 0%, #1F4E38 100%);
        padding: 14px 24px;
        border-radius: 10px;
        color: white;
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 16px;
        box-shadow: 0 2px 8px rgba(20, 54, 38, 0.15);
    }
    .brand-title {
        font-size: 1.35rem;
        font-weight: 700;
        letter-spacing: -0.3px;
        margin: 0;
    }
    .brand-sub {
        font-size: 0.82rem;
        color: #A7F3D0;
        margin: 0;
    }
    .status-pill {
        background: rgba(255,255,255,0.14);
        border: 1px solid rgba(167, 243, 208, 0.35);
        padding: 5px 12px;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 600;
        color: #ECFDF5;
    }

    /* Custom KPI Cards */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 16px 18px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    .kpi-label {
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        color: #64748B;
        margin-bottom: 4px;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.2;
    }
    .kpi-badge-ok {
        display: inline-block;
        margin-top: 6px;
        font-size: 0.75rem;
        font-weight: 600;
        color: #15803D;
        background: #DCFCE7;
        padding: 2px 8px;
        border-radius: 4px;
    }
    .kpi-badge-warn {
        display: inline-block;
        margin-top: 6px;
        font-size: 0.75rem;
        font-weight: 600;
        color: #B91C1C;
        background: #FEE2E2;
        padding: 2px 8px;
        border-radius: 4px;
    }

    /* Section Panels */
    .panel-header {
        font-size: 0.95rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 8px;
        padding-bottom: 6px;
        border-bottom: 2px solid #E2E8F0;
    }
</style>
""", unsafe_allow_html=True)

# --- TOP NAVIGATION HEADER ---
st.markdown("""
<div class="top-navbar">
    <div>
        <p class="brand-title">🌱 TerraSpectra Field Intelligence</p>
        <p class="brand-sub">Hyperspectral Crop Stress & Pre-Symptomatic Blight Monitoring (224 Bands • 400–2500 nm)</p>
    </div>
    <div class="status-pill">● SENSOR: HYPERION-L1R | MODEL: 3D-CNN + ViT</div>
</div>
""", unsafe_allow_html=True)

# --- TOP CONTROL RIBBON (Replaces generic sidebar) ---
ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([2.2, 2.2, 2.0, 1.4])
with ctrl1:
    field_sector = st.selectbox(
        "Active Farm Sector",
        ["Sector A-04: North Irrigated Plot (mock_hyperspectral.h5)", "Sector B-11: East Valley Block"],
        label_visibility="visible"
    )
    target_file = "mock_hyperspectral.h5"

with ctrl2:
    timeline_week = st.select_slider(
        "Satellite Pass Timeline (Progression)",
        options=["Week -3 (Baseline)", "Week -2 (Early Shift)", "Week -1 (Latent Stress)", "Current Pass (Alert)"],
        value="Current Pass (Alert)"
    )

with ctrl3:
    confidence_thresh = st.slider("Stress Alert Threshold", 0.10, 0.90, 0.45, step=0.05)

with ctrl4:
    st.markdown("<div style='height: 27px;'></div>", unsafe_allow_html=True)
    run_scan = st.button("▶ Run Field Scan", type="primary", use_container_width=True)

# --- INFERENCE EXECUTION (API with seamless local fallback) ---
def run_inference(file_path: str):
    api_url = "http://127.0.0.1:8000/predict_raster"
    try:
        res = requests.post(api_url, json={"file_path": file_path, "stride": 8, "patch_size": 9}, timeout=3)
        if res.status_code == 200:
            return res.json()
    except Exception:
        pass
    # Fallback to direct model execution if FastAPI server isn't running separately
    from api.app import predict_raster, PredictionRequest
    return predict_raster(PredictionRequest(file_path=file_path, stride=8, patch_size=9))

if run_scan or "results" not in st.session_state:
    if os.path.exists(target_file):
        with st.spinner("Ingesting 224-band cube, running PCA & 3D-CNN+ViT inference..."):
            st.session_state["results"] = run_inference(target_file)
    else:
        st.error(f"Dataset '{target_file}' not found. Run `python run_demo.py` once to generate the sample field cube.")
        st.stop()

results = st.session_state["results"]
base_grid = np.array(results["risk_grid"])

# Simulate temporal progression based on timeline slider
timeline_scale = {
    "Week -3 (Baseline)": 0.25,
    "Week -2 (Early Shift)": 0.55,
    "Week -1 (Latent Stress)": 0.80,
    "Current Pass (Alert)": 1.00
}[timeline_week]

risk_grid = np.clip(base_grid * timeline_scale, 0.0, 1.0)
h, w = risk_grid.shape
total_acres = round((h * w) * 0.05, 1)
flagged_pixels = int(np.sum(risk_grid >= confidence_thresh))
affected_acres = round(flagged_pixels * 0.05, 1)
risk_pct = round((affected_acres / total_acres) * 100, 1)

# --- ROW 1: EXECUTIVE AGRONOMY KPI CARDS ---
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Surveyed Field Area</div>
        <div class="kpi-value">{total_acres} ac</div>
        <span class="kpi-badge-ok">100% Cloud-Free Pass</span>
    </div>
    """, unsafe_allow_html=True)

with k2:
    badge_cls = "kpi-badge-warn" if affected_acres > 0 else "kpi-badge-ok"
    badge_txt = f"Requires Targeted Spray" if affected_acres > 0 else "No Stress Detected"
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Flagged Stress Zone</div>
        <div class="kpi-value">{affected_acres} ac</div>
        <span class="{badge_cls}">{badge_txt}</span>
    </div>
    """, unsafe_allow_html=True)

with k3:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Canopy Anomaly Index</div>
        <div class="kpi-value">{risk_pct}%</div>
        <span class="kpi-badge-warn">NIR Chlorophyll Drop</span>
    </div>
    """, unsafe_allow_html=True)

with k4:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Lead Time Advantage</div>
        <div class="kpi-value">~21 Days</div>
        <span class="kpi-badge-ok">Pre-Visual Detection</span>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

# --- ROW 2: SPLIT WORKSPACE (LEFT: SATELLITE GIS MAP | RIGHT: SPECTRAL INSPECTOR) ---
map_col, inspector_col = st.columns([1.45, 1.0], gap="medium")

BASE_LAT = 16.7050
BASE_LON = 74.2433

with map_col:
    st.markdown('<div class="panel-header">🛰️ Aerial Satellite Map & Chlorophyll Stress Overlay</div>', unsafe_allow_html=True)
    
    # Build polygon grid cells so they sit flush like real GIS raster tiles
    cell_lat = 0.00018
    cell_lon = 0.00018
    polygons = []

    for i in range(0, h, 2):
        for j in range(0, w, 2):
            score = float(risk_grid[i, j])
            lat0 = BASE_LAT + (i - h / 2) * cell_lat
            lon0 = BASE_LON + (j - w / 2) * cell_lon
            lat1 = lat0 + cell_lat * 1.95
            lon1 = lon0 + cell_lon * 1.95

            if score >= confidence_thresh:
                # High Risk: Crimson
                fill = [220, 38, 38, 175]
                status = "High Blight Risk"
            elif score >= confidence_thresh * 0.65:
                # Moderate/Watch: Amber
                fill = [245, 158, 11, 145]
                status = "Early Chlorophyll Watch"
            else:
                # Healthy: Lush Green
                fill = [22, 163, 74, 95]
                status = "Healthy Canopy"

            polygons.append({
                "polygon": [[lon0, lat0], [lon1, lat0], [lon1, lat1], [lon0, lat1]],
                "risk": round(score, 3),
                "status": status,
                "fill": fill
            })

    df_poly = pd.DataFrame(polygons)

    # Real Satellite Imagery Basemap (Esri World Imagery - no API key needed)
    satellite_basemap = pdk.Layer(
        "TileLayer",
        data="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        min_zoom=0,
        max_zoom=19,
        tile_size=256,
    )

    grid_layer = pdk.Layer(
        "PolygonLayer",
        data=df_poly,
        get_polygon="polygon",
        get_fill_color="fill",
        get_line_color=[255, 255, 255, 45],
        line_width_min_pixels=1,
        pickable=True,
        auto_highlight=True,
    )

    view_state = pdk.ViewState(latitude=BASE_LAT, longitude=BASE_LON, zoom=14.6, pitch=0)
    st.pydeck_chart(
        pdk.Deck(
            layers=[satellite_basemap, grid_layer],
            initial_view_state=view_state,
            tooltip={"text": "Zone Status: {status}\nStress Probability: {risk}"}
        ),
        use_container_width=True
    )

    # Clean Horizontal Map Legend
    st.markdown("""
    <div style="display:flex; gap:20px; background:#FFFFFF; padding:8px 14px; border-radius:8px; border:1px solid #E2E8F0; font-size:0.8rem;">
        <span><b style="color:#16A34A;">■</b> Healthy Canopy (< Watch)</span>
        <span><b style="color:#D97706;">■</b> Early Chlorophyll Shift (Watch)</span>
        <span><b style="color:#DC2626;">■</b> Pre-Symptomatic Blight Alert</span>
    </div>
    """, unsafe_allow_html=True)

with inspector_col:
    st.markdown('<div class="panel-header">📈 Hyperspectral Signature & Prescription</div>', unsafe_allow_html=True)
    
    # Interactive Plotly Spectral Curve
    wavelengths = np.linspace(400, 2500, 224)
    healthy_ref = np.exp(-((wavelengths - 850) / 250) ** 2) * 0.6 + 0.1
    stressed_ref = healthy_ref.copy()
    stressed_ref[50:110] *= (1.0 - 0.28 * timeline_scale)

    fig = go.Figure()
    # Highlight Red-Edge / NIR Diagnostic Band (700nm - 1350nm)
    fig.add_vrect(
        x0=700, x1=1350,
        fillcolor="rgba(220, 38, 38, 0.08)", line_width=0,
        annotation_text="NIR Diagnostic Window", annotation_position="top left",
        annotation_font_size=10, annotation_font_color="#991B1B"
    )
    fig.add_trace(go.Scatter(
        x=wavelengths, y=healthy_ref,
        mode="lines", name="Healthy Crop Reference",
        line=dict(color="#15803D", width=2.5)
    ))
    fig.add_trace(go.Scatter(
        x=wavelengths, y=stressed_ref,
        mode="lines", name="Detected Zone Signature",
        line=dict(color="#DC2626", width=2.5, dash="dash")
    ))

    fig.update_layout(
        height=275,
        margin=dict(l=10, r=10, t=25, b=10),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        xaxis_title="Wavelength (nm)",
        yaxis_title="Surface Reflectance",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        font=dict(size=11, color="#334155")
    )
    st.plotly_chart(fig, use_container_width=True)

    # Variable-Rate Prescription Box (Agronomy Action Card)
    st.markdown(f"""
    <div style="background:#FFFFFF; border:1px solid #E2E8F0; border-left:4px solid #15803D; border-radius:8px; padding:12px 14px; font-size:0.85rem;">
        <div style="font-weight:700; color:#14532D; margin-bottom:6px;">📋 Variable-Rate Field Prescription</div>
        <div style="color:#334155; line-height:1.5;">
            • <b>Target Coordinates:</b> {BASE_LAT:.4f}° N, {BASE_LON:.4f}° E<br>
            • <b>Spray Coverage:</b> {affected_acres} acres ({round(100 - risk_pct, 1)}% chemical savings vs. blanket spray)<br>
            • <b>Recommended Input:</b> Preventative Copper / Bio-Fungicide foliar mist<br>
            • <b>Intervention Window:</b> Within 72 hours (before necrotic lesions appear)
        </div>
    </div>
    """, unsafe_allow_html=True)