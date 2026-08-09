"""
Forest Cover Type Predictor
Streamlit front-end for the class-weighted HistGradientBoosting model trained in
covertype_hgb_weighted_topN_features.ipynb (top-40-feature, low-variable model).

Run with:  streamlit run app.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.features import build_feature_vector
from src.model_io import load_metadata, load_model
from src.soil_types import (
    COVER_TYPE_COLORS,
    COVER_TYPE_ICONS,
    COVER_TYPE_LABELS,
    SOIL_TYPE_LABELS,
    WILDERNESS_AREA_LABELS,
)

# --------------------------------------------------------------------------------------
# Page config
# --------------------------------------------------------------------------------------
st.set_page_config(
    page_title="Forest Cover Type Predictor",
    page_icon="\U0001F332",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------------------
# Design tokens + CSS
# --------------------------------------------------------------------------------------
COLOR_BG = "#F6F3EC"
COLOR_SURFACE = "#FFFFFF"
COLOR_INK = "#22301F"
COLOR_MUTED = "#6B7566"
COLOR_FOREST = "#1B4332"
COLOR_PINE = "#40916C"
COLOR_AMBER = "#BC6C25"
COLOR_BORDER = "#4B4944"

st.markdown(
    f"""
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=Work+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@500&display=swap" rel="stylesheet">
    <style>
        html, body, [class*="css"] {{
            font-family: 'Work Sans', sans-serif;
            color: {COLOR_INK};
        }}
        .stApp {{
            background-color: {COLOR_BG};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {COLOR_FOREST};
        }}
        section[data-testid="stSidebar"] * {{
            color: #EDEBD8 !important;
        }}
        section[data-testid="stSidebar"] hr {{
            border-color: rgba(237,235,216,0.25);
        }}

        /* Hero */
        .hero-wrap {{
            position: relative;
            padding: 2.1rem 2.4rem;
            margin-bottom: 1.6rem;
            background: linear-gradient(135deg, #1B4332 0%, #2D6A4F 100%);
            border-radius: 18px;
            overflow: hidden;
        }}
        .hero-eyebrow {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.72rem;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: #B7D9C6;
            margin-bottom: 0.5rem;
        }}
        .hero-title {{
            font-family: 'Fraunces', serif;
            font-weight: 600;
            font-size: 2.35rem;
            color: #FFFFFF;
            line-height: 1.1;
            margin-bottom: 0.55rem;
        }}
        .hero-sub {{
            font-size: 0.98rem;
            color: #D7E8DC;
            max-width: 640px;
            line-height: 1.5;
        }}

        /* Section card */
        .section-card {{
            background: {COLOR_SURFACE};
            border: 1px solid {COLOR_BORDER};
            border-radius: 14px;
            padding: 1.3rem 1.5rem 0.6rem 1.5rem;
            margin-bottom: 1.1rem;
        }}
        .section-eyebrow {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.7rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: {COLOR_AMBER};
            font-weight: 600;
            margin-bottom: 0.15rem;
        }}
        .section-title {{
            font-family: 'Fraunces', serif;
            font-size: 1.18rem;
            font-weight: 600;
            color: {COLOR_FOREST};
            margin-bottom: 0.7rem;
        }}

        /* Buttons */
        div[data-testid="stFormSubmitButton"] button {{
            background-color: {COLOR_AMBER};
            color: white;
            border: none;
            border-radius: 10px;
            padding: 0.6rem 1.6rem;
            font-weight: 600;
            letter-spacing: 0.02em;
        }}
        div[data-testid="stFormSubmitButton"] button:hover {{
            background-color: #A85A1D;
            color: white;
        }}

        /* Result card */
        .result-card {{
            background: {COLOR_SURFACE};
            border: 1px solid {COLOR_BORDER};
            border-radius: 16px;
            padding: 1.6rem 1.8rem;
            display: flex;
            align-items: center;
            gap: 1.3rem;
            margin-bottom: 1.1rem;
        }}
        .result-icon {{
            font-size: 2.6rem;
            line-height: 1;
        }}
        .result-eyebrow {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.7rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: {COLOR_MUTED};
            margin-bottom: 0.2rem;
        }}
        .result-title {{
            font-family: 'Fraunces', serif;
            font-size: 1.7rem;
            font-weight: 600;
            margin-bottom: 0.1rem;
        }}
        .result-conf {{
            font-size: 0.92rem;
            color: {COLOR_MUTED};
        }}

        /* Metric chips in sidebar */
        .chip-row {{ display: flex; gap: 0.5rem; flex-wrap: wrap; margin-top: 0.3rem; }}
        .chip {{
            background: rgba(255,255,255,0.1);
            border: 1px solid rgba(255,255,255,0.18);
            border-radius: 999px;
            padding: 0.3rem 0.75rem;
            font-size: 0.78rem;
        }}
        .chip b {{ color: #FFFFFF; }}

        /* Hyperparameters expander */
        div[data-testid="stExpander"] {{
            background-color: #12352B !important;
            border: 1px solid #1B4332 !important;
            border-radius: 10px !important;
        }}

        div[data-testid="stExpander"] summary {{
            background-color: #12352B !important;
        }}
        
        div[data-testid="stExpander"] summary p {{
            color: #FFFFFF !important;
        }}

        footer {{visibility: hidden;}}
        #MainMenu {{visibility: hidden;}}
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------------------
# Load model + metadata
# --------------------------------------------------------------------------------------
model = load_model()
meta = load_metadata()
FEATURE_ORDER = meta["features"]

# --------------------------------------------------------------------------------------
# Sidebar - model dossier
# --------------------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### \U0001F332 Model dossier")
    st.markdown(
        f"""
        **Algorithm** &nbsp;HistGradientBoosting
        **Class weighting** &nbsp;balanced
        **Input variables** &nbsp;{meta.get('n_features', len(FEATURE_ORDER))}
        &nbsp;(reduced from 58 by permutation importance)
        """
    )

    acc = meta.get("test_accuracy")
    f1 = meta.get("test_macro_f1")
    bacc = meta.get("test_balanced_accuracy")
    if acc is not None:
        st.markdown(
            f"""
            <div class="chip-row">
                <div class="chip">Test accuracy <b>{acc:.1%}</b></div>
                <div class="chip">Macro-F1 <b>{f1:.3f}</b></div>
                <div class="chip">Balanced acc. <b>{bacc:.1%}</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    with st.expander("Hyperparameters"):
        for k, v in meta.get("hyperparameters", {}).items():
            st.markdown(f"- **{k}** = **{v}**")

    st.markdown("---")
    st.markdown(
        "Trained on the [UCI Covertype dataset](https://archive.ics.uci.edu/dataset/31/covertype) "
        "(581,012 30x30m forest cells, Roosevelt National Forest, Colorado)."
    )
    st.caption("This is a demo of a statistical model, not a substitute for field survey or forestry expertise.")

# --------------------------------------------------------------------------------------
# Hero
# --------------------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-wrap">
        <div class="hero-eyebrow">Cartographic variables &rarr; cover type</div>
        <div class="hero-title">Forest Cover Type Predictor</div>
        <div class="hero-sub">
            Enter the terrain, hydrology, sunlight, and location readings for a 30 x 30 m
            cell and the model predicts which of seven forest cover types is most likely
            to grow there.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------------------
# Input form
# --------------------------------------------------------------------------------------
left, right = st.columns(2, gap="large")

with st.form("prediction_form"):
    with left:
        st.markdown(
            '<div class="section-card"><div class="section-eyebrow">Terrain</div>'
            '<div class="section-title">Elevation & shape of the land</div>',
            unsafe_allow_html=True,
        )
        elevation = st.slider("Elevation (m)", 1800, 3900, 2900, step=10)
        aspect = st.slider("Aspect - compass direction the slope faces (deg)", 0, 360, 180, step=1)
        slope = st.slider("Slope (deg)", 0, 66, 12, step=1)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown(
            '<div class="section-card"><div class="section-eyebrow">Hydrology</div>'
            '<div class="section-title">Distance to nearest surface water</div>',
            unsafe_allow_html=True,
        )
        h_hydro = st.number_input("Horizontal distance to water (m)", 0, 1400, 220, step=10)
        v_hydro = st.number_input("Vertical distance to water (m, negative = below)", -180, 700, 30, step=5)
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown(
            '<div class="section-card"><div class="section-eyebrow">Sunlight exposure</div>'
            '<div class="section-title">Hillshade index (0-255)</div>',
            unsafe_allow_html=True,
        )
        hs_9am = st.slider("Hillshade at 9am", 0, 255, 215, step=1)
        hs_noon = st.slider("Hillshade at noon", 0, 255, 225, step=1)
        hs_3pm = st.slider("Hillshade at 3pm", 0, 255, 140, step=1)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown(
            '<div class="section-card"><div class="section-eyebrow">Access & fire history</div>'
            '<div class="section-title">Distance to infrastructure</div>',
            unsafe_allow_html=True,
        )
        h_road = st.number_input("Horizontal distance to nearest roadway (m)", 0, 7200, 1500, step=50)
        h_fire = st.number_input("Horizontal distance to nearest wildfire ignition point (m)", 0, 7200, 1500, step=50)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(
        '<div class="section-card"><div class="section-eyebrow">Location</div>'
        '<div class="section-title">Wilderness area & soil type</div>',
        unsafe_allow_html=True,
    )
    loc_col1, loc_col2 = st.columns(2)
    with loc_col1:
        wilderness_label = st.selectbox(
            "Wilderness area", options=list(WILDERNESS_AREA_LABELS.values()), index=0
        )
        wilderness_area = int(wilderness_label.split(" - ")[0])
    with loc_col2:
        soil_label = st.selectbox(
            "Soil type", options=list(SOIL_TYPE_LABELS.values()), index=39
        )
        soil_type = int(soil_label.split(" - ")[0])
    st.markdown("</div>", unsafe_allow_html=True)

    submitted = st.form_submit_button("Predict cover type", use_container_width=False)

# --------------------------------------------------------------------------------------
# Prediction + results
# --------------------------------------------------------------------------------------
if submitted:
    raw = dict(
        elevation=elevation, aspect=aspect, slope=slope,
        horizontal_distance_to_hydrology=h_hydro, vertical_distance_to_hydrology=v_hydro,
        horizontal_distance_to_roadways=h_road, horizontal_distance_to_fire_points=h_fire,
        hillshade_9am=hs_9am, hillshade_noon=hs_noon, hillshade_3pm=hs_3pm,
        wilderness_area=wilderness_area, soil_type=soil_type,
    )
    X = build_feature_vector(raw, FEATURE_ORDER)

    proba = model.predict_proba(X)[0]
    classes = model.classes_
    pred_class = int(classes[int(np.argmax(proba))])
    pred_conf = float(np.max(proba))

    label = COVER_TYPE_LABELS[pred_class]
    icon = COVER_TYPE_ICONS[pred_class]
    color = COVER_TYPE_COLORS[pred_class]

    st.markdown(
        f"""
        <div class="result-card" style="border-left: 6px solid {color};">
            <div class="result-icon">{icon}</div>
            <div>
                <div class="result-eyebrow">Predicted cover type</div>
                <div class="result-title" style="color:{color};">{label}</div>
                <div class="result-conf">Model confidence: <b>{pred_conf:.1%}</b></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    order = np.argsort(proba)[::-1]
    sorted_classes = [int(classes[i]) for i in order]
    sorted_proba = [float(proba[i]) for i in order]
    sorted_labels = [COVER_TYPE_LABELS[c] for c in sorted_classes]
    sorted_colors = [COVER_TYPE_COLORS[c] for c in sorted_classes]

    fig = go.Figure(
        go.Bar(
            x=sorted_proba[::-1],
            y=sorted_labels[::-1],
            orientation="h",
            marker=dict(color=sorted_colors[::-1]),
            text=[f"{p:.1%}" for p in sorted_proba[::-1]],
            textposition="outside",
            hovertemplate="%{y}: %{x:.1%}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text="Predicted probability by cover type", font=dict(family="Fraunces, serif", size=17, color=COLOR_FOREST)),
        xaxis=dict(title="Probability", tickformat=".0%", range=[0, max(sorted_proba) * 1.18]),
        yaxis=dict(title=""),
        plot_bgcolor=COLOR_SURFACE,
        paper_bgcolor=COLOR_SURFACE,
        font=dict(family="Work Sans, sans-serif", color=COLOR_INK),
        margin=dict(l=10, r=30, t=50, b=10),
        height=340,
    )
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Show the exact feature vector sent to the model"):
        st.dataframe(X.T.rename(columns={0: "value"}), use_container_width=True)
else:
    st.info("Fill in the readings above and click **Predict cover type** to run the model.")
