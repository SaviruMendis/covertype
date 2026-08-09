"""Loads the trained model and its metadata (feature list, metrics, hyperparameters)."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import streamlit as st

from .features import DEFAULT_FEATURE_ORDER

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
MODEL_PATH = MODEL_DIR / "covertype_hgb_weighted_best_low_var.joblib"
METADATA_PATH = MODEL_DIR / "covertype_hgb_weighted_best_low_var_metadata.json"


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    if not MODEL_PATH.exists():
        st.error(
            f"Model file not found at `{MODEL_PATH}`.\n\n"
            "Download `covertype_hgb_weighted_best_low_var.joblib` from your Colab "
            "notebook's outputs and place it in the `model/` folder (see README.md)."
        )
        st.stop()
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_metadata() -> dict:
    if METADATA_PATH.exists():
        with open(METADATA_PATH) as f:
            meta = json.load(f)
        meta.setdefault("features", DEFAULT_FEATURE_ORDER)
        return meta
    # Fallback so the app still runs if only the .joblib was copied over
    return {
        "features": DEFAULT_FEATURE_ORDER,
        "n_features": len(DEFAULT_FEATURE_ORDER),
        "class_weight": "balanced",
        "hyperparameters": {
            "learning_rate": 0.1, "max_iter": 300, "max_leaf_nodes": 127,
            "min_samples_leaf": 50, "l2_regularization": 1.0,
        },
        "test_macro_f1": None,
        "test_accuracy": None,
        "test_balanced_accuracy": None,
    }
