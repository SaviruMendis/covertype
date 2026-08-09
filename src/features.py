"""
Turns the friendly form inputs collected in the Streamlit app into the exact feature
vector the trained model expects: raw variables + the 4 engineered variables from the
source notebook, one-hot encoded Wilderness Area / Soil Type, reindexed to the model's
saved feature order.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Fallback feature order, used only if metadata.json is missing (see model_io.py).
# This is exactly the 40-feature set selected as "best low-variable model" in the
# source notebook (top-40 by permutation importance, within tolerance of the
# 58-feature baseline's macro-F1).
DEFAULT_FEATURE_ORDER = [
    "Elevation", "Horizontal_Distance_To_Roadways", "Horizontal_Distance_To_Fire_Points",
    "Wilderness_Area1", "Soil_Type40", "Vertical_Distance_To_Hydrology",
    "Horizontal_Distance_To_Hydrology", "Euclidean_Distance_To_Hydrology", "Aspect_cos",
    "Hillshade_9am", "Soil_Type39", "Soil_Type7", "Soil_Type29", "Slope", "Hillshade_3pm",
    "Soil_Type30", "Hillshade_Noon", "Hillshade_mean", "Soil_Type3", "Soil_Type10",
    "Soil_Type28", "Soil_Type8", "Aspect", "Soil_Type1", "Soil_Type20", "Soil_Type19",
    "Aspect_sin", "Wilderness_Area3", "Soil_Type9", "Soil_Type36", "Soil_Type21",
    "Soil_Type35", "Soil_Type38", "Soil_Type17", "Soil_Type26", "Soil_Type14",
    "Soil_Type11", "Soil_Type27", "Soil_Type37", "Soil_Type13",
]


def build_feature_vector(raw: dict, feature_order: list[str]) -> pd.DataFrame:
    """
    raw must contain:
      elevation, aspect, slope,
      horizontal_distance_to_hydrology, vertical_distance_to_hydrology,
      horizontal_distance_to_roadways, horizontal_distance_to_fire_points,
      hillshade_9am, hillshade_noon, hillshade_3pm,
      wilderness_area (int 1-4), soil_type (int 1-40)

    Returns a single-row DataFrame with exactly `feature_order` columns, in that order,
    ready to pass to model.predict / model.predict_proba.
    """
    row: dict[str, float] = {}

    row["Elevation"] = float(raw["elevation"])
    row["Aspect"] = float(raw["aspect"])
    row["Slope"] = float(raw["slope"])
    row["Horizontal_Distance_To_Hydrology"] = float(raw["horizontal_distance_to_hydrology"])
    row["Vertical_Distance_To_Hydrology"] = float(raw["vertical_distance_to_hydrology"])
    row["Horizontal_Distance_To_Roadways"] = float(raw["horizontal_distance_to_roadways"])
    row["Hillshade_9am"] = float(raw["hillshade_9am"])
    row["Hillshade_Noon"] = float(raw["hillshade_noon"])
    row["Hillshade_3pm"] = float(raw["hillshade_3pm"])
    row["Horizontal_Distance_To_Fire_Points"] = float(raw["horizontal_distance_to_fire_points"])

    # Engineered features - identical formulas to the training notebook
    row["Euclidean_Distance_To_Hydrology"] = float(np.sqrt(
        row["Horizontal_Distance_To_Hydrology"] ** 2 + row["Vertical_Distance_To_Hydrology"] ** 2
    ))
    rad = np.deg2rad(row["Aspect"])
    row["Aspect_sin"] = float(np.sin(rad))
    row["Aspect_cos"] = float(np.cos(rad))
    row["Hillshade_mean"] = float(np.mean(
        [row["Hillshade_9am"], row["Hillshade_Noon"], row["Hillshade_3pm"]]
    ))

    # One-hot Wilderness Area (1-4) and Soil Type (1-40). Any category not present in
    # feature_order simply contributes no columns below (see reindex), which mirrors
    # real training rows where the "dropped" categories are also all-zero.
    wilderness_area = int(raw["wilderness_area"])
    for i in range(1, 5):
        row[f"Wilderness_Area{i}"] = 1 if wilderness_area == i else 0

    soil_type = int(raw["soil_type"])
    for i in range(1, 41):
        row[f"Soil_Type{i}"] = 1 if soil_type == i else 0

    full = pd.Series(row)
    vec = full.reindex(feature_order).fillna(0)
    return pd.DataFrame([vec], columns=feature_order)
