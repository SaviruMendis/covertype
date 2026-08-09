# Forest Cover Type Predictor - Streamlit App

A Streamlit front-end for the class-weighted `HistGradientBoostingClassifier` trained in
`covertype_hgb_weighted_topN_features.ipynb`. The deployed model is the notebook's
**"best low-variable" model: 40 input variables**, selected as the smallest feature set
whose validation macro-F1 was within tolerance of the full 58-feature model
(test macro-F1 = 0.927, test accuracy = 94.6%).

```
covertype-streamlit-app/
├── app.py                     # Streamlit app (run this)
├── requirements.txt
├── README.md
├── .streamlit/
│   └── config.toml            # app theme
├── src/
│   ├── __init__.py
│   ├── features.py            # raw form inputs -> model feature vector
│   ├── model_io.py            # cached model/metadata loading
│   └── soil_types.py          # Soil Type / Wilderness Area / Cover Type legends
└── model/
    ├── covertype_hgb_weighted_best_low_var.joblib          <- you add this
    └── covertype_hgb_weighted_best_low_var_metadata.json    <- you add this
```

## 1. Get the model files out of Colab

In the Colab notebook, **after** Section 10 ("Save the selected model and its feature
list") has run, both files exist in the Colab session's working directory. Download them
with:

```python
from google.colab import files
files.download("covertype_hgb_weighted_best_low_var.joblib")
files.download("covertype_hgb_weighted_best_low_var_metadata.json")
```

(Or open the Files pane on the left of Colab, find the two files, and use
Download from the "..." menu on each.)

Move both downloaded files into this project's `model/` folder, exactly as named above.
The app works from just the `.joblib`, but include the `.json` too — it carries the exact
feature order and the metrics shown in the sidebar, and without it the app falls back to a
hard-coded copy of the same 40-feature list.

## 2. Check your scikit-learn version matches

`joblib`/`pickle` model files are tied to the scikit-learn version they were trained with.
In a Colab cell, run:

```python
import sklearn
print(sklearn.__version__)
```

`requirements.txt` pins `scikit-learn==1.8.0`. If Colab printed a different version, edit
that line in `requirements.txt` to match before installing — otherwise you may hit an
`unpickling` error or version-mismatch warning when the app loads the model.

## 3. Install and run locally

From inside the `covertype-streamlit-app` folder:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt

streamlit run app.py
```

Streamlit will print a local URL (typically `http://localhost:8501`) — open it in your
browser. Stop the app with `Ctrl+C` in the terminal.

## How the app works

- The form only asks for the **12 human-meaningful readings** a surveyor would actually
  take: elevation, aspect, slope, horizontal/vertical distance to water, hillshade at
  9am/noon/3pm, distance to roads, distance to fire ignition points, wilderness area, and
  soil type.
- `src/features.py` expands those into the model's 40 columns: it derives the 3 engineered
  variables (Euclidean distance to water, sin/cos of aspect, mean hillshade) with the same
  formulas as the training notebook, and one-hot encodes Wilderness Area / Soil Type. Any
  Wilderness Area / Soil Type not in the model's 40-column feature set simply contributes
  all-zero dummy columns — that also happens for real rows in the training data, so it's
  expected and handled correctly.
- The predicted class and full per-class probability distribution come straight from
  `model.predict_proba`; nothing is inferred or approximated in the UI layer.

## Deploying

This folder is ready to push to a GitHub repo and deploy on
[Streamlit Community Cloud](https://streamlit.io/cloud) (point it at `app.py`), or
containerize with a `Dockerfile` that runs `streamlit run app.py --server.port $PORT
--server.address 0.0.0.0`. Model files under `model/` should be committed too (or fetched
at startup from your own storage) since Streamlit Cloud does not have access to your local
filesystem.
