# Yelp Restaurant Ratings Dashboard

A Streamlit dashboard for our DS 6021 final project. It has five pages:

1. **Exploratory Data Analysis**: ratings, prices, chains, attributes and locations
2. **Model 1: K-means clustering**: groups similar restaurants without using ratings
3. **Model 2: Poisson regression**: predicts the star rating
4. **Model 3: Multiclass logistic regression**: predicts Low / Medium / High directly (best model)
5. **Model Comparison**: all models side by side on the same holdout test

Every model uses the same 45 features, trains on `data/restaurants_model_development.csv`
and is scored on `data/restaurants_model_holdout.csv`, so the results are comparable.

## Files

| File | What it does |
|---|---|
| `streamlit_app.py` | Navigation only (the sidebar) |
| `data.py` | Loads the data, defines the features, trains and caches the models |
| `eda.py` | EDA page |
| `models/model_1.py` | K-means page |
| `models/model_2.py` | Poisson regression page |
| `models/model_3.py` | Multiclass logistic page |
| `compare.py` | Model comparison page |
| `.streamlit/config.toml` | Purple / black / white color theme |

## Run it

With uv:

```
uv sync
uv run streamlit run streamlit_app.py
```

Or with pip:

```
pip install streamlit pandas plotly scikit-learn
streamlit run streamlit_app.py
```

Models train the first time a page opens (a few seconds each; the K-means page takes
about 30 seconds the first time) and are cached after that.
