"""Shared data loading, features and model fitting for every page.

Each fit function is cached, so a model trains once and every page reuses it.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.metrics import accuracy_score, f1_score, silhouette_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_DIR = Path(__file__).parent / "data"
SEED = 6021

# Chart colors (purple / black / white theme, used by every page)
PURPLE = "#A100FF"        # main color
DARK_PURPLE = "#460073"   # highlights, e.g. the best model
LIGHT_PURPLE = "#D7A6FF"
GRAY = "#B3B3B3"

# Rating classes (same cut points as the multiclass notebook)
LABELS = ["Low", "Medium", "High"]  # Low <= 2.5, Medium 3-3.5, High >= 4

# Number of K-means clusters, chosen by the best silhouette score on the K-means page
KMEANS_K = 2

# Predictors (same 45 features as the logistic regression notebook)
NUMS = ["latitude", "longitude", "listed_days", "weekly_hours", "avg_daily_hours",
        "n_cuisine_groups", "category_count", "chain_size"]
CATS = ["state", "cuisine", "service_format", "is_chain", "price_range",
        "takeout", "delivery", "outdoor_seating", "reservations", "has_tv",
        "good_for_groups", "good_for_kids", "accepts_credit_cards", "bike_parking",
        "caters", "table_service", "wheelchair_accessible", "happy_hour",
        "dogs_allowed", "drive_thru", "alcohol", "wifi", "noise_level", "attire",
        "parking_any", "parking_lot", "parking_street", "ambience",
        "good_for_breakfast", "good_for_brunch", "good_for_lunch", "good_for_dinner",
        "good_for_latenight", "good_for_dessert", "open_weekend", "late_night", "early_open"]
FEATURES = CATS + NUMS


def rating_class(stars):
    """Turn star ratings into Low / Medium / High."""
    return pd.cut(stars, bins=[0, 2.5, 3.5, 5], labels=LABELS).astype(str)


@st.cache_data
def load_data():
    """Development (train) and holdout (test) sets."""
    train = pd.read_csv(DATA_DIR / "restaurants_model_development.csv")
    test = pd.read_csv(DATA_DIR / "restaurants_model_holdout.csv")
    for df in (train, test):
        df[CATS] = df[CATS].astype(str)
        df["rating_class"] = rating_class(df["stars"])
    return train, test


def make_preprocessor():
    """One-hot encode categories; impute and scale numbers."""
    return ColumnTransformer([
        ("cat", OneHotEncoder(drop="first", handle_unknown="infrequent_if_exist",
                              min_frequency=50, sparse_output=False), CATS),
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                              StandardScaler()), NUMS),
    ])


def class_scores(actual, predicted):
    """The common yardstick for every model: predicting Low / Medium / High on the holdout."""
    return {
        "Accuracy": accuracy_score(actual, predicted),
        "Macro F1": f1_score(actual, predicted, average="macro"),
    }


def baseline_scores():
    """Always guess the most common class from the training set."""
    train, test = load_data()
    guess = train["rating_class"].mode()[0]
    return class_scores(test["rating_class"], [guess] * len(test))


# ---------- Model 1: K-means clustering ----------

@st.cache_resource
def fit_kmeans(k):
    train, test = load_data()
    prep = make_preprocessor().fit(train[FEATURES])
    X_train, X_test = prep.transform(train[FEATURES]), prep.transform(test[FEATURES])
    km = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit(X_train)
    train_clusters, test_clusters = km.labels_, km.predict(X_test)
    # Each cluster "predicts" the most common rating class among its training restaurants
    cluster_to_class = train["rating_class"].groupby(train_clusters).agg(lambda s: s.mode()[0])
    test_pred = pd.Series(test_clusters).map(cluster_to_class)
    return km, train_clusters, test_clusters, test_pred


@st.cache_data
def kmeans_k_search(k_values=range(2, 9)):
    """Inertia (elbow) and silhouette score for each k."""
    train, _ = load_data()
    X = make_preprocessor().fit_transform(train[FEATURES])
    sample = np.random.default_rng(SEED).choice(len(X), size=5000, replace=False)
    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit(X)
        rows.append({"k": k, "Inertia": km.inertia_,
                     "Silhouette": silhouette_score(X[sample], km.labels_[sample])})
    return pd.DataFrame(rows)


# ---------- Model 2: Poisson regression ----------

@st.cache_resource
def fit_poisson():
    train, test = load_data()
    model = Pipeline([("prep", make_preprocessor()),
                      ("model", PoissonRegressor(alpha=1e-4, max_iter=1000))])
    model.fit(train[FEATURES], train["stars"])
    test_stars = np.clip(model.predict(test[FEATURES]), 1, 5)
    test_pred = rating_class(pd.Series(test_stars))
    return model, test_stars, test_pred


# ---------- Model 3: Multiclass logistic regression ----------

@st.cache_resource
def fit_multiclass():
    train, test = load_data()
    model = Pipeline([("prep", make_preprocessor()),
                      ("model", LogisticRegression(max_iter=5000, random_state=SEED))])
    model.fit(train[FEATURES], train["rating_class"])
    test_pred = model.predict(test[FEATURES])
    return model, test_pred


def feature_names(model):
    """Readable names, e.g.  'price_range_2' instead of 'cat__price_range_2'."""
    names = model.named_steps["prep"].get_feature_names_out()
    return [n.split("__", 1)[1].replace("infrequent_sklearn", "other (rare)") for n in names]
