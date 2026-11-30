import pandas as pd
import plotly.express as px
import streamlit as st

from data import (DARK_PURPLE, GRAY, KMEANS_K, LIGHT_PURPLE, baseline_scores, class_scores,
                  fit_kmeans, fit_multiclass, fit_poisson, load_data)

st.title("Model Comparison ⚖️")
st.write("All models are scored the same way: predicting whether each holdout restaurant "
         "is Low (≤ 2.5 stars), Medium (3–3.5) or High (≥ 4).")

train, test = load_data()
actual = test["rating_class"]

with st.spinner("Loading models..."):
    comparison = pd.DataFrame([
        {"Model": "Baseline (always guess most common)", "Type": "No model",
         **baseline_scores()},
        {"Model": "1. K-means clustering", "Type": "Unsupervised: groups restaurants",
         **class_scores(actual, fit_kmeans(KMEANS_K)[3])},
        {"Model": "2. Poisson regression", "Type": "Regression: predicts stars",
         **class_scores(actual, fit_poisson()[2])},
        {"Model": "3. Multiclass logistic", "Type": "Classification: predicts the class",
         **class_scores(actual, fit_multiclass()[1])},
    ])

# ---------- Headline ----------
best = comparison.iloc[-1]
base = comparison.iloc[0]
c1, c2, c3 = st.columns(3)
c1.metric("Best model", "Multiclass logistic")
c2.metric("Best holdout accuracy", f"{best['Accuracy']:.3f}",
          f"{best['Accuracy'] - base['Accuracy']:+.3f} vs. baseline")
c3.metric("Best macro F1", f"{best['Macro F1']:.3f}",
          f"{best['Macro F1'] - base['Macro F1']:+.3f} vs. baseline")

# ---------- Chart ----------
metric = st.radio("Metric", ["Accuracy", "Macro F1"], horizontal=True)
colors = [GRAY, LIGHT_PURPLE, LIGHT_PURPLE, DARK_PURPLE]  # best model stands out
fig = px.bar(comparison, x="Model", y=metric, text_auto=".3f",
             title=f"Holdout {metric} by model (higher is better)")
fig.update_traces(marker_color=colors, textposition="outside")
fig.update_yaxes(range=[0, 1])
st.plotly_chart(fig, width="stretch")

st.dataframe(comparison.style.format({"Accuracy": "{:.3f}", "Macro F1": "{:.3f}"}),
             width="stretch", hide_index=True)

# ---------- Method ----------
st.header("How we compared the models")
st.markdown(
    "- **Same data, same test.** Every model uses the same 45 features, is trained on the "
    "same development set, and is scored on the same holdout restaurants it never saw.\n"
    "- **Same question.** The models do different things (grouping, predicting stars, "
    "predicting classes), so we turned every output into Low / Medium / High and scored "
    "them all the same way.\n"
    "- **Beat the baseline.** A model is only useful if it beats always guessing the most "
    "common class.\n"
    "- **More than accuracy.** Macro F1 checks that the model also gets the smaller Low "
    "class right, not just the common classes.\n"
    "- **Interpretability.** Coefficients show *why* a model predicts what it does."
)
