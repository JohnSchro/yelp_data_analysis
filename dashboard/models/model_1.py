import pandas as pd
import plotly.express as px
import streamlit as st

from data import (GRAY, LABELS, LIGHT_PURPLE, PURPLE, NUMS, baseline_scores, class_scores, fit_kmeans,
                  kmeans_k_search, load_data)

st.title("Model 1: K-means Clustering 🧩")
st.write(
    "K-means groups restaurants with similar attributes **without looking at their ratings**. "
    "Afterwards we check whether the groups line up with ratings. To compare it with the other "
    "models, each cluster predicts the most common rating class (Low / Medium / High) among its "
    "training restaurants."
)

train, test = load_data()

# ---------- Choosing k ----------
st.header("How many clusters?")
with st.spinner("Trying k = 2 to 8 (first load only, about 30 seconds)..."):
    search = kmeans_k_search()
best_k = int(search.loc[search["Silhouette"].idxmax(), "k"])

left, right = st.columns(2)
fig = px.line(search, x="k", y="Inertia", markers=True, color_discrete_sequence=[PURPLE],
              title="Elbow method (lower inertia = tighter clusters)")
left.plotly_chart(fig, width="stretch")
fig = px.line(search, x="k", y="Silhouette", markers=True, color_discrete_sequence=[PURPLE],
              title=f"Silhouette score (higher is better; best k = {best_k})")
right.plotly_chart(fig, width="stretch")

k = st.slider("Number of clusters (k)", 2, 8, best_k)
km, train_clusters, test_clusters, test_pred = fit_kmeans(k)

# ---------- How well do clusters predict ratings? ----------
st.header("Do the clusters predict ratings?")
scores = class_scores(test["rating_class"], test_pred)
base = baseline_scores()
c1, c2, c3 = st.columns(3)
c1.metric("Holdout accuracy", f"{scores['Accuracy']:.3f}",
          f"{scores['Accuracy'] - base['Accuracy']:+.3f} vs. baseline")
c2.metric("Macro F1", f"{scores['Macro F1']:.3f}",
          f"{scores['Macro F1'] - base['Macro F1']:+.3f} vs. baseline")
c3.metric("Silhouette score", f"{search.set_index('k').loc[k, 'Silhouette']:.3f}")
st.caption(f"Baseline = always guess the most common class (accuracy {base['Accuracy']:.3f}). "
           "Macro F1 averages the F1 score of the three classes, so it rewards getting Low "
           "restaurants right too.")

# ---------- What the clusters look like ----------
st.header("What is in each cluster?")
profile = train.assign(cluster=train_clusters)
summary = profile.groupby("cluster").agg(
    restaurants=("stars", "size"),
    avg_stars=("stars", "mean"),
    high_rating_share=("rating_class", lambda s: (s == "High").mean()),
    chain_share=("is_chain", lambda s: (s == "Yes").mean()),
    top_cuisine=("cuisine", lambda s: s.mode()[0]),
    top_price=("price_range", lambda s: s.mode()[0]),
    top_service=("service_format", lambda s: s.mode()[0]),
).reset_index()

left, right = st.columns(2)
fig = px.bar(summary, x=summary["cluster"].astype(str), y="high_rating_share",
             color_discrete_sequence=[PURPLE],
             labels={"x": "Cluster", "high_rating_share": "Share rated 4+ stars"},
             title="Share of restaurants rated 4+ stars in each cluster")
fig.add_hline(y=(train["rating_class"] == "High").mean(), line_dash="dash",
              annotation_text="All restaurants")
fig.update_yaxes(tickformat=".0%")
fig.update_xaxes(type="category")
left.plotly_chart(fig, width="stretch")

mix = pd.crosstab(train_clusters, train["rating_class"], normalize="index")[LABELS]
mix = mix.reset_index(names="cluster").melt(id_vars="cluster", var_name="Rating class",
                                             value_name="Share")
fig = px.bar(mix, x=mix["cluster"].astype(str), y="Share", color="Rating class",
             category_orders={"Rating class": LABELS},
             color_discrete_sequence=[GRAY, LIGHT_PURPLE, PURPLE],
             labels={"x": "Cluster"}, title="Rating class mix in each cluster")
fig.update_yaxes(tickformat=".0%")
fig.update_xaxes(type="category")
right.plotly_chart(fig, width="stretch")

st.dataframe(
    summary.style.format({"avg_stars": "{:.2f}", "high_rating_share": "{:.0%}",
                          "chain_share": "{:.0%}"}),
    width="stretch", hide_index=True,
)
with st.expander("Average numeric features by cluster"):
    st.dataframe(profile.groupby("cluster")[NUMS].mean().round(2), width="stretch")

st.info(
    "**Takeaway:** the clusters find groups of similar restaurants, and some groups are rated "
    "higher than others. But the clusters were never told about ratings, so they predict ratings only a little better than "
    "guessing. Models that learn from the ratings directly do much better, as the next pages show."
)
