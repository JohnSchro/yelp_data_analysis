import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import confusion_matrix, mean_absolute_error, r2_score, root_mean_squared_error

from data import PURPLE, KMEANS_K, LABELS, class_scores, feature_names, fit_kmeans, fit_poisson, load_data

st.title("Model 2: Poisson Regression 📈")
st.write(
    "Poisson regression predicts the **star rating itself** (a count-like number from 1 to 5). "
    "It uses a log link, so each feature *multiplies* the expected rating instead of adding to it, "
    "and predictions can never go below zero. We then turn the predicted stars into "
    "Low / Medium / High so it can be compared with the other models."
)

train, test = load_data()
model, test_stars, test_pred = fit_poisson()

# ---------- Performance ----------
st.header("How well does it predict?")
scores = class_scores(test["rating_class"], test_pred)
prev = class_scores(test["rating_class"], fit_kmeans(KMEANS_K)[3])  # Model 1

c1, c2, c3, c4 = st.columns(4)
c1.metric("Holdout accuracy", f"{scores['Accuracy']:.3f}",
          f"{scores['Accuracy'] - prev['Accuracy']:+.3f} vs. K-means")
c2.metric("Macro F1", f"{scores['Macro F1']:.3f}",
          f"{scores['Macro F1'] - prev['Macro F1']:+.3f} vs. K-means")
c3.metric("Mean absolute error", f"{mean_absolute_error(test['stars'], test_stars):.3f} ★")
c4.metric("R²", f"{r2_score(test['stars'], test_stars):.3f}")
st.caption(f"On average the predicted rating is off by about "
           f"{mean_absolute_error(test['stars'], test_stars):.2f} stars "
           f"(RMSE {root_mean_squared_error(test['stars'], test_stars):.2f}).")

left, right = st.columns(2)
plot_df = pd.DataFrame({"Actual stars": test["stars"], "Predicted stars": test_stars})
fig = px.box(plot_df, x="Actual stars", y="Predicted stars", color_discrete_sequence=[PURPLE],
             title="Predicted vs. actual rating (holdout)")
fig.add_scatter(x=[1, 5], y=[1, 5], mode="lines", line=dict(dash="dash", color="gray"),
                name="Perfect prediction")
note = ("Predictions are squeezed toward the middle: the model rarely predicts "
              "very low or very high ratings.")
left.plotly_chart(fig, width="stretch")
left.caption(note)

cm = confusion_matrix(test["rating_class"], test_pred, labels=LABELS, normalize="true")
fig = px.imshow(cm, x=LABELS, y=LABELS, text_auto=".0%", color_continuous_scale="Purples",
                labels=dict(x="Predicted class", y="Actual class", color="Share"),
                title="Confusion matrix (each row adds to 100%)")
right.plotly_chart(fig, width="stretch")

# ---------- Coefficients ----------
st.header("Which features matter most?")
st.write("Each bar shows how much a feature changes the expected rating, holding the "
         "others fixed. +5% means the expected rating is about 5% higher.")
effects = pd.DataFrame({
    "Feature": feature_names(model),
    "Change": np.exp(model.named_steps["model"].coef_) - 1,  # multiplier minus 1
})
top = pd.concat([effects.nlargest(10, "Change"), effects.nsmallest(10, "Change")])
top = top.sort_values("Change")
fig = px.bar(top, x="Change", y="Feature", orientation="h", color_discrete_sequence=[PURPLE],
             labels={"Change": "Change in expected rating"},
             title="10 strongest positive and 10 strongest negative effects", height=600)
fig.update_xaxes(tickformat="+.0%")
st.plotly_chart(fig, width="stretch")
st.caption("Category effects are compared with that column's first level "
           "(for example price_range_2 is compared with price range 1). "
           "Numeric features are per one standard deviation.")

st.info(
    "**Takeaway:** learning from the ratings is a big step up from clustering. But predicting "
    "an exact star value and then cutting it into classes loses information at the edges, "
    "especially for Low-rated restaurants. The next model predicts the classes directly."
)
