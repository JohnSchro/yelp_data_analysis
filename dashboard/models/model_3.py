import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import classification_report, confusion_matrix

from data import (LABELS, PURPLE, class_scores, feature_names, fit_multiclass, fit_poisson,
                  load_data)

st.title("Model 3: Multiclass Logistic Regression 🏆")
st.write(
    "Multiclass (multinomial) logistic regression predicts the **rating class directly**: "
    "it gives each restaurant a probability of being Low, Medium or High and picks the "
    "most likely one. This is our best model."
)

train, test = load_data()
model, test_pred = fit_multiclass()

# ---------- Performance ----------
st.header("How well does it predict?")
scores = class_scores(test["rating_class"], test_pred)
prev = class_scores(test["rating_class"], fit_poisson()[2])

c1, c2 = st.columns(2)
c1.metric("Holdout accuracy", f"{scores['Accuracy']:.3f}",
          f"{scores['Accuracy'] - prev['Accuracy']:+.3f} vs. Poisson")
c2.metric("Macro F1", f"{scores['Macro F1']:.3f}",
          f"{scores['Macro F1'] - prev['Macro F1']:+.3f} vs. Poisson")

left, right = st.columns(2)
cm = confusion_matrix(test["rating_class"], test_pred, labels=LABELS, normalize="true")
fig = px.imshow(cm, x=LABELS, y=LABELS, text_auto=".0%", color_continuous_scale="Purples",
                labels=dict(x="Predicted class", y="Actual class", color="Share"),
                title="Confusion matrix (each row adds to 100%)")
left.plotly_chart(fig, width="stretch")

report = pd.DataFrame(classification_report(test["rating_class"], test_pred, labels=LABELS,
                                            output_dict=True)).T.loc[LABELS]
right.subheader("Results by class")
right.dataframe(report.rename(columns={"support": "restaurants"})
                .style.format({"precision": "{:.3f}", "recall": "{:.3f}",
                               "f1-score": "{:.3f}", "restaurants": "{:,.0f}"}),
                width="stretch")
right.caption("Recall = share of that class the model found. "
              "Precision = share of its guesses for that class that were right.")

# ---------- Coefficients ----------
st.header("What pushes a restaurant toward each class?")
coef = pd.DataFrame(model.named_steps["model"].coef_.T, index=feature_names(model),
                    columns=model.named_steps["model"].classes_)
target = st.radio("Show drivers toward", LABELS, index=2, horizontal=True)
top = pd.concat([coef[target].nlargest(10), coef[target].nsmallest(10)]).sort_values()
fig = px.bar(top.reset_index(), x=target, y="index", orientation="h",
             color_discrete_sequence=[PURPLE], height=600,
             labels={target: "Coefficient (log-odds)", "index": "Feature"},
             title=f"10 features that most raise and most lower the chance of '{target}'")
fig.add_vline(x=0, line_dash="dash", line_color="gray")
st.plotly_chart(fig, width="stretch")

st.info("**Takeaway:** predicting the classes directly gives the best results of our three "
        "models. See the **Model Comparison** page for all models side by side.")
