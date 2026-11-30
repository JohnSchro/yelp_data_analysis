import plotly.express as px
import streamlit as st

from data import PURPLE, LABELS, load_data

st.title("Exploratory Data Analysis :plate_with_cutlery:")
st.write("Yelp restaurants and their average star ratings. "
         "Charts use the development (training) set only, so the holdout set stays unseen.")

train, test = load_data()

# ---------- Key numbers ----------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Training restaurants", f"{len(train):,}")
c2.metric("Holdout restaurants", f"{len(test):,}")
c3.metric("Average rating", f"{train['stars'].mean():.2f} ★")
c4.metric("Rated 4+ stars", f"{(train['stars'] >= 4).mean():.0%}")

# ---------- Ratings ----------
st.header("How are ratings distributed?")
left, right = st.columns(2)

stars = train["stars"].value_counts().sort_index().reset_index()
fig = px.bar(stars, x="stars", y="count", color_discrete_sequence=[PURPLE],
             labels={"stars": "Average rating (stars)", "count": "Restaurants"},
             title="Star ratings")
left.plotly_chart(fig, width="stretch")

classes = train["rating_class"].value_counts().reindex(LABELS).reset_index()
fig = px.bar(classes, x="rating_class", y="count", color_discrete_sequence=[PURPLE],
             labels={"rating_class": "Rating class", "count": "Restaurants"},
             title="Rating classes the models predict (Low ≤ 2.5, Medium 3–3.5, High ≥ 4)")
right.plotly_chart(fig, width="stretch")

# ---------- What goes with higher ratings? ----------
st.header("What goes with higher ratings?")
left, right = st.columns(2)

price = train.groupby("price_range")["stars"].agg(["mean", "size"]).reset_index()
fig = px.bar(price, x="price_range", y="mean", color_discrete_sequence=[PURPLE],
             hover_data={"size": True},
             labels={"price_range": "Price range (1 = $, 4 = $$$$)", "mean": "Average rating",
                     "size": "Restaurants"},
             title="Average rating by price range")
fig.update_yaxes(range=[1, 5])
left.plotly_chart(fig, width="stretch")

chain = train.groupby("is_chain")["stars"].agg(["mean", "size"]).reset_index()
fig = px.bar(chain, x="is_chain", y="mean", color_discrete_sequence=[PURPLE],
             hover_data={"size": True},
             labels={"is_chain": "Part of a chain?", "mean": "Average rating", "size": "Restaurants"},
             title="Average rating: chain vs. independent")
fig.update_yaxes(range=[1, 5])
right.plotly_chart(fig, width="stretch")

# Pick any categorical column and compare average rating across its values
st.subheader("Compare any attribute")
options = ["cuisine", "service_format", "noise_level", "alcohol", "wifi", "attire",
           "ambience", "delivery", "takeout", "outdoor_seating", "reservations"]
column = st.selectbox("Attribute", options)
by_attr = (train.groupby(column)["stars"].agg(["mean", "size"])
           .query("size >= 50").sort_values("mean").reset_index())
fig = px.bar(by_attr, x="mean", y=column, orientation="h", color_discrete_sequence=[PURPLE],
             hover_data={"size": True},
             labels={"mean": "Average rating", column: "", "size": "Restaurants"},
             title=f"Average rating by {column} (groups with 50+ restaurants)")
fig.update_xaxes(range=[1, 5])
fig.update_layout(height=max(350, 28 * len(by_attr)))
st.plotly_chart(fig, width="stretch")

# ---------- Where are the restaurants? ----------
st.header("Where are the restaurants?")
left, right = st.columns(2)

states = (train.groupby("state")["stars"].agg(["size", "mean"])
          .sort_values("size", ascending=False).head(12).reset_index())
fig = px.bar(states, x="state", y="size", color_discrete_sequence=[PURPLE],
             hover_data={"mean": ":.2f"},
             labels={"state": "State", "size": "Restaurants", "mean": "Average rating"},
             title="Restaurants by state (top 12)")
left.plotly_chart(fig, width="stretch")

sample = train.sample(5000, random_state=6021)
fig = px.scatter_map(sample, lat="latitude", lon="longitude", color="stars",
                     color_continuous_scale="Purples", zoom=2.5, height=420,
                     hover_name="name", labels={"stars": "Stars"},
                     title="Random sample of 5,000 restaurants")
right.plotly_chart(fig, width="stretch")

with st.expander("Look at the raw data"):
    st.dataframe(train.head(200), width="stretch")
