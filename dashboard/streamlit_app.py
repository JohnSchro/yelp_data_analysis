import streamlit as st

# streamlit page config (applies to every page)
st.set_page_config(
    page_title="Yelp Restaurant Dashboard",  # page title shown in browser tab
    page_icon=":plate_with_cutlery:",  # page favicon shown in the browser tab
    layout="wide",  # page layout: use the entire screen
)

# Models are ordered from weakest to strongest on the holdout set
pages = {
    "Data": [
        st.Page("eda.py", title="Exploratory Data Analysis", icon="🔍", default=True),
    ],
    "Models": [
        st.Page("models/model_1.py", title="1. K-means Clustering", icon="🧩"),
        st.Page("models/model_2.py", title="2. Poisson Regression", icon="📈"),
        st.Page("models/model_3.py", title="3. Multiclass Logistic", icon="🏆"),
    ],
    "Results": [
        st.Page("compare.py", title="Model Comparison", icon="⚖️"),
    ],
}

pg = st.navigation(pages)
pg.run()
