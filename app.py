from pathlib import Path
import json

import pandas as pd
import streamlit as st

from src.predict import (
    load_models,
    recommend_products,
    similar_books,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

st.set_page_config(
    page_title="Product Recommendation System",
    page_icon="📚",
    layout="wide",
)

@st.cache_resource
def load_recommender():
    return load_models()

@st.cache_data
def load_project_data():
    metrics = json.loads(
        (REPORTS / "model_metrics.json").read_text()
    )

    catalog = pd.read_csv(
        DATA / "product_catalog.csv"
    )

    history = pd.read_csv(
        DATA / "train_ratings.csv"
    )

    return metrics, catalog, history


try:
    ranker, rating_model, metadata = load_recommender()
    metrics, catalog, history = load_project_data()

except Exception as error:
    st.error(f"Unable to load project files: {error}")
    st.info(
        "Check that the models, processed data, "
        "reports and src directory are committed to GitHub."
    )
    st.stop()


# -------------------------------
# HEADER
# -------------------------------

st.title("📚 Product Recommendation System")

st.caption(
    "Project 12 | Collaborative Filtering | "
    "Matrix Factorization | TruncatedSVD"
)

st.info(
    "Educational book recommendation system using "
    "historical Goodbooks-10k reader ratings. "
    "Recommendations are not purchase probabilities."
)


# -------------------------------
# SIDEBAR
# -------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Dashboard",
    [
        "Overview",
        "Personalized Recommendations",
        "Similar Books",
        "Rating Prediction",
        "Model Evaluation",
        "About Project",
    ],
)


# -------------------------------
# OVERVIEW
# -------------------------------

if page == "Overview":

    st.header("Recommendation System Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Sample Readers",
        f"{metrics['sample_readers']:,}"
    )

    c2.metric(
        "Books in Final Catalog",
        f"{metrics['final_catalog_books']:,}"
    )

    c3.metric(
        "Training Ratings",
        f"{metrics['train_ratings']:,}"
    )

    c4.metric(
        "Test Ratings",
        f"{metrics['test_ratings']:,}"
    )

    st.divider()

    st.subheader("Machine Learning Models")

    st.write(
        "**Recommendation:** TruncatedSVD "
        "(64 latent factors)"
    )

    st.write(
        "**Rating Prediction:** Regularized Bias Baseline"
    )

    st.subheader("Dataset Preview")

    st.dataframe(
        catalog[
            [
                "book_id",
                "title",
                "authors",
                "original_publication_year",
            ]
        ].head(15),
        use_container_width=True,
        hide_index=True,
    )


# -------------------------------
# PERSONALIZED RECOMMENDATIONS
# -------------------------------

elif page == "Personalized Recommendations":

    st.header("Personalized Book Recommendations")

    st.write(
        "Choose a reader ID to generate personalized "
        "book recommendations."
    )

    users = sorted(
        history["user_id"].dropna().unique().tolist()
    )

    user_id = st.selectbox(
        "Select Reader ID",
        users,
    )

    number = st.slider(
        "Number of recommendations",
        min_value=5,
        max_value=20,
        value=10,
    )

    if st.button("Generate Recommendations"):

        with st.spinner("Generating recommendations..."):

            recommendations = recommend_products(
                ranker,
                catalog,
                int(user_id),
                int(number),
            )

        st.success("Recommendations generated!")

        st.dataframe(
            recommendations,
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "Download Recommendations",
            recommendations.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="book_recommendations.csv",
            mime="text/csv",
        )


# -------------------------------
# SIMILAR BOOKS
# -------------------------------

elif page == "Similar Books":

    st.header("Find Similar Books")

    book_options = catalog[
        ["book_id", "title", "authors"]
    ].dropna(subset=["title"])

    book_options["display"] = (
        book_options["title"].astype(str)
        + " — "
        + book_options["authors"].fillna("Unknown")
        + " (ID: "
        + book_options["book_id"].astype(str)
        + ")"
    )

    selected = st.selectbox(
        "Choose a book",
        book_options["display"].tolist(),
    )

    book_id = int(
        book_options.loc[
            book_options["display"] == selected,
            "book_id",
        ].iloc[0]
    )

    number = st.slider(
        "Number of similar books",
        5,
        20,
        10,
    )

    if st.button("Find Similar Books"):

        try:
            results = similar_books(
                ranker,
                catalog,
                book_id,
                number,
            )

            st.success("Similar books found!")

            st.dataframe(
                results,
                use_container_width=True,
                hide_index=True,
            )

        except ValueError as error:
            st.warning(str(error))


# -------------------------------
# RATING PREDICTION
# -------------------------------

elif page == "Rating Prediction":

    st.header("Book Rating Prediction")

    users = sorted(
        history["user_id"].unique().tolist()
    )

    user_id = st.selectbox(
        "Select Reader",
        users,
    )

    book_id = st.selectbox(
        "Select Book ID",
        sorted(catalog["book_id"].unique().tolist()),
    )

    if st.button("Predict Star Rating"):

        prediction, cohort = rating_model.predict(
            [int(user_id)],
            [int(book_id)],
        )

        st.metric(
            "Estimated Rating",
            f"{float(prediction[0]):.2f} / 5"
        )

        st.caption(
            f"Model cohort: {cohort[0]}. "
            "This is an estimated historical star rating, "
            "not a purchase probability."
        )


# -------------------------------
# MODEL EVALUATION
# -------------------------------

elif page == "Model Evaluation":

    st.header("Model Performance Evaluation")

    svd = metrics["test_warm_ranking"]
    popularity = metrics["test_warm_popularity"]
    rating = metrics["test_warm_rating"]

    st.subheader("Ranking Performance")

    comparison = pd.DataFrame(
        {
            "Popularity Baseline": {
                "Precision@10": popularity["precision"],
                "Recall@10": popularity["recall"],
                "NDCG@10": popularity["ndcg"],
                "Hit Rate@10": popularity["hit_rate"],
                "Catalog Coverage": popularity[
                    "catalog_coverage"
                ],
            },
            "TruncatedSVD": {
                "Precision@10": svd["precision"],
                "Recall@10": svd["recall"],
                "NDCG@10": svd["ndcg"],
                "Hit Rate@10": svd["hit_rate"],
                "Catalog Coverage": svd[
                    "catalog_coverage"
                ],
            },
        }
    )

    st.dataframe(
        comparison,
        use_container_width=True,
    )

    st.bar_chart(comparison)

    st.divider()

    st.subheader("Rating Prediction")

    c1, c2 = st.columns(2)

    c1.metric(
        "Test RMSE",
        f"{rating['rmse']:.4f}"
    )

    c2.metric(
        "Test MAE",
        f"{rating['mae']:.4f}"
    )

    st.caption(
        "Ranking and star prediction are separate tasks. "
        "Ranking metrics are evaluated on warm, reachable "
        "test readers only."
    )


# -------------------------------
# ABOUT PROJECT
# -------------------------------

elif page == "About Project":

    st.header("About This Project")

    st.markdown("""
    ### Project Objective

    Develop a personalized book recommendation system
    using real-world historical reader ratings.

    ### Dataset

    Goodbooks-10k by Zygmunt Zając (2017).

    ### Technologies

    - Python
    - Pandas
    - NumPy
    - SciPy
    - Scikit-learn
    - Collaborative Filtering
    - Matrix Factorization
    - TruncatedSVD
    - Streamlit

    ### Machine Learning

    1. Data preparation
    2. Reader-item interaction matrix
    3. Collaborative filtering
    4. Matrix factorization
    5. Recommendation ranking
    6. Rating prediction
    7. Model evaluation

    ### Important Limitations

    - Historical ratings are not verified purchases.
    - Missing ratings are not confirmed dislikes.
    - New readers receive a popularity fallback.
    - New books outside the known catalog cannot be ranked.
    - No live prices, inventory or sales impact are measured.
    """)

    st.markdown(
        "[Goodbooks-10k Dataset](https://github.com/zygmuntz/goodbooks-10k)"
    )

    st.markdown(
        "[Project GitHub Repository]"
        "(https://github.com/sankethks27/product-recommendation-system)"
    )


# -------------------------------
# FOOTER
# -------------------------------

st.divider()

st.caption(
    "Project 12 | Product Recommendation System | "
    "Python · Collaborative Filtering · SVD · Streamlit"
)
