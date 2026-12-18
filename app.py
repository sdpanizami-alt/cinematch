
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="CineMatch | Movie Discovery",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #101014;
    color: #F5F5F5;
}

[data-testid="stSidebar"] {
    background-color: #19191F;
}

h1, h2, h3 {
    color: #F5C76A !important;
}

.movie-card {
    background-color: #1D1D25;
    border: 1px solid #34343E;
    border-radius: 12px;
    padding: 18px;
    margin-bottom: 12px;
}

.movie-title {
    font-size: 17px;
    font-weight: bold;
    color: #FFFFFF;
}

.movie-info {
    color: #AAAAAA;
    font-size: 13px;
}

.stButton > button {
    background-color: #D6A84F;
    color: #111111;
    border-radius: 8px;
    border: none;
    font-weight: bold;
}

.stButton > button:hover {
    background-color: #F5C76A;
    color: #111111;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():

    return joblib.load(
        "models/cinematch_model.pkl"
    )


try:
    model = load_model()

except Exception as error:

    st.error(f"Could not load model: {error}")
    st.stop()


# ==========================================
# 4. EXTRACT MODEL COMPONENTS
# ==========================================

movies = model["movies"].copy()

movie_features = model["movie_features"].copy()

content_model = model["content_model"]

collaborative_model = model["collaborative_model"]

tfidf_matrix = model["tfidf_matrix"]

item_user_matrix = model["item_user_matrix"]

user_item_matrix = model["user_item_matrix"]

movie_stats = model["movie_stats"].copy()

movie_ids = model["movie_ids"]

movie_id_to_index = model["movie_id_to_index"]

# Map movie IDs to content feature rows
content_id_to_index = {
    movie_id: index
    for index, movie_id in enumerate(
        movie_features["movieId"]
    )
}

# Combine movie information and rating statistics
catalogue = movies.merge(
    movie_stats,
    on="movieId",
    how="left"
)

catalogue["rating_count"] = (
    catalogue["rating_count"].fillna(0)
)

catalogue["average_rating"] = (
    catalogue["average_rating"].fillna(0)
)

catalogue["weighted_rating"] = (
    catalogue["weighted_rating"].fillna(0)
)


# ==========================================
# 5. HELPER FUNCTIONS
# ==========================================

def get_movie_title(movie_id):

    result = movies.loc[
        movies["movieId"] == movie_id,
        "title"
    ]

    return result.iloc[0] if not result.empty else "Unknown Movie"


def get_genres(genre_string):

    if not isinstance(genre_string, str):
        return []

    return genre_string.split("|")


def recommend_content(movie_id, n=5):

    if movie_id not in content_id_to_index:
        return pd.DataFrame()

    index = content_id_to_index[movie_id]

    distances, indices = content_model.kneighbors(
        tfidf_matrix[index],
        n_neighbors=min(n + 1, len(movie_features))
    )

    results = []

    for distance, position in zip(
        distances[0], indices[0]
    ):

        recommended_id = int(
            movie_features.iloc[position]["movieId"]
        )

        if recommended_id == movie_id:
            continue

        results.append({
            "movieId": recommended_id,
            "Similarity": round(1 - distance, 4)
        })

    return pd.DataFrame(results).head(n)


def recommend_collaborative(movie_id, n=5):

    if movie_id not in movie_id_to_index:
        return pd.DataFrame()

    index = movie_id_to_index[movie_id]

    distances, indices = collaborative_model.kneighbors(
        item_user_matrix[index],
        n_neighbors=min(n + 1, len(movie_ids))
    )

    results = []

    for distance, position in zip(
        distances[0], indices[0]
    ):

        recommended_id = int(movie_ids[position])

        if recommended_id == movie_id:
            continue

        results.append({
            "movieId": recommended_id,
            "Similarity": round(1 - distance, 4)
        })

    return pd.DataFrame(results).head(n)


def recommend_popular(movie_id, n=5):

    popular = catalogue[
        catalogue["rating_count"] > 0
    ].sort_values(
        "weighted_rating",
        ascending=False
    )

    return popular[
        popular["movieId"] != movie_id
    ].head(n)[["movieId", "title", "weighted_rating"]]


def recommend_personalized(user_id, n=10):

    if user_id not in user_item_matrix.index:
        return pd.DataFrame()

    user_ratings = user_item_matrix.loc[user_id].dropna()

    if user_ratings.empty:
        return pd.DataFrame()

    # Use the user's highest-rated movies as recommendation seeds
    liked_movies = user_ratings.sort_values(
        ascending=False
    ).head(20)

    recommendation_scores = {}

    for movie_id, rating in liked_movies.items():

        if movie_id not in movie_id_to_index:
            continue

        index = movie_id_to_index[movie_id]

        distances, indices = collaborative_model.kneighbors(
            item_user_matrix[index],
            n_neighbors=min(21, len(movie_ids))
        )

        for distance, position in zip(
            distances[0], indices[0]
        ):

            candidate_id = int(movie_ids[position])

            if candidate_id in user_ratings.index:
                continue

            similarity = max(0, 1 - distance)

            score = similarity * max(0, rating - 2.5)

            recommendation_scores[candidate_id] = (
                recommendation_scores.get(candidate_id, 0)
                + score
            )

    if not recommendation_scores:
        return pd.DataFrame()

    results = pd.DataFrame(
        recommendation_scores.items(),
        columns=["movieId", "Personalized Score"]
    )

    results = results.sort_values(
        "Personalized Score",
        ascending=False
    ).head(n)

    return results


def display_movie_cards(data, score_column=None):

    if data.empty:
        st.info(
            "No recommendations are available for this selection."
        )
        return

    for _, row in data.iterrows():

        movie_id = int(row["movieId"])

        details = catalogue[
            catalogue["movieId"] == movie_id
        ]

        if details.empty:
            continue

        details = details.iloc[0]

        with st.container(border=True):

            col1, col2 = st.columns([4, 1])

            with col1:

                st.markdown(
                    f"**{details['title']}**"
                )

                st.caption(
                    f"Genres: {details['genres']}"
                )

                st.caption(
                    f"⭐ {details['average_rating']:.2f}/5 "
                    f" | {int(details['rating_count'])} ratings"
                )

            with col2:

                if score_column and score_column in row.index:

                    st.metric(
                        "Score",
                        f"{row[score_column]:.3f}"
                    )

TMDB_IMAGE_URL = "https://image.tmdb.org/t/p/w500/"

def get_movie_poster(tmdb_id):

    if pd.isna(tmdb_id):
        return None

    return f"https://image.tmdb.org/t/p/w500/{tmdb_id}"

# ==========================================
# 6. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🎬 CineMatch")

st.sidebar.caption(
    "Discover movies. Explore preferences."
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Discover Movies",
        "Personalized",
        "Analytics"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Powered by Machine Learning"
)

st.sidebar.caption(
    "MovieLens Dataset"
)


# ==========================================
# 7. HOME PAGE
# ==========================================

if page == "Home":

    st.title("🎬 CineMatch")

    st.subheader(
        "Your next favourite movie is waiting."
    )

    st.write(
        "Explore movies using machine learning "
        "recommendations and discover something new."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Movies",
        f"{len(movies):,}"
    )

    col2.metric(
        "Users",
        f"{len(user_item_matrix):,}"
    )

    col3.metric(
        "Ratings",
        f"{int(user_item_matrix.notna().sum().sum()):,}"
    )

    st.divider()

    st.subheader("🏆 Highest Rated Movies")

    top_movies = catalogue.sort_values(
        "weighted_rating",
        ascending=False
    ).head(10)

    display_movie_cards(top_movies)

    st.divider()

    st.subheader("Explore CineMatch")

    st.write(
        "Use the navigation menu to find similar movies, "
        "explore personalized recommendations, "
        "and examine our ML model."
    )


# ==========================================
# 8. DISCOVER MOVIES
# ==========================================

elif page == "Discover Movies":

    st.title("🔎 Discover Movies")

    st.write(
        "Search for a movie and discover recommendations."
    )

    movie_titles = movies["title"].tolist()

    selected_title = st.selectbox(
        "Search or select a movie",
        movie_titles,
        index=None,
        placeholder="Type a movie title..."
    )

    genres = sorted({
        genre
        for values in movies["genres"]
        for genre in get_genres(values)
        if genre != "(no genres listed)"
    })

    selected_genre = st.selectbox(
        "Filter recommendations by genre",
        ["All Genres"] + genres
    )

    algorithm = st.selectbox(
        "Recommendation Algorithm",
        [
            "Collaborative Filtering",
            "Content-Based Filtering",
            "Popularity-Based",
            "Hybrid Recommendations"
        ]
    )

    number = st.slider(
        "Number of recommendations",
        5, 20, 10
    )

    if st.button(
        "Find Recommendations",
        use_container_width=True
    ):

        if selected_title is None:

            st.warning("Please select a movie.")

        else:

            selected_id = int(
                movies.loc[
                    movies["title"] == selected_title,
                    "movieId"
                ].iloc[0]
            )

            st.success(
                f"Recommendations for {selected_title}"
            )

            if algorithm == "Collaborative Filtering":

                results = recommend_collaborative(
                    selected_id, number
                )

            elif algorithm == "Content-Based Filtering":

                results = recommend_content(
                    selected_id, number
                )

            elif algorithm == "Popularity-Based":

                results = recommend_popular(
                    selected_id, number
                )

                results = results.rename(
                    columns={
                        "weighted_rating": "Quality Score"
                    }
                )

            else:

                content_results = recommend_content(
                    selected_id, number * 5
                )

                if content_results.empty:

                    results = pd.DataFrame()

                else:

                    results = content_results.merge(
                        catalogue[
                            ["movieId", "quality_score"]
                        ],
                        on="movieId",
                        how="left"
                    )

                    results["Hybrid Score"] = (
                        0.8 * results["Similarity"]
                        + 0.2 * results["quality_score"].fillna(0)
                    )

                    results = results.sort_values(
                        "Hybrid Score",
                        ascending=False
                    ).head(number)

            if not results.empty:

                results = results.merge(
                    catalogue[
                        ["movieId", "genres"]
                    ],
                    on="movieId",
                    how="left"
                )

                if selected_genre != "All Genres":

                    results = results[
                        results["genres"].apply(
                            lambda x: selected_genre in get_genres(x)
                        )
                    ]

                score_column = next(
                    (
                        col for col in [
                            "Similarity",
                            "Hybrid Score",
                            "Quality Score"
                        ]
                        if col in results.columns
                    ),
                    None
                )

                display_movie_cards(
                    results,
                    score_column
                )

            else:

                st.warning(
                    "No recommendations found. "
                    "Try another movie or algorithm."
                )


# ==========================================
# 9. PERSONALIZED RECOMMENDATIONS
# ==========================================

elif page == "Personalized":

    st.title("✨ Personalized Recommendations")

    st.write(
        "Enter a MovieLens user ID to discover "
        "movies based on their previous ratings."
    )

    user_id = st.number_input(
        "MovieLens User ID",
        min_value=1,
        max_value=610,
        value=1,
        step=1
    )

    number = st.slider(
        "Number of recommendations",
        5, 20, 10,
        key="personalized_count"
    )

    if st.button(
        "Generate My Recommendations",
        use_container_width=True
    ):

        if user_id not in user_item_matrix.index:

            st.error(
                "User ID not found in the dataset."
            )

        else:

            user_history = (
                user_item_matrix.loc[user_id]
                .dropna()
                .sort_values(ascending=False)
            )

            st.subheader("Your Rating History")

            st.write(
                f"Movies rated: {len(user_history)}"
            )

            st.write(
                "Your highest-rated movies:"
            )

            history = pd.DataFrame({
                "movieId": user_history.head(10).index,
                "Your Rating": user_history.head(10).values
            })

            history = history.merge(
                movies[["movieId", "title"]],
                on="movieId",
                how="left"
            )

            st.dataframe(
                history[
                    ["title", "Your Rating"]
                ],
                use_container_width=True,
                hide_index=True
            )

            recommendations = recommend_personalized(
                int(user_id), number
            )

            st.subheader("Recommended For You")

            display_movie_cards(
                recommendations,
                "Personalized Score"
            )


# ==========================================
# 10. ANALYTICS DASHBOARD
# ==========================================

elif page == "Analytics":

    st.title("📊 MovieLens Analytics")

    st.write(
        "Explore the dataset behind CineMatch."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Movies",
        f"{len(movies):,}"
    )

    col2.metric(
        "Ratings",
        f"{int(user_item_matrix.notna().sum().sum()):,}"
    )

    col3.metric(
        "Average Rating",
        f"{model['global_average_rating']:.2f}/5"
    )

    st.divider()

    st.subheader("Movie Genre Distribution")

    genre_data = movies.assign(
        genre=movies["genres"].str.split("|")
    ).explode("genre")

    genre_counts = (
        genre_data[
            genre_data["genre"] != "(no genres listed)"
        ]["genre"]
        .value_counts()
        .reset_index()
    )

    genre_counts.columns = ["Genre", "Movies"]

    fig = px.bar(
        genre_counts.head(15),
        x="Movies",
        y="Genre",
        orientation="h",
        template="plotly_dark",
        title="Top 15 Movie Genres"
    )

    fig.update_layout(
        yaxis={"categoryorder": "total ascending"}
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    st.subheader("Rating Distribution")

    ratings_distribution = movie_stats[
        ["average_rating"]
    ].copy()

    fig2 = px.histogram(
        ratings_distribution,
        x="average_rating",
        nbins=20,
        template="plotly_dark",
        title="Distribution of Movie Average Ratings"
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    st.divider()

    st.subheader("Top 10 Movies by Weighted Rating")

    top_ten = catalogue.sort_values(
        "weighted_rating",
        ascending=False
    ).head(10)

    st.dataframe(
        top_ten[
            [
                "title",
                "average_rating",
                "rating_count",
                "weighted_rating"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# 11. FOOTER
# ==========================================

st.divider()

st.caption(
    "CineMatch | Machine Learning Movie Discovery Platform"
)

st.caption(
    "Built with Python, Scikit-learn and Streamlit."
)
