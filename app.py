
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import requests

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
# 2. CUSTOM CSS - IVORY & DEEP NAVY
# ==========================================

st.markdown("""
<style>

/* Main application background */
.stApp {
    background-color: #F5F1E8;
    color: #26354B;
}

/* Main content */
[data-testid="stAppViewContainer"] {
    background-color: #F5F1E8;
}

[data-testid="stMain"] {
    background-color: #F5F1E8;
}

/* Header */
[data-testid="stHeader"] {
    background-color: rgba(245, 241, 232, 0.95);
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #EAE5DA;
    border-right: 1px solid #D8D1C4;
}

[data-testid="stSidebar"] * {
    color: #243650;
}

/* Headings */
h1, h2, h3 {
    color: #172B4D !important;
    font-weight: 700 !important;
}

h1 {
    letter-spacing: -1px;
}

/* General text */
.stMarkdown p,
.stMarkdown li {
    color: #46546A;
}

/* Movie cards and bordered containers */
[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFEFA;
    border: 1px solid #E2DDD2;
    border-radius: 14px;
    box-shadow: 0 3px 12px rgba(23, 43, 77, 0.05);
}

/* Movie titles */
.movie-title {
    color: #172B4D;
    font-size: 18px;
    font-weight: 700;
}

/* Movie information */
.movie-info {
    color: #69778A;
    font-size: 13px;
}

/* Buttons */
.stButton > button {
    background-color: #1D3557;
    color: #FFFFFF !important;
    border: 1px solid #1D3557;
    border-radius: 9px;
    font-weight: 600;
    padding: 0.55rem 1rem;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    background-color: #294B78;
    border-color: #294B78;
    color: #FFFFFF !important;
}

/* Input fields */
.stTextInput input,
.stNumberInput input,
.stTextArea textarea {
    background-color: #FFFEFA;
    color: #243650;
    border: 1px solid #D8D1C4;
    border-radius: 8px;
}

/* Select boxes */
[data-baseweb="select"] > div {
    background-color: #FFFEFA;
    border-color: #D8D1C4;
    color: #243650;
    border-radius: 8px;
}

/* Labels */
.stSelectbox label,
.stSlider label,
.stNumberInput label,
.stTextInput label {
    color: #34445C !important;
    font-weight: 600;
}

/* Metrics */
[data-testid="stMetric"] {
    background-color: #FFFEFA;
    border: 1px solid #E2DDD2;
    border-radius: 12px;
    padding: 16px;
}

[data-testid="stMetricLabel"] {
    color: #68778C !important;
}

[data-testid="stMetricValue"] {
    color: #172B4D !important;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid #E2DDD2;
    border-radius: 10px;
}

/* Alerts */
[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Captions */
.stCaption,
[data-testid="stCaptionContainer"] {
    color: #788396;
}

/* Dividers */
hr {
    border-color: #DED8CC;
}

/* Links */
a {
    color: #315D91 !important;
}

/* Sidebar navigation */
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    color: #243650;
    font-weight: 500;
}

/* Slider accent */
.stSlider [data-baseweb="slider"] div {
    color: #1D3557;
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
# Load TMDB IDs from MovieLens links.csv
try:
    links = pd.read_csv("data/links.csv")

    links = links[["movieId", "tmdbId"]].copy()

    links["movieId"] = pd.to_numeric(
        links["movieId"], errors="coerce"
    )

    links["tmdbId"] = pd.to_numeric(
        links["tmdbId"], errors="coerce"
    )

    links = links.dropna(subset=["movieId"])
    links = links.drop_duplicates(subset=["movieId"])

    catalogue = catalogue.merge(
        links,
        on="movieId",
        how="left"
    )

except Exception as error:
    catalogue["tmdbId"] = np.nan
    st.warning(f"Could not load TMDB movie IDs: {error}")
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

        # Fetch TMDB details
        tmdb_info = None

        tmdb_id = details.get("tmdbId", np.nan)

        if pd.notna(tmdb_id) and TMDB_API_TOKEN:
            tmdb_info = fetch_tmdb_movie(
                int(tmdb_id),
                TMDB_API_TOKEN
            )

        poster_url = get_movie_poster(tmdb_info)

        with st.container(border=True):

            col1, col2, col3 = st.columns([1, 3, 1])

            # Movie poster
            with col1:

                if poster_url:
                    st.image(
                        poster_url,
                        use_container_width=True
                    )
                else:
                    st.write("🎬")
                    st.caption("Poster unavailable")

            # Movie information
            with col2:

                st.markdown(
                    f"**{details['title']}**"
                )

                if tmdb_info:

                    release_date = tmdb_info.get(
                        "release_date", ""
                    )

                    if release_date:
                        st.caption(
                            f"Release date: {release_date}"
                        )

                    runtime = tmdb_info.get("runtime")

                    if runtime:
                        st.caption(
                            f"Runtime: {runtime} minutes"
                        )

                    tmdb_rating = tmdb_info.get(
                        "vote_average"
                    )

                    if tmdb_rating is not None:
                        st.caption(
                            f"TMDB Rating: ⭐ {tmdb_rating:.1f}/10"
                        )

                    overview = tmdb_info.get("overview")

                    if overview:
                        st.write(overview)
                    else:
                        st.caption("Description unavailable.")

                    tmdb_genres = tmdb_info.get("genres", [])

                    if tmdb_genres:
                        genre_names = ", ".join(
                            genre["name"]
                            for genre in tmdb_genres
                        )

                        st.caption(f"Genres: {genre_names}")

                else:

                    st.caption(
                        f"Genres: {details['genres']}"
                    )

                    st.caption(
                        "Additional TMDB information unavailable."
                    )

                st.caption(
                    f"MovieLens Rating: "
                    f"{details['average_rating']:.2f}/5 "
                    f"| {int(details['rating_count'])} ratings"
                )

            # Recommendation score
            with col3:

                if score_column and score_column in row.index:

                    st.metric(
                        "Score",
                        f"{row[score_column]:.3f}"
                    )



# ==========================================
# TMDB API INTEGRATION
# ==========================================

# Read the API token from Streamlit Cloud Secrets
try:
    TMDB_API_TOKEN = st.secrets["TMDB_API_TOKEN"]
except Exception:
    TMDB_API_TOKEN = ""


# Fetch movie information from TMDB
@st.cache_data(ttl=86400, show_spinner=False)
def fetch_tmdb_movie(tmdb_id, api_token):

    if not api_token or pd.isna(tmdb_id):
        return None

    url = f"https://api.themoviedb.org/3/movie/{int(tmdb_id)}"

    headers = {
        "Authorization": f"Bearer {api_token}",
        "accept": "application/json"
    }

    try:
        response = requests.get(
            url,
            headers=headers,
            params={"language": "en-US"},
            timeout=10
        )

        if response.status_code == 404:
            return None

        response.raise_for_status()

        return response.json()

    except requests.RequestException:
        return None


# Generate the actual poster image URL
def get_movie_poster(movie_details):

    if not movie_details:
        return None

    poster_path = movie_details.get("poster_path")

    if not poster_path:
        return None

    return (
        "https://image.tmdb.org/t/p/w500"
        f"{poster_path}"
    )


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
