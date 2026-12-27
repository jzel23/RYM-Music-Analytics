
import streamlit as st
import pandas as pd
import numpy as np

from scipy.sparse import load_npz
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

# Page configuration
st.set_page_config(
    page_title="RYM Music Analytics",
    page_icon="🎵",
    layout="wide"
)

# Custom CSS Styling
st.markdown("""
<style>

/* Main content */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Main titles */
h1 {
    color: #F9FAFB;
    font-weight: 700;
}

/* Section headings */
h2, h3 {
    color: #C4B5FD;
    font-weight: 600;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background-color: #1F2937;
    border: 1px solid #374151;
    padding: 18px;
    border-radius: 12px;
}

/* Metric labels */
div[data-testid="stMetricLabel"] {
    color: #D1D5DB;
}

/* Metric values */
div[data-testid="stMetricValue"] {
    color: #A78BFA;
    font-weight: 700;
}

/* Buttons */
.stButton > button {
    background-color: #8B5CF6;
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    padding: 0.5rem 1rem;
}

.stButton > button:hover {
    background-color: #7C3AED;
    color: white;
    border: none;
}

/* Dataframes */
div[data-testid="stDataFrame"] {
    border: 1px solid #374151;
    border-radius: 10px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #111827;
}

</style>
""", unsafe_allow_html=True)

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"

# Load data
@st.cache_data
def load_data():
    return pd.read_csv(DATA_DIR / "music_releases.csv")

@st.cache_resource
def load_features():
    return load_npz(DATA_DIR / "music_features.npz")

music_df = load_data()
X_weighted = load_features()

# Load recommendation evaluation files
@st.cache_data
def load_evaluation():
    return pd.read_csv(
        BASE_DIR / "outputs" / "recommendation_evaluation.csv"
    )

@st.cache_data
def load_recommendation_metrics():
    return pd.read_csv(
        BASE_DIR / "outputs" / "recommendation_metrics.csv"
    )

evaluation_df = load_evaluation()
recommendation_metrics = load_recommendation_metrics()

# Recommendation function
def recommend_similar_releases(release_name, artist_name, top_n=10):

    matches = music_df[
        (music_df["release_name"] == release_name) &
        (music_df["artist_name"] == artist_name)
    ]

    if matches.empty:
        return None

    release_index = matches.index[0]

    similarity_scores = cosine_similarity(
        X_weighted[release_index],
        X_weighted
    ).flatten()

    similarity_scores[release_index] = -1

    top_indices = np.argsort(similarity_scores)[-top_n:][::-1]

    results = music_df.iloc[top_indices][
        ["release_name", "artist_name", "avg_rating"]
    ].copy()

    results["similarity"] = similarity_scores[top_indices]

    return results.reset_index(drop=True)




# SIDEBAR NAVIGATION

st.sidebar.markdown("""
# 🎵 RYM Analytics
<small style="color:#9CA3AF;">
Music Discovery & Insights
</small>
""", unsafe_allow_html=True)

st.sidebar.divider()

st.sidebar.markdown("### Navigation")

page = st.sidebar.radio(
    "Select a section",
    [
        "Overview",
        "Music Recommendations",
        "Genre Analytics",
        "Cluster Explorer",
        "Rating Distribution",
        "Recommendation Evaluation"
    ],
    label_visibility="collapsed"
)
st.sidebar.divider()

st.sidebar.markdown("""
### About the Project

An interactive music analytics
dashboard combining:

- Data Analysis
- Machine Learning
- Genre Clustering
- Recommendation Systems

""")

st.sidebar.caption("Dataset: RYM Top 5,000 Releases")
st.sidebar.caption("Built with Python & Streamlit")

# Dashboard header
st.title("RYM Music Analytics")
st.write("Explore music releases and discover similar albums.")


# PAGE 1: OVERVIEW

# PAGE 1: OVERVIEW
if page == "Overview":

    st.title("🎵 RYM Music Analytics")

    st.markdown("""
    Explore the Rate Your Music Top 5,000 releases dataset
    through data analysis, machine learning and music
    recommendation techniques.

    Discover musical patterns, explore genre relationships
    and find similar releases through content-based filtering.
    """)

    st.divider()

    st.subheader("Dataset at a Glance")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Total Releases",
            f"{len(music_df):,}"
        )

    with col2:
        st.metric(
            "Unique Artists",
            f"{music_df['artist_name'].nunique():,}"
        )

    with col3:
        st.metric(
            "Average Rating",
            f"{music_df['avg_rating'].mean():.2f} / 5"
        )

    with col4:
        year_range = (
            f"{music_df['release_year'].min()} – "
            f"{music_df['release_year'].max()}"
        )
        st.metric(
            "Release Period",
            year_range
        )

    st.divider()

    st.subheader("Explore the Dashboard")

    st.divider()

    st.subheader("Project Methodology")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **Data Analysis**

        - Data cleaning and preprocessing
        - Exploratory Data Analysis
        - Statistical analysis of ratings
        - Genre and artist analysis
        - Temporal analysis
        - SQL analytics
        """)

        st.markdown("""
        **Machine Learning**

        - Multi-Hot Encoding
        - TF-IDF feature extraction
        - K-Means clustering
        - Principal Component Analysis
        """)

    with col2:
        st.markdown("""
        **Recommendation System**

        - Content-based filtering
        - Cosine similarity
        - Similarity-based recommendations
        - Recommendation evaluation
        """)

        st.markdown("""
        **Technologies**

        - Python
        - Pandas & NumPy
        - Scikit-learn
        - Matplotlib & Seaborn
        - SQLite
        - Streamlit
        """)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **🎧 Music Recommendations**

        Discover similar releases using a
        content-based recommendation system.

        **🎸 Genre Analytics**

        Explore the most frequent primary genres
        across the dataset.
        """)

    with col2:
        st.markdown("""
        **🧩 Cluster Explorer**

        Investigate music clusters created
        using machine learning.

        **📊 Rating Distribution**

        Examine how ratings are distributed
        across the 5,000 releases.
        """)

    st.divider()

    st.subheader("Key Findings")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **Dataset Insights**

        - 5,000 music releases from 1954 to 2022.
        - 2,089 unique artists.
        - 494 unique primary genres.
        - Average community rating of 3.54/5.
        - 63.68% of releases have ratings between 3.5 and 4.0.
        """)

        st.markdown("""
        **Genre Clustering**

        - 12 clusters identified using K-Means.
        - Genre and descriptor features combined.
        - Largest cluster contains approximately 48.18% of releases.
        """)

    with col2:
        st.markdown("""
        **Temporal Analysis**

        - The 2010s represent the largest decade in the dataset.
        - Statistically significant rating differences
          were identified across decades.
        """)

        st.markdown("""
        **Recommendation System**

        - Average similarity: 0.604.
        - Artist diversity: 87.4%.
        - Intra-list diversity: 0.487.
        - Evaluation performed on 100 releases.
        """)
        
    st.divider()

    st.subheader("About the Dataset")

    st.markdown("""
    The project uses the **RYM Top 5,000 Albums Expanded**
    dataset, sourced from Kaggle.

    The dataset contains information about music releases,
    including artist names, release years, community ratings,
    rating counts, primary genres, secondary genres and
    musical descriptors.

    The analysis retains all 5,000 records, including
    non-album release types, to preserve the full dataset.
    """)

    st.caption(
        "Dataset source: gabepy — RYM Top 5000 Albums Expanded (Kaggle)"
    )

# PAGE 2: MUSIC RECOMMENDATIONS
elif page == "Music Recommendations":

    st.header("Discover Similar Music")

    artists = sorted(music_df["artist_name"].unique())

    selected_artist = st.selectbox(
        "Select an artist:",
        artists
    )

    artist_releases = music_df[
        music_df["artist_name"] == selected_artist
    ]

    selected_release = st.selectbox(
        "Select a release:",
        sorted(artist_releases["release_name"].unique())
    )

    selected_data = artist_releases[
        artist_releases["release_name"] == selected_release
    ].iloc[0]

    st.subheader("Release Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Average Rating",
            f"{selected_data['avg_rating']:.2f} / 5"
        )

    with col2:
        st.metric(
            "Release Year",
            int(selected_data["release_year"])
        )

    with col3:
        st.metric(
            "Release Type",
            selected_data["release_type"]
        )

    col4, col5 = st.columns(2)

    with col4:
        st.metric(
            "Rating Count",
            f"{selected_data['rating_count']:,}"
        )

    with col5:
        st.metric(
            "Review Count",
            f"{selected_data['review_count']:,}"
        )

    top_n = st.slider(
        "Number of recommendations:",
        min_value=5,
        max_value=20,
        value=10
    )

    if st.button("Find Similar Releases"):

        recommendations = recommend_similar_releases(
            selected_release,
            selected_artist,
            top_n
        )

        st.subheader("Recommended Releases")

        display_recommendations = recommendations.copy()

        display_recommendations["avg_rating"] = (
            display_recommendations["avg_rating"].round(2)
        )

        display_recommendations["similarity"] = (
            display_recommendations["similarity"].round(3)
        )

        display_recommendations = display_recommendations.rename(
            columns={
                "release_name": "Release",
                "artist_name": "Artist",
                "avg_rating": "Average Rating",
                "similarity": "Similarity Score"
            }
        )

        st.dataframe(
        display_recommendations,
        use_container_width=True,
        hide_index=True,
        column_config={
          "Average Rating": st.column_config.NumberColumn(
            "Average Rating",
            format="%.2f ⭐"
        ),
        "Similarity Score": st.column_config.ProgressColumn(
            "Similarity",
            format="%.1f%%",
            min_value=0,
            max_value=1
        )
           }
        )



# PAGE 3: GENRE ANALYTICS
elif page == "Genre Analytics":

    st.title("🎸 Genre Analytics")

    st.markdown("""
    Explore the musical landscape of the dataset
    through primary genre distributions.
    """)

    # Calculate genre frequencies
    genre_counts = (
        music_df["primary_genres"]
        .dropna()
        .str.split(",")
        .explode()
        .str.strip()
        .value_counts()
    )

    # KPI metrics
    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Unique Primary Genres",
            f"{len(genre_counts):,}"
        )

    with col2:
        st.metric(
            "Most Frequent Genre",
            genre_counts.index[0]
        )

    st.divider()

    st.subheader("Most Popular Primary Genres")

    top_n_genres = st.slider(
        "Number of genres to display",
        min_value=5,
        max_value=30,
        value=15
    )

    top_genres = genre_counts.head(top_n_genres)

    st.bar_chart(
        top_genres,
        horizontal=True,
        color="#A78BFA"
    )

    st.divider()

    st.subheader("Genre Frequency Table")

    genre_table = top_genres.reset_index()
    genre_table.columns = [
        "Primary Genre",
        "Release Count"
    ]

    st.dataframe(
        genre_table,
        use_container_width=True,
        hide_index=True
    )


# PAGE 4: CLUSTER EXPLORER

# PAGE 4: CLUSTER EXPLORER
elif page == "Cluster Explorer":

    st.title("🧩 Music Cluster Explorer")

    st.markdown("""
    Explore music groups identified through
    K-Means clustering using genres and descriptors.
    """)

    # Cluster labels
    cluster_names = {
        0: "Progressive Rock",
        1: "Alternative Rock",
        2: "Hard Rock / Metal",
        3: "Hip Hop",
        4: "Psychedelic / Dream Pop",
        5: "Folk / Singer-Songwriter",
        6: "Diverse / Mixed",
        7: "Pop Rock",
        8: "Indie Rock",
        9: "Art Pop",
        10: "Post-Punk",
        11: "Post-Rock"
    }

    # Cluster selection
    selected_cluster = st.selectbox(
        "Select a music cluster:",
        sorted(music_df["cluster_12"].unique()),
        format_func=lambda x: (
            f"Cluster {x} — {cluster_names[x]}"
        )
    )

    cluster_data = music_df[
        music_df["cluster_12"] == selected_cluster
    ]

    st.subheader(
        f"Cluster {selected_cluster}: "
        f"{cluster_names[selected_cluster]}"
    )

    # Cluster KPIs
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Total Releases",
            f"{len(cluster_data):,}"
        )

    with col2:
        st.metric(
            "Average Rating",
            f"{cluster_data['avg_rating'].mean():.2f} / 5"
        )

    with col3:
        st.metric(
            "Average Release Year",
            f"{cluster_data['release_year'].mean():.0f}"
        )

    with col4:
        st.metric(
            "Share of Dataset",
            f"{len(cluster_data) / len(music_df) * 100:.1f}%"
        )

    st.divider()

    # Genre profile
    st.subheader("Most Common Primary Genres")

    cluster_genres = (
        cluster_data["primary_genres"]
        .dropna()
        .str.split(",")
        .explode()
        .str.strip()
        .value_counts()
        .head(10)
    )

    st.bar_chart(
        cluster_genres,
        horizontal=True,
        color="#A78BFA"
    )

    st.divider()

    # Release table
    st.subheader("Top Rated Releases in This Cluster")

    cluster_releases = (
        cluster_data[
            [
                "release_name",
                "artist_name",
                "avg_rating",
                "release_year"
            ]
        ]
        .sort_values("avg_rating", ascending=False)
        .head(20)
        .copy()
    )

    cluster_releases = cluster_releases.rename(
        columns={
            "release_name": "Release",
            "artist_name": "Artist",
            "avg_rating": "Average Rating",
            "release_year": "Year"
        }
    )

    st.dataframe(
        cluster_releases,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Average Rating": st.column_config.NumberColumn(
                "Average Rating",
                format="%.2f ⭐"
            )
        }
    )



# PAGE 5: RATING DISTRIBUTION
elif page == "Rating Distribution":

    st.title("📊 Rating Distribution")

    st.markdown("""
    Analyze how community ratings are distributed
    across the Rate Your Music Top 5,000 releases.
    """)

    # Rating KPIs
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Average Rating",
            f"{music_df['avg_rating'].mean():.3f}"
        )

    with col2:
        st.metric(
            "Median Rating",
            f"{music_df['avg_rating'].median():.2f}"
        )

    with col3:
        st.metric(
            "Standard Deviation",
            f"{music_df['avg_rating'].std():.3f}"
        )

    st.divider()

    # Rating category distribution
    st.subheader("Releases by Rating Category")

    rating_distribution = (
        music_df["rating_category"]
        .value_counts()
        .reindex([
            "Below 2.5",
            "2.5 - 3.0",
            "3.0 - 3.5",
            "3.5 - 4.0",
            "4.0 - 4.5",
            "4.5 - 5.0"
        ], fill_value=0)
    )

    st.bar_chart(
        rating_distribution,
        color="#A78BFA"
    )

    st.divider()

    # Detailed table
    st.subheader("Rating Category Breakdown")

    rating_table = pd.DataFrame({
        "Rating Category": rating_distribution.index,
        "Release Count": rating_distribution.values,
        "Percentage": (
            rating_distribution.values /
            len(music_df) * 100
        )
    })

    rating_table["Percentage"] = (
        rating_table["Percentage"].round(2)
    )

    st.dataframe(
        rating_table,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Percentage": st.column_config.NumberColumn(
                "Percentage",
                format="%.2f%%"
            )
        }
    )
# PAGE 6: RECOMMENDATION EVALUATION
elif page == "Recommendation Evaluation":

    st.title("📈 Recommendation System Evaluation")

    st.markdown("""
    Evaluate the performance of the content-based
    recommendation system using a sample of 100 releases.
    """)

    st.divider()

    st.subheader("Evaluation Metrics")

    col1, col2, col3 = st.columns(3)

    metrics = recommendation_metrics.set_index("metric")["value"]

    with col1:
        st.metric(
            "Average Similarity",
            f"{metrics['Average Similarity']:.3f}"
        )

    with col2:
        st.metric(
            "Artist Diversity",
            f"{metrics['Artist Diversity']:.1f}%"
        )

    with col3:
        st.metric(
            "Intra-List Diversity",
            f"{metrics['Intra-List Diversity']:.3f}"
        )

    st.divider()

    st.subheader("What Do These Metrics Measure?")

    st.markdown("""
    - **Average Similarity:** Measures how similar the recommended
      releases are to the selected release.

    - **Artist Diversity:** Measures the percentage of recommendations
      coming from artists different from the selected artist.

    - **Intra-List Diversity:** Measures how different the recommended
      releases are from one another.
    """)

    st.divider()

    st.subheader("Average Similarity Distribution")

    st.markdown("""
    Distribution of average similarity scores
    across the 100 evaluated releases.
    """)

    similarity_distribution = pd.cut(
        evaluation_df["avg_similarity"],
        bins=10
    ).value_counts().sort_index()

    similarity_distribution.index = (
        similarity_distribution.index.astype(str)
    )

    st.bar_chart(
        similarity_distribution,
        color="#A78BFA"
    )
    st.divider()

    st.subheader("Artist Diversity Distribution")

    st.markdown("""
    Percentage of recommendations coming from
    artists different from the selected artist.
    """)

    diversity_distribution = (
        evaluation_df["artist_diversity_pct"]
        .value_counts()
        .sort_index()
    )

    st.bar_chart(
        diversity_distribution,
        color="#A78BFA"
    )

    st.divider()

    st.subheader("Intra-List Diversity Distribution")

    st.markdown("""
    Distribution of diversity scores among
    the recommended releases.
    """)

    ild_distribution = pd.cut(
        evaluation_df["intra_list_diversity"],
        bins=10
    ).value_counts().sort_index()

    ild_distribution.index = (
        ild_distribution.index.astype(str)
    )

    st.bar_chart(
        ild_distribution,
        color="#A78BFA"
    )

    st.divider()

    st.subheader("Detailed Evaluation Results")

    evaluation_table = evaluation_df.copy()

    evaluation_table = evaluation_table.rename(
        columns={
            "release_name": "Selected Release",
            "artist_name": "Artist",
            "avg_similarity": "Average Similarity",
            "artist_diversity_pct": "Artist Diversity (%)",
            "intra_list_diversity": "Intra-List Diversity"
        }
    )

    st.dataframe(
        evaluation_table,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Average Similarity": st.column_config.NumberColumn(
                "Average Similarity",
                format="%.3f"
            ),
            "Artist Diversity (%)": st.column_config.NumberColumn(
                "Artist Diversity (%)",
                format="%.1f%%"
            ),
            "Intra-List Diversity": st.column_config.NumberColumn(
                "Intra-List Diversity",
                format="%.3f"
            )
        }
    )
    
    st.subheader("Evaluation Summary")

    st.write(
        f"The recommendation system was evaluated on "
        f"**{len(evaluation_df)} releases**, with 10 recommendations "
        f"generated for each release."
    )
