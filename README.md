# 🎵 RYM Music Analytics

An interactive music analytics dashboard built with Python,
Machine Learning and Streamlit, using the Rate Your Music
Top 5,000 releases dataset.

The project explores music ratings, genre distributions,
artist patterns and temporal trends, while implementing
a content-based recommendation system.

## Project Overview

RYM Music Analytics combines exploratory data analysis,
statistical analysis, SQL analytics, unsupervised learning
and recommendation techniques to uncover patterns in
music releases.

The project includes an interactive dashboard that allows
users to explore the dataset, investigate music clusters
and discover similar releases.

## Key Features

- Exploratory Data Analysis
- Music ratings and popularity analysis
- Artist and genre analytics
- Temporal analysis across decades
- SQL-based analytical queries
- K-Means clustering
- PCA dimensionality reduction
- Content-based music recommendations
- Recommendation system evaluation
- Interactive Streamlit dashboard

## Machine Learning Methodology

### Genre Clustering

The clustering pipeline combines:

- Multi-Hot Encoding for primary genres
- Multi-Hot Encoding for secondary genres
- TF-IDF for musical descriptors
- Weighted feature combination
- K-Means clustering
- PCA for dimensionality reduction and visualization

The selected model uses 12 clusters.

### Recommendation System

A content-based recommendation system was developed
using genre and descriptor features.

Cosine similarity is used to identify releases with
similar musical characteristics.

### Recommendation Evaluation

The system was evaluated on a sample of 100 releases,
with 10 recommendations generated for each release.

| Metric | Result |
|---|---:|
| Average Similarity | 0.603806 |
| Artist Diversity | 87.4% |
| Intra-List Diversity | 0.487274 |

## Dashboard

The Streamlit application contains six sections:

1. Overview
2. Music Recommendations
3. Genre Analytics
4. Cluster Explorer
5. Rating Distribution
6. Recommendation Evaluation

## Technologies

- Python
- Pandas
- NumPy
- SciPy
- Scikit-learn
- Matplotlib
- Seaborn
- SQLite
- Streamlit
- Jupyter Notebook

## Dataset

Source: gabepy — RYM Top 5000 Albums Expanded (Kaggle).

The analysis retains all 5,000 releases, including
non-album release types.

## Project Structure

    RYM-Music-Analytics/
    ├── app.py
    ├── data/
    │   └── processed/
    ├── notebooks/
    │   └── 01_data_inspection.ipynb
    ├── outputs/
    ├── .streamlit/
    ├── requirements.txt
    ├── .gitignore
    └── README.md

## Installation

Clone the repository:

    git clone [REPOSITORY_URL]

Navigate to the project directory:

    cd RYM-Music-Analytics

Install dependencies:

    pip install -r requirements.txt

Run the dashboard:

    streamlit run app.py

## Author

Ioannis Zelelidis

GitHub: https://github.com/jzel23
