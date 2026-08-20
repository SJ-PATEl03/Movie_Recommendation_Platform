import pandas as pd
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Load Kaggle dataset
movies = pd.read_csv("tmdb_5000_movies.csv")


# Select required columns
movies = movies[['title', 'overview']]

# Remove missing values
movies['overview'] = movies['overview'].fillna('')


# TF-IDF
tfidf = TfidfVectorizer(stop_words='english')

tfidf_matrix = tfidf.fit_transform(movies['overview'])


# Cosine similarity
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)


# Recommendation function
def recommend(movie):

    movie_indices = pd.Series(
        movies.index,
        index=movies['title'].str.lower()
    ).drop_duplicates()

    movie = movie.lower()

    if movie not in movie_indices:
        return []

    idx = movie_indices[movie]

    similarity_scores = list(
        enumerate(cosine_sim[idx])
    )

    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )

    # Top 5 similar movies
    similarity_scores = similarity_scores[1:6]

    movie_indices_list = [i[0] for i in similarity_scores]

    return movies.iloc[movie_indices_list]['title'].tolist()


# Streamlit UI
st.title("🎬 Movie Recommendation System")

st.write("Select a movie to get 5 similar movie recommendations.")


movie_list = movies['title'].values

selected_movie = st.selectbox(
    "Select a movie",
    movie_list
)


if st.button("Recommend"):

    recommendations = recommend(selected_movie)

    if recommendations:

        st.subheader("Recommended Movies")

        for movie in recommendations:
            st.write("🎥", movie)

    else:

        st.error("Movie not found.")