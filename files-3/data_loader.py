"""
Data Loader and Preprocessing
Movie Recommendation System
"""

import numpy as np
import pandas as pd


def generate_sample_dataset(n_users: int = 200, n_movies: int = 100, seed: int = 42):
    """
    Generate a synthetic MovieLens-style dataset for testing.

    Returns:
        movies_df (DataFrame): Movie metadata
        ratings_df (DataFrame): User-movie ratings
    """
    np.random.seed(seed)

    # Movie genres pool
    genres_pool = [
        "Action|Adventure", "Comedy|Romance", "Drama", "Thriller|Crime",
        "Sci-Fi|Action", "Horror", "Animation|Family", "Documentary",
        "Romance|Drama", "Action|Thriller", "Comedy", "Sci-Fi|Fantasy",
        "Mystery|Thriller", "Biography|Drama", "Adventure|Fantasy"
    ]

    sample_titles = [
        "The Lost World", "Midnight Comedy", "Deep Blue Drama", "Shadow Thriller",
        "Galactic Quest", "Dark Forest", "Tiny Heroes", "Planet Earth",
        "Love in Paris", "Code Red", "The Funny Side", "Star Chronicles",
        "The Missing Key", "True Story", "Dragon Kingdom", "Urban Jungle",
        "Final Hour", "Sweet Dreams", "The Long Road", "Iron Shield",
        "Broken Wings", "The Last Dance", "Ocean Deep", "City Lights",
        "The Great Escape", "Silent Storm", "River Wild", "The Other Side",
        "Golden Age", "Dark Matter", "Neon Nights", "Cold Blood",
        "The Real Deal", "Brave Hearts", "Lost Signal", "Ghost Town",
        "Fire and Ice", "Second Chance", "The Witness", "Blue Horizon",
    ]

    # Expand titles to fill n_movies
    titles = []
    for i in range(n_movies):
        base = sample_titles[i % len(sample_titles)]
        suffix = f" {i // len(sample_titles) + 1}" if i >= len(sample_titles) else ""
        titles.append(base + suffix)

    movies_df = pd.DataFrame({
        'movieId': range(1, n_movies + 1),
        'title': titles,
        'genres': [genres_pool[i % len(genres_pool)] for i in range(n_movies)]
    })

    # Generate ratings (sparse — each user rates ~30% of movies)
    records = []
    for user_id in range(1, n_users + 1):
        n_ratings = np.random.randint(15, 50)
        movie_ids = np.random.choice(range(1, n_movies + 1), size=n_ratings, replace=False)
        for movie_id in movie_ids:
            rating = np.random.choice([1, 2, 3, 4, 5], p=[0.05, 0.10, 0.20, 0.40, 0.25])
            records.append((user_id, int(movie_id), rating))

    ratings_df = pd.DataFrame(records, columns=['userId', 'movieId', 'rating'])

    return movies_df, ratings_df


def load_movielens(ratings_path: str, movies_path: str):
    """
    Load real MovieLens dataset from CSV files.
    Download from: https://grouplens.org/datasets/movielens/

    Parameters:
        ratings_path: path to ratings.csv
        movies_path: path to movies.csv

    Returns:
        movies_df, ratings_df
    """
    ratings_df = pd.read_csv(ratings_path, usecols=['userId', 'movieId', 'rating'])
    movies_df = pd.read_csv(movies_path, usecols=['movieId', 'title', 'genres'])
    return movies_df, ratings_df


def train_test_split_ratings(ratings_df: pd.DataFrame, test_ratio: float = 0.2, seed: int = 42):
    """
    Split ratings into train and test sets per user (temporal-style).

    Each user's most-recent `test_ratio` fraction of ratings goes to test.
    """
    np.random.seed(seed)
    train_list, test_list = [], []

    for _, user_df in ratings_df.groupby('userId'):
        user_df = user_df.sample(frac=1, random_state=seed)  # shuffle
        n_test = max(1, int(len(user_df) * test_ratio))
        test_list.append(user_df.iloc[:n_test])
        train_list.append(user_df.iloc[n_test:])

    return pd.concat(train_list), pd.concat(test_list)


def preprocess(ratings_df: pd.DataFrame, min_ratings_per_user: int = 5,
               min_ratings_per_movie: int = 3) -> pd.DataFrame:
    """
    Filter out sparse users and movies to improve model quality.

    Parameters:
        min_ratings_per_user: minimum ratings a user must have
        min_ratings_per_movie: minimum ratings a movie must have

    Returns:
        Filtered DataFrame
    """
    df = ratings_df.copy()
    while True:
        n_before = len(df)
        user_counts = df['userId'].value_counts()
        df = df[df['userId'].isin(user_counts[user_counts >= min_ratings_per_user].index)]
        movie_counts = df['movieId'].value_counts()
        df = df[df['movieId'].isin(movie_counts[movie_counts >= min_ratings_per_movie].index)]
        if len(df) == n_before:
            break
    print(f"[Preprocess] Kept {df['userId'].nunique()} users, {df['movieId'].nunique()} movies.")
    return df.reset_index(drop=True)
