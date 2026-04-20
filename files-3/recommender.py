"""
Movie Recommendation System
Machine Learning Project — College Submission
Author: [Your Name]
Date: April 2026
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────
#  1. CONTENT-BASED FILTERING
# ─────────────────────────────────────────────

class ContentBasedRecommender:
    """
    Recommends movies based on their content features (genre, description).
    Uses TF-IDF vectorization and cosine similarity.
    """

    def __init__(self):
        self.tfidf = TfidfVectorizer(stop_words='english')
        self.similarity_matrix = None
        self.movies_df = None

    def fit(self, movies_df: pd.DataFrame):
        """
        Train the content-based model.

        Parameters:
            movies_df (DataFrame): Must have columns ['movieId', 'title', 'genres']
        """
        self.movies_df = movies_df.reset_index(drop=True)

        # Combine genres into a single text feature
        self.movies_df['features'] = self.movies_df['genres'].str.replace('|', ' ')

        # Build TF-IDF matrix
        tfidf_matrix = self.tfidf.fit_transform(self.movies_df['features'])

        # Compute cosine similarity
        self.similarity_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)
        print(f"[Content-Based] Model trained on {len(movies_df)} movies.")

    def recommend(self, movie_title: str, top_n: int = 5) -> pd.DataFrame:
        """
        Get top-N movie recommendations similar to the given title.

        Parameters:
            movie_title (str): Title of the movie to base recommendations on
            top_n (int): Number of recommendations to return

        Returns:
            DataFrame with recommended movies and similarity scores
        """
        if self.movies_df is None:
            raise ValueError("Model not trained. Call fit() first.")

        # Find the movie index
        matches = self.movies_df[self.movies_df['title'].str.lower() == movie_title.lower()]
        if matches.empty:
            # Try partial match
            matches = self.movies_df[self.movies_df['title'].str.lower().str.contains(movie_title.lower())]
        if matches.empty:
            raise ValueError(f"Movie '{movie_title}' not found in dataset.")

        idx = matches.index[0]
        sim_scores = list(enumerate(self.similarity_matrix[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

        # Exclude the movie itself
        sim_scores = [(i, s) for i, s in sim_scores if i != idx][:top_n]

        indices = [i for i, _ in sim_scores]
        scores = [round(s, 4) for _, s in sim_scores]

        result = self.movies_df.iloc[indices][['movieId', 'title', 'genres']].copy()
        result['similarity_score'] = scores
        return result.reset_index(drop=True)


# ─────────────────────────────────────────────
#  2. COLLABORATIVE FILTERING (USER-BASED)
# ─────────────────────────────────────────────

class CollaborativeFilteringRecommender:
    """
    User-based collaborative filtering using cosine similarity on rating matrix.
    Finds similar users and recommends movies they liked.
    """

    def __init__(self, n_similar_users: int = 10):
        self.n_similar_users = n_similar_users
        self.user_movie_matrix = None
        self.user_similarity = None

    def fit(self, ratings_df: pd.DataFrame):
        """
        Train collaborative filtering model.

        Parameters:
            ratings_df (DataFrame): Must have columns ['userId', 'movieId', 'rating']
        """
        # Build user-movie matrix (fill missing with 0)
        self.user_movie_matrix = ratings_df.pivot_table(
            index='userId', columns='movieId', values='rating', fill_value=0
        )

        # Compute user-user cosine similarity
        self.user_similarity = cosine_similarity(self.user_movie_matrix)
        self.user_similarity_df = pd.DataFrame(
            self.user_similarity,
            index=self.user_movie_matrix.index,
            columns=self.user_movie_matrix.index
        )
        print(f"[Collaborative] Model trained on {len(self.user_movie_matrix)} users.")

    def recommend(self, user_id: int, top_n: int = 5) -> pd.DataFrame:
        """
        Recommend movies for a given user.

        Parameters:
            user_id (int): Target user ID
            top_n (int): Number of recommendations

        Returns:
            DataFrame of recommended movie IDs with predicted scores
        """
        if self.user_movie_matrix is None:
            raise ValueError("Model not trained. Call fit() first.")

        if user_id not in self.user_movie_matrix.index:
            raise ValueError(f"User {user_id} not found in training data.")

        # Get top similar users
        sim_scores = self.user_similarity_df[user_id].sort_values(ascending=False)
        similar_users = sim_scores.iloc[1:self.n_similar_users + 1].index.tolist()

        # Movies already rated by the target user
        rated_movies = set(
            self.user_movie_matrix.loc[user_id][self.user_movie_matrix.loc[user_id] > 0].index
        )

        # Aggregate scores from similar users
        recommendations = {}
        for sim_user in similar_users:
            weight = sim_scores[sim_user]
            user_ratings = self.user_movie_matrix.loc[sim_user]
            for movie_id, rating in user_ratings[user_ratings > 0].items():
                if movie_id not in rated_movies:
                    recommendations[movie_id] = recommendations.get(movie_id, 0) + weight * rating

        if not recommendations:
            return pd.DataFrame(columns=['movieId', 'predicted_score'])

        rec_df = pd.DataFrame(list(recommendations.items()), columns=['movieId', 'predicted_score'])
        rec_df = rec_df.sort_values('predicted_score', ascending=False).head(top_n)
        rec_df['predicted_score'] = rec_df['predicted_score'].round(4)
        return rec_df.reset_index(drop=True)


# ─────────────────────────────────────────────
#  3. MATRIX FACTORIZATION (SVD)
# ─────────────────────────────────────────────

class SVDRecommender:
    """
    Matrix Factorization using Truncated SVD (similar to Netflix Prize approach).
    Decomposes the user-movie rating matrix into latent factors.
    """

    def __init__(self, n_components: int = 20):
        self.n_components = n_components
        self.svd = TruncatedSVD(n_components=n_components, random_state=42)
        self.user_factors = None
        self.movie_factors = None
        self.user_movie_matrix = None

    def fit(self, ratings_df: pd.DataFrame):
        """
        Train SVD model.

        Parameters:
            ratings_df (DataFrame): Must have columns ['userId', 'movieId', 'rating']
        """
        self.user_movie_matrix = ratings_df.pivot_table(
            index='userId', columns='movieId', values='rating', fill_value=0
        )

        # Decompose: U * Sigma * Vt
        self.user_factors = self.svd.fit_transform(self.user_movie_matrix)
        self.movie_factors = self.svd.components_.T
        print(f"[SVD] Variance explained: {self.svd.explained_variance_ratio_.sum():.2%}")

    def recommend(self, user_id: int, top_n: int = 5) -> pd.DataFrame:
        """
        Recommend movies using reconstructed rating predictions.

        Parameters:
            user_id (int): Target user ID
            top_n (int): Number of recommendations

        Returns:
            DataFrame of recommended movie IDs with predicted ratings
        """
        if self.user_movie_matrix is None:
            raise ValueError("Model not trained. Call fit() first.")

        if user_id not in self.user_movie_matrix.index:
            raise ValueError(f"User {user_id} not found.")

        user_idx = self.user_movie_matrix.index.get_loc(user_id)
        user_vec = self.user_factors[user_idx]

        # Predict ratings for all movies
        predicted_ratings = np.dot(user_vec, self.movie_factors.T)

        # Already-rated movies
        rated_movies = set(
            self.user_movie_matrix.columns[self.user_movie_matrix.iloc[user_idx] > 0]
        )

        all_movies = self.user_movie_matrix.columns.tolist()
        recs = [
            (movie, round(pred, 4))
            for movie, pred in zip(all_movies, predicted_ratings)
            if movie not in rated_movies
        ]
        recs = sorted(recs, key=lambda x: x[1], reverse=True)[:top_n]

        return pd.DataFrame(recs, columns=['movieId', 'predicted_rating'])


# ─────────────────────────────────────────────
#  4. HYBRID RECOMMENDER
# ─────────────────────────────────────────────

class HybridRecommender:
    """
    Combines Content-Based and Collaborative Filtering for better accuracy.
    Uses weighted average of scores from both models.
    """

    def __init__(self, content_weight: float = 0.4, collab_weight: float = 0.6):
        self.content_weight = content_weight
        self.collab_weight = collab_weight
        self.content_model = ContentBasedRecommender()
        self.collab_model = CollaborativeFilteringRecommender()
        self.movies_df = None

    def fit(self, movies_df: pd.DataFrame, ratings_df: pd.DataFrame):
        self.movies_df = movies_df
        self.content_model.fit(movies_df)
        self.collab_model.fit(ratings_df)
        print("[Hybrid] Both models trained successfully.")

    def recommend(self, user_id: int, liked_movie: str, top_n: int = 5) -> pd.DataFrame:
        """
        Hybrid recommendation combining both approaches.

        Parameters:
            user_id (int): User to recommend for
            liked_movie (str): A movie the user likes (for content-based part)
            top_n (int): Number of recommendations

        Returns:
            DataFrame with recommended movies and hybrid scores
        """
        content_recs = self.content_model.recommend(liked_movie, top_n=top_n * 2)
        collab_recs = self.collab_model.recommend(user_id, top_n=top_n * 2)

        # Normalize scores to [0, 1]
        def normalize(series):
            mn, mx = series.min(), series.max()
            return (series - mn) / (mx - mn + 1e-9)

        content_recs['norm_score'] = normalize(content_recs['similarity_score']) * self.content_weight
        collab_recs['norm_score'] = normalize(collab_recs['predicted_score']) * self.collab_weight

        # Merge on movieId
        merged = pd.merge(
            content_recs[['movieId', 'norm_score']],
            collab_recs[['movieId', 'norm_score']],
            on='movieId', how='outer', suffixes=('_c', '_cf')
        ).fillna(0)

        merged['hybrid_score'] = merged['norm_score_c'] + merged['norm_score_cf']
        merged = merged.sort_values('hybrid_score', ascending=False).head(top_n)

        # Attach movie titles
        result = merged.merge(self.movies_df[['movieId', 'title', 'genres']], on='movieId', how='left')
        result['hybrid_score'] = result['hybrid_score'].round(4)
        return result[['movieId', 'title', 'genres', 'hybrid_score']].reset_index(drop=True)


# ─────────────────────────────────────────────
#  5. EVALUATION METRICS
# ─────────────────────────────────────────────

def precision_at_k(recommended: list, relevant: list, k: int) -> float:
    """Precision@K: fraction of top-K recommendations that are relevant."""
    recommended_k = recommended[:k]
    hits = len(set(recommended_k) & set(relevant))
    return hits / k if k > 0 else 0.0


def recall_at_k(recommended: list, relevant: list, k: int) -> float:
    """Recall@K: fraction of relevant items found in top-K."""
    recommended_k = recommended[:k]
    hits = len(set(recommended_k) & set(relevant))
    return hits / len(relevant) if relevant else 0.0


def mean_average_precision(recommendations: dict, ground_truth: dict, k: int = 10) -> float:
    """
    Mean Average Precision (MAP@K) across all users.

    Parameters:
        recommendations: {user_id: [movie_id, ...]}
        ground_truth: {user_id: [relevant_movie_id, ...]}
    """
    aps = []
    for user_id, recs in recommendations.items():
        if user_id not in ground_truth:
            continue
        relevant = ground_truth[user_id]
        ap = 0.0
        hits = 0
        for i, movie in enumerate(recs[:k]):
            if movie in relevant:
                hits += 1
                ap += hits / (i + 1)
        aps.append(ap / min(len(relevant), k) if relevant else 0)
    return round(np.mean(aps), 4) if aps else 0.0


def rmse(actual_ratings: list, predicted_ratings: list) -> float:
    """Root Mean Squared Error for rating prediction."""
    actual = np.array(actual_ratings)
    predicted = np.array(predicted_ratings)
    return round(np.sqrt(np.mean((actual - predicted) ** 2)), 4)
