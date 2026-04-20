"""
Main Demo Script — Movie Recommendation System
Run this file to see all three models in action.

Usage:
    python main.py

Requirements:
    pip install numpy pandas scikit-learn
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from src.data_loader import generate_sample_dataset, train_test_split_ratings, preprocess
from src.recommender import (
    ContentBasedRecommender,
    CollaborativeFilteringRecommender,
    SVDRecommender,
    HybridRecommender,
    precision_at_k,
    recall_at_k,
    mean_average_precision,
    rmse,
)


def print_section(title: str):
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def main():
    print_section("MOVIE RECOMMENDATION SYSTEM")
    print("  Machine Learning College Project")
    print("  Algorithms: Content-Based | Collaborative | SVD | Hybrid")

    # ── 1. Load & preprocess data ──────────────────────────────
    print_section("1. DATA LOADING")
    movies_df, ratings_df = generate_sample_dataset(n_users=200, n_movies=100)
    ratings_df = preprocess(ratings_df)
    train_df, test_df = train_test_split_ratings(ratings_df, test_ratio=0.2)

    print(f"  Movies:          {len(movies_df)}")
    print(f"  Total ratings:   {len(ratings_df)}")
    print(f"  Train ratings:   {len(train_df)}")
    print(f"  Test ratings:    {len(test_df)}")
    print(f"  Unique users:    {ratings_df['userId'].nunique()}")

    # ── 2. Content-Based Filtering ─────────────────────────────
    print_section("2. CONTENT-BASED FILTERING")
    cb = ContentBasedRecommender()
    cb.fit(movies_df)

    sample_movie = movies_df.iloc[0]['title']
    print(f"\n  Recommendations similar to: '{sample_movie}'")
    cb_recs = cb.recommend(sample_movie, top_n=5)
    print(cb_recs.to_string(index=False))

    # ── 3. Collaborative Filtering ─────────────────────────────
    print_section("3. COLLABORATIVE FILTERING (User-Based)")
    cf = CollaborativeFilteringRecommender(n_similar_users=10)
    cf.fit(train_df)

    sample_user = train_df['userId'].iloc[0]
    print(f"\n  Recommendations for user {sample_user}:")
    cf_recs = cf.recommend(sample_user, top_n=5)
    cf_with_titles = cf_recs.merge(movies_df[['movieId', 'title', 'genres']], on='movieId', how='left')
    print(cf_with_titles.to_string(index=False))

    # ── 4. SVD Matrix Factorization ────────────────────────────
    print_section("4. SVD MATRIX FACTORIZATION")
    svd = SVDRecommender(n_components=20)
    svd.fit(train_df)

    print(f"\n  Recommendations for user {sample_user} (SVD):")
    svd_recs = svd.recommend(sample_user, top_n=5)
    svd_with_titles = svd_recs.merge(movies_df[['movieId', 'title', 'genres']], on='movieId', how='left')
    print(svd_with_titles.to_string(index=False))

    # ── 5. Hybrid Recommender ──────────────────────────────────
    print_section("5. HYBRID RECOMMENDER")
    hybrid = HybridRecommender(content_weight=0.4, collab_weight=0.6)
    hybrid.fit(movies_df, train_df)

    print(f"\n  Hybrid recommendations for user {sample_user}, based on '{sample_movie}':")
    hybrid_recs = hybrid.recommend(sample_user, liked_movie=sample_movie, top_n=5)
    print(hybrid_recs.to_string(index=False))

    # ── 6. Model Evaluation ────────────────────────────────────
    print_section("6. MODEL EVALUATION")

    # Build ground truth from test set (movies rated >= 4)
    ground_truth = {}
    for user_id, group in test_df.groupby('userId'):
        relevant = group[group['rating'] >= 4]['movieId'].tolist()
        if relevant:
            ground_truth[user_id] = relevant

    # Evaluate Collaborative Filtering
    cf_recommendations = {}
    for user_id in list(ground_truth.keys())[:50]:  # sample 50 users for speed
        try:
            recs = cf.recommend(user_id, top_n=10)
            cf_recommendations[user_id] = recs['movieId'].tolist()
        except Exception:
            pass

    map_score = mean_average_precision(cf_recommendations, ground_truth, k=10)

    # Precision and Recall for a single user
    test_user = list(cf_recommendations.keys())[0]
    prec = precision_at_k(cf_recommendations[test_user], ground_truth[test_user], k=5)
    rec = recall_at_k(cf_recommendations[test_user], ground_truth[test_user], k=5)

    print(f"\n  Collaborative Filtering Metrics:")
    print(f"    MAP@10:        {map_score}")
    print(f"    Precision@5:   {prec:.4f}")
    print(f"    Recall@5:      {rec:.4f}")

    # SVD RMSE on test set
    test_sample = test_df.sample(min(500, len(test_df)), random_state=42)
    actual, predicted = [], []
    for _, row in test_sample.iterrows():
        try:
            user_idx = svd.user_movie_matrix.index.get_loc(row['userId'])
            if row['movieId'] in svd.user_movie_matrix.columns:
                movie_idx = list(svd.user_movie_matrix.columns).index(row['movieId'])
                pred = float(svd.user_factors[user_idx] @ svd.movie_factors[movie_idx])
                pred = max(1.0, min(5.0, pred))
                actual.append(row['rating'])
                predicted.append(pred)
        except Exception:
            pass

    if actual:
        rmse_score = rmse(actual, predicted)
        print(f"\n  SVD Rating Prediction:")
        print(f"    RMSE:          {rmse_score}")
        print(f"    Test samples:  {len(actual)}")

    print_section("DONE")
    print("  All models completed successfully.")
    print("  See src/recommender.py for full implementation details.")
    print()


if __name__ == "__main__":
    main()
