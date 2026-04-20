# Movie Recommendation System
### Machine Learning College Project

---

## Overview

A complete machine learning-based movie recommendation system implementing four algorithms:

- **Content-Based Filtering** — recommends movies similar in genre/features
- **Collaborative Filtering** — finds users with similar tastes and recommends their favourites
- **SVD (Matrix Factorization)** — latent factor model for rating prediction
- **Hybrid Recommender** — combines content-based and collaborative for best results

---

## Project Structure

```
movie_recommendation/
├── main.py                  ← Run this to see all models in action
├── src/
│   ├── recommender.py       ← All ML model implementations
│   └── data_loader.py       ← Data loading, preprocessing, train/test split
├── data/                    ← Place MovieLens dataset here (optional)
├── docs/
│   └── Project_Report.docx  ← Full project report
└── README.md
```

---

## Setup & Installation

### Requirements
- Python 3.8+
- pip

### Install dependencies

```bash
pip install numpy pandas scikit-learn
```

### Run the project

```bash
python main.py
```

---

## Using Real Data (MovieLens)

1. Download the MovieLens dataset from https://grouplens.org/datasets/movielens/
2. Place `ratings.csv` and `movies.csv` in the `data/` folder
3. In `main.py`, replace the sample data line with:

```python
from src.data_loader import load_movielens
movies_df, ratings_df = load_movielens('data/movies.csv', 'data/ratings.csv')
```

---

## Algorithms Explained

### 1. Content-Based Filtering
Uses TF-IDF vectorization on movie genres and computes cosine similarity between movies. Recommends movies most similar to a target movie.

### 2. Collaborative Filtering (User-Based)
Builds a user-movie rating matrix, computes cosine similarity between users, and recommends movies that similar users have rated highly.

### 3. SVD Matrix Factorization
Applies Truncated SVD to decompose the rating matrix into latent user and movie factors. Predicts unseen ratings by reconstructing the matrix.

### 4. Hybrid Recommender
Combines content-based and collaborative scores using a weighted average (default: 40% content + 60% collaborative).

---

## Evaluation Metrics

| Metric | Purpose |
|---|---|
| Precision@K | % of top-K recommendations that are relevant |
| Recall@K | % of relevant items found in top-K |
| MAP@K | Mean Average Precision across all users |
| RMSE | Rating prediction error (SVD) |

---

## Sample Output

```
Recommendations similar to 'The Lost World':
  Urban Jungle     — Action|Adventure  (score: 1.0)
  Neon Nights      — Action|Adventure  (score: 1.0)

Collaborative Filtering (User 1):
  True Story 3     — Thriller|Crime    (predicted: 10.35)
  Neon Nights 2    — Comedy            (predicted: 9.99)

Evaluation:
  MAP@10:       0.0448
  Precision@5:  0.2000
  RMSE:         2.7198
```

---

## Technologies Used

- **Python** — core language
- **NumPy / Pandas** — data manipulation
- **Scikit-learn** — TF-IDF, cosine similarity, SVD

---

*Submitted as part of Machine Learning coursework.*
