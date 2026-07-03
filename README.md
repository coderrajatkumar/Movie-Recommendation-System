# Movie Recommendation System

A content-based movie recommender built with Python, pandas, and scikit-learn.

## What it does
- Loads movie metadata from a CSV file
- Builds a combined content representation from movie title, genres, overview, director, cast, and keywords
- Uses TF-IDF vectorization and cosine similarity to rank movies
- Recommends similar movies based on a selected title or a small favorite movie profile

## Setup
1. Create a Python environment.
2. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the example

```bash
python src/main.py --movie "The Matrix" --top-n 5
```

## Features
- Content-based filtering
- `pandas` data handling
- `sklearn` TF-IDF vectorization and cosine similarity
- Command-line usage with fallback sample dataset

## Files
- `src/movie_recommender.py` — recommender implementation
- `src/main.py` — command-line entry point
- `data/movies_sample.csv` — sample movie dataset
