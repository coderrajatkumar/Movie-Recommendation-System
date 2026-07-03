import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Optional


class MovieRecommender:
    def __init__(self) -> None:
        self.movies: pd.DataFrame = pd.DataFrame()
        self.similarity_matrix: Optional[pd.DataFrame] = None
        self.vectorizer = TfidfVectorizer(stop_words="english")

    def load_data(self, path: str) -> None:
        self.movies = pd.read_csv(path)
        required_columns = {"title"}
        if not required_columns.issubset(self.movies.columns):
            raise ValueError(f"CSV file must contain columns: {required_columns}")
        self.movies = self.movies.fillna("")
        self.movies["feature_corpus"] = self._build_feature_corpus()

    def _clean_text(self, text: str) -> str:
        return str(text).replace("|", " ").strip().lower()

    def _build_feature_corpus(self) -> pd.Series:
        features = [
            self.movies["title"].astype(str),
            self.movies.get("genres", ""),
            self.movies.get("overview", ""),
            self.movies.get("director", ""),
            self.movies.get("cast", ""),
            self.movies.get("keywords", ""),
        ]
        corpus = features[0]
        for feature in features[1:]:
            corpus = corpus + " " + feature.astype(str)
        return corpus.apply(self._clean_text)

    def fit(self) -> None:
        if self.movies.empty:
            raise ValueError("No movie data loaded. Call load_data(path) first.")
        tfidf_matrix = self.vectorizer.fit_transform(self.movies["feature_corpus"])
        cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
        self.similarity_matrix = pd.DataFrame(
            cosine_sim, index=self.movies.index, columns=self.movies.index
        )

    def recommend(self, title: str, top_n: int = 10) -> List[dict]:
        if self.similarity_matrix is None:
            raise ValueError("Model not fitted. Call fit() before recommend().")

        title_lower = title.strip().lower()
        title_matches = self.movies[self.movies["title"].str.lower() == title_lower]
        if title_matches.empty:
            raise ValueError(f"Movie title not found: {title}")

        movie_idx = title_matches.index[0]
        scores = self.similarity_matrix.loc[movie_idx].sort_values(ascending=False)
        recommendations = []
        for idx in scores.index:
            if idx == movie_idx:
                continue
            recommendations.append(
                {
                    "title": self.movies.at[idx, "title"],
                    "genres": self.movies.at[idx, "genres"],
                    "score": float(scores.at[idx]),
                }
            )
            if len(recommendations) >= top_n:
                break
        return recommendations

    def recommend_for_profile(self, favorite_titles: List[str], top_n: int = 10) -> List[dict]:
        if self.similarity_matrix is None:
            raise ValueError("Model not fitted. Call fit() before recommend_for_profile().")

        favorite_indices = []
        for title in favorite_titles:
            matches = self.movies[self.movies["title"].str.lower() == title.strip().lower()]
            if not matches.empty:
                favorite_indices.append(matches.index[0])

        if not favorite_indices:
            raise ValueError("None of the favorite movie titles were found in the dataset.")

        avg_scores = self.similarity_matrix.loc[favorite_indices].mean(axis=0)
        avg_scores = avg_scores.sort_values(ascending=False)

        recommendations = []
        for idx in avg_scores.index:
            if idx in favorite_indices:
                continue
            recommendations.append(
                {
                    "title": self.movies.at[idx, "title"],
                    "genres": self.movies.at[idx, "genres"],
                    "score": float(avg_scores.at[idx]),
                }
            )
            if len(recommendations) >= top_n:
                break
        return recommendations

    def get_movie_titles(self) -> List[str]:
        return self.movies["title"].tolist()
