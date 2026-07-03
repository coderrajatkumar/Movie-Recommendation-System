import argparse
from pathlib import Path
from movie_recommender import MovieRecommender


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Movie Recommendation System")
    parser.add_argument(
        "--movie",
        type=str,
        help="Movie title to find similar recommendations for.",
        default=None,
    )
    parser.add_argument(
        "--favorites",
        type=str,
        nargs="*",
        help="Favorite movie titles to build a preference profile.",
        default=None,
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=5,
        help="Number of recommendations to return.",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "data" / "movies_sample.csv"),
        help="Path to the movie dataset CSV file.",
    )
    return parser.parse_args()


def print_recommendations(recommendations):
    for rank, movie in enumerate(recommendations, start=1):
        print(f"{rank}. {movie['title']} ({movie['genres']}) — score: {movie['score']:.4f}")


def main() -> None:
    args = parse_args()
    recommender = MovieRecommender()
    recommender.load_data(args.data)
    recommender.fit()

    if args.favorites:
        print(f"Recommendations for favorite list: {args.favorites}\n")
        recommendations = recommender.recommend_for_profile(args.favorites, top_n=args.top_n)
    elif args.movie:
        print(f"Recommendations similar to: {args.movie}\n")
        recommendations = recommender.recommend(args.movie, top_n=args.top_n)
    else:
        sample_title = recommender.get_movie_titles()[0]
        print(f"No movie provided. Showing recommendations for '{sample_title}'\n")
        recommendations = recommender.recommend(sample_title, top_n=args.top_n)

    print_recommendations(recommendations)


if __name__ == "__main__":
    main()
