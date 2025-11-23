from src.preprocess import load_movies, preprocess_movies
from src.recommender import recommend_movie

def main():
    print("📌 Loading Movies Dataset...")
    df = load_movies()

    print("📌 Preprocessing descriptions...")
    df, tfidf_matrix, tfidf = preprocess_movies(df)

    print("\n🎥 Movie Recommendation System Ready!")

    user_input = input("\nEnter a movie title: ")

    try:
        print("\n🎯 Top Recommendations:\n")
        results = recommend_movie(user_input, df, tfidf_matrix)

        for i, row in results.iterrows():
            print(f"📌 {row['title']}")
            print(f"   ➤ {row['description'][:200]}...\n")

    except ValueError as e:
        print("❌", e)

if __name__ == "__main__":
    main()
