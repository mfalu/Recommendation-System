from preprocessing import load_data, preprocess_data
from models import RecommenderSystem
import pandas as pd

def test_features():
    print("Loading data...")
    movies, ratings, tags = load_data()
    if movies is None:
        print("Failed to load data")
        return

    print("Preprocessing data...")
    movies_processed, ratings_processed = preprocess_data(movies, ratings, tags)
    
    print("Initializing Recommender System...")
    recommender = RecommenderSystem(movies_processed, ratings_processed)
    
    # Test Case 1: Filter by Genre (Animation)
    print("\n--- Test Case 1: Filter by Genre (Animation) ---")
    recs_animation = recommender.get_hybrid_recommendations(
        userId=1, 
        title='Toy Story (1995)', 
        target_genres=['Animation']
    )
    print(recs_animation[['title', 'genres', 'year', 'explanation']])
    
    # Verify
    if not recs_animation.empty:
        all_animation = recs_animation['genres'].str.contains('Animation').all()
        print(f"Verification: All recommendations contain 'Animation'? {all_animation}")
    else:
        print("No recommendations found.")

    # Test Case 2: Filter by Year (>= 2000)
    print("\n--- Test Case 2: Filter by Year (>= 2000) ---")
    recs_year = recommender.get_hybrid_recommendations(
        userId=1, 
        title='Toy Story (1995)', 
        min_year=2000
    )
    print(recs_year[['title', 'genres', 'year', 'explanation']])
    
    # Verify
    if not recs_year.empty:
        all_new = (recs_year['year'] >= 2000).all()
        print(f"Verification: All recommendations are from year 2000 or later? {all_new}")
    else:
        print("No recommendations found.")

    # Test Case 3: Explanation
    print("\n--- Test Case 3: Check Explanations ---")
    if not recs_animation.empty:
        has_explanation = recs_animation['explanation'].str.len() > 0
        print(f"Verification: All recommendations have explanations? {has_explanation.all()}")
        print("Sample Explanation:", recs_animation.iloc[0]['explanation'])

if __name__ == "__main__":
    test_features()
