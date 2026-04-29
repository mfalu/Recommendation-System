from preprocessing import load_data, preprocess_data
from models import RecommenderSystem
import pandas as pd

def test_search():
    print("Loading data...")
    movies, ratings, tags = load_data()
    if movies is None:
        print("Failed to load data")
        return

    print("Preprocessing data...")
    movies_processed, ratings_processed = preprocess_data(movies, ratings, tags)
    
    print("Initializing Recommender System...")
    recommender = RecommenderSystem(movies_processed, ratings_processed)
    
    # Test Case: Search for "toy cowboy"
    query = "A toy cowboy and astronaut"
    print(f"\n--- Test Case: Search for '{query}' ---")
    results = recommender.search_by_description(query)
    
    print(results[['title', 'genres', 'year', 'similarity_score']])
    
    # Verify
    if not results.empty:
        # Check if Toy Story is in the top results
        has_toy_story = results['title'].str.contains('Toy Story').any()
        print(f"Verification: Results contain 'Toy Story'? {has_toy_story}")
        
        # Check scores
        print(f"Top Similarity Score: {results.iloc[0]['similarity_score']:.4f}")
    else:
        print("No results found.")

if __name__ == "__main__":
    test_search()
