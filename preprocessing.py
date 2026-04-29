import pandas as pd
import numpy as np

def load_data():
    """
    Load datasets from CSV files.
    """
    try:
        movies = pd.read_csv('movies.csv')
        ratings = pd.read_csv('ratings.csv')
        tags = pd.read_csv('tags.csv')
        return movies, ratings, tags
    except FileNotFoundError as e:
        print(f"Error loading files: {e}")
        return None, None, None

def preprocess_data(movies, ratings, tags):
    """
    Merge datasets and clean missing values.
    Create a combined string column for NLP tasks.
    """
    # Merge ratings with movies to get movie titles
    # We keep the ratings df as is for Collaborative Filtering (User-Item matrix)
    
    # For Content-Based Filtering, we need to combine genres and tags
    # Group tags by movieId to get all tags for a movie in one string
    tags['tag'] = tags['tag'].fillna('')
    movie_tags = tags.groupby('movieId')['tag'].apply(lambda x: ' '.join(x)).reset_index()
    
    # Merge tags into movies
    movies_with_tags = pd.merge(movies, movie_tags, on='movieId', how='left')
    movies_with_tags['tag'] = movies_with_tags['tag'].fillna('')
    
    # Clean genres (replace '|' with space)
    movies_with_tags['genres'] = movies_with_tags['genres'].str.replace('|', ' ')
    
    # Create combined features column
    movies_with_tags['combined_features'] = movies_with_tags['title'] + ' ' + movies_with_tags['genres'] + ' ' + movies_with_tags['tag']
    
    # Extract year from title
    movies_with_tags['year'] = movies_with_tags['title'].str.extract(r'\((\d{4})\)')
    movies_with_tags['year'] = pd.to_numeric(movies_with_tags['year'], errors='coerce').fillna(0).astype(int)
    
    return movies_with_tags, ratings

if __name__ == "__main__":
    movies, ratings, tags = load_data()
    if movies is not None:
        movies_processed, ratings_processed = preprocess_data(movies, ratings, tags)
        print("Data loaded and processed successfully.")
        print(movies_processed.head())
