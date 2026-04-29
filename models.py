import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel, cosine_similarity
from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split
from surprise import accuracy
from sentence_transformers import SentenceTransformer

class RecommenderSystem:
    def __init__(self, movies, ratings):
        self.movies = movies
        self.ratings = ratings
        self.tfidf_matrix = None
        self.cosine_sim = None
        self.svd_model = None
        self.trainset = None
        self.testset = None
        
        # Initialize models
        self._prepare_content_model()
        self._prepare_cf_model()

    def _prepare_content_model(self):
        """
        Prepare Embeddings and Cosine Similarity matrix for Content-Based Filtering.
        Using Sentence Transformers for semantic understanding.
        """
        # Initialize Sentence Transformer model
        # Using a lightweight model for speed/performance trade-off
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Generate embeddings for all movies
        # We need to ensure we're passing a list of strings
        self.embeddings = self.encoder.encode(self.movies['combined_features'].tolist(), show_progress_bar=True)
        
        # Calculate Cosine Similarity Matrix
        self.cosine_sim = cosine_similarity(self.embeddings, self.embeddings)

    def search_by_description(self, query, top_n=10):
        """
        Search for movies based on a text description.
        """
        try:
            # Transform the query into a vector (semantic embedding)
            query_vec = self.encoder.encode([query])
            
            # Calculate cosine similarity between query and all movies
            sim_scores = cosine_similarity(query_vec, self.embeddings).flatten()
            
            # Get top N indices
            related_indices = sim_scores.argsort()[:-top_n-1:-1]
            
            # Get scores
            scores = sim_scores[related_indices]
            
            # Create result DataFrame
            results = self.movies.iloc[related_indices].copy()
            results['similarity_score'] = scores
            
            # Filter out low relevance results (lowered threshold)
            results = results[results['similarity_score'] > 0.0]
            
            return results[['title', 'genres', 'year', 'similarity_score', 'tag']].reset_index(drop=True)
            
        except Exception as e:
            print(f"Error in search: {e}")
            return pd.DataFrame()

    def _prepare_cf_model(self):
        """
        Prepare SVD model for Collaborative Filtering.
        """
        reader = Reader(rating_scale=(0.5, 5.0))
        data = Dataset.load_from_df(self.ratings[['userId', 'movieId', 'rating']], reader)
        
        # Train on the FULL dataset for production
        self.trainset = data.build_full_trainset()
        self.svd_model = SVD()
        self.svd_model.fit(self.trainset)
        
        print("Collaborative Filtering model trained on full dataset.")

    def get_content_recommendations(self, title, top_n=10):
        """
        Get recommendations based on content similarity.
        """
        try:
            idx = self.movies[self.movies['title'] == title].index[0]
            sim_scores = list(enumerate(self.cosine_sim[idx]))
            sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
            sim_scores = sim_scores[1:top_n+1]
            movie_indices = [i[0] for i in sim_scores]
            return self.movies.iloc[movie_indices][['title', 'genres']].reset_index(drop=True)
        except IndexError:
            return pd.DataFrame()

    def get_hybrid_recommendations(self, userId, title, weight_cf=0.5, weight_content=0.5, top_n=10, target_genres=None, min_year=0):
        """
        Get recommendations using a hybrid approach with filtering and explainability.
        """
        try:
            idx = self.movies[self.movies['title'] == title].index[0]
            sim_scores = list(enumerate(self.cosine_sim[idx]))
            
            # Normalize content scores
            content_scores = {self.movies.iloc[i]['movieId']: score for i, score in sim_scores}
            
            # Get CF scores
            cf_scores = {}
            all_movie_ids = self.movies['movieId'].unique()
            
            # Predict only for movies that pass filters to save time
            filtered_movies = self.movies[self.movies['year'] >= min_year]
            if target_genres:
                # Filter movies that contain at least one of the target genres
                pattern = '|'.join(target_genres)
                filtered_movies = filtered_movies[filtered_movies['genres'].str.contains(pattern, case=False, na=False)]
            
            filtered_movie_ids = filtered_movies['movieId'].unique()
            
            hybrid_scores = []
            for movie_id in filtered_movie_ids:
                if movie_id in content_scores:
                    est = self.svd_model.predict(userId, movie_id).est
                    cf_score_norm = (est - 0.5) / 4.5
                    
                    final_score = (weight_cf * cf_score_norm) + (weight_content * content_scores.get(movie_id, 0))
                    
                    # Generate Explanation
                    explanation = []
                    if content_scores.get(movie_id, 0) > 0.3:
                        explanation.append("Similar plot/genres")
                    if cf_score_norm > 0.7:
                        explanation.append(f"Predicted rating: {est:.1f}/5")
                    
                    why_text = " & ".join(explanation) if explanation else "Hybrid Match"
                    
                    hybrid_scores.append((movie_id, final_score, why_text))
            
            # Create a DataFrame for scores
            score_df = pd.DataFrame(hybrid_scores, columns=['movieId', 'hybrid_score', 'explanation'])
            
            # Merge with movies to get details
            recommendations = pd.merge(score_df, self.movies, on='movieId')
            
            # Sort and return top N
            recommendations = recommendations.sort_values('hybrid_score', ascending=False)
            return recommendations.head(top_n)[['title', 'genres', 'year', 'hybrid_score', 'explanation', 'tag']]
            
        except IndexError:
            return pd.DataFrame()

if __name__ == "__main__":
    # Test the models
    from preprocessing import load_data, preprocess_data
    movies, ratings, tags = load_data()
    if movies is not None:
        movies_processed, ratings_processed = preprocess_data(movies, ratings, tags)
        recommender = RecommenderSystem(movies_processed, ratings_processed)
        
        print("\nContent-Based Recommendations for 'Toy Story (1995)':")
        print(recommender.get_content_recommendations('Toy Story (1995)'))
