import streamlit as st
import pandas as pd
import base64
import altair as alt
from preprocessing import load_data, preprocess_data
from models import RecommenderSystem
from utils import fetch_poster

# Page configuration
# Set page config
st.set_page_config(page_title="Movie Recommender", layout="wide")

# Custom CSS
st.markdown("""
<style>
.movie-card {
    background-color: #1e1e1e;
    border-radius: 10px;
    overflow: hidden;
    margin-bottom: 20px;
    height: 100%;
    display: flex;
    flex-direction: column;
}
.movie-poster-container {
    width: 100%;
    padding-top: 150%; /* 2:3 Aspect Ratio */
    position: relative;
    background-color: #000;
}
.movie-poster {
    position: absolute;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    object-fit: cover;
}
.movie-content {
    padding: 15px;
    flex-grow: 1;
    display: flex;
    flex-direction: column;
}
.movie-title {
    font-size: 16px;
    font-weight: bold;
    margin-bottom: 5px;
    line-height: 1.2;
}
.movie-info {
    font-size: 12px;
    color: #b0b0b0;
    margin-bottom: 3px;
}
.match-score {
    color: #4CAF50;
    font-weight: bold;
    margin-top: 5px;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def initialize_system():
    """
    Initialize the recommender system.
    Cached to avoid reloading on every interaction.
    """
    with st.spinner('Loading data and training models... This may take a minute.'):
        movies, ratings, tags = load_data()
        if movies is not None:
            movies_processed, ratings_processed = preprocess_data(movies, ratings, tags)
            recommender = RecommenderSystem(movies_processed, ratings_processed)
            return recommender, movies_processed
        return None, None

def get_image_base64(url):
    import requests
    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            return base64.b64encode(response.content).decode()
    except:
        pass
    return None

# 1x1 Gray Pixel Base64
PLACEHOLDER_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="

def display_stats(recommendations):
    st.markdown("### 📊 Analysis")
    col1, col2 = st.columns(2)
    
    with col1:
        # Genre Distribution
        all_genres = [g for sublist in recommendations['genres'].str.split(' ') for g in sublist]
        genre_counts = pd.Series(all_genres).value_counts().reset_index()
        genre_counts.columns = ['genre', 'count']
        
        # Base chart
        base = alt.Chart(genre_counts).encode(
            x=alt.X('count', title='Count', axis=alt.Axis(grid=False)),
            y=alt.Y('genre', sort='-x', title=None, axis=alt.Axis(grid=False))
        )
        
        # Bars
        bars = base.mark_bar(color='#4c78a8').encode(
            tooltip=['genre', 'count']
        )
        
        # Text labels
        text = base.mark_text(
            align='left',
            baseline='middle',
            dx=3
        ).encode(
            text='count'
        )
        
        chart = (bars + text).properties(title="Genre Distribution", height=300)
        st.altair_chart(chart, use_container_width=True)
        
    with col2:
        # Year Distribution
        chart2 = alt.Chart(recommendations).mark_bar(color='#59a14f').encode(
            x=alt.X('year', bin=True, title='Release Year', axis=alt.Axis(format='d', grid=False)),
            y=alt.Y('count()', title='Count', axis=alt.Axis(grid=False, tickMinStep=1)),
            tooltip=['count()']
        ).properties(title="Release Year Distribution", height=300)
        st.altair_chart(chart2, use_container_width=True)

def display_movies_grid(movies_df):
    # Iterate in chunks of 5 for row-based layout
    for i in range(0, len(movies_df), 5):
        cols = st.columns(5)
        batch = movies_df.iloc[i:i+5]
        
        for idx, (_, row) in enumerate(batch.iterrows()):
            with cols[idx]:
                poster_url = fetch_poster(row['title'])
                img_b64 = get_image_base64(poster_url)
                
                if img_b64:
                    img_src = f"data:image/jpeg;base64,{img_b64}"
                else:
                    # Use local placeholder
                    img_src = f"data:image/png;base64,{PLACEHOLDER_B64}"
                    # st.error(f"Failed to load poster for {row['title']}") # Debug output

                # Explanation field might not exist in search results
                explanation_html = ""
                if 'explanation' in row:
                    explanation_html = f'<div class="movie-info"><em>{row["explanation"]}</em></div>'
                
                # Score field varies
                score_html = ""
                if 'hybrid_score' in row:
                    score_html = f'<div class="movie-info match-score">Match: {row["hybrid_score"]:.2f}</div>'
                elif 'similarity_score' in row:
                    score_html = f'<div class="movie-info match-score">Score: {row["similarity_score"]:.2f}</div>'

                st.markdown(f"""
<div class="movie-card">
<div class="movie-poster-container">
<img src="{img_src}" class="movie-poster">
</div>
<div class="movie-content">
<div class="movie-title">{row['title']}</div>
<div class="movie-info">{row['year']} | {row['genres'].split(' ')[0]}</div>
{score_html}
{explanation_html}
</div>
</div>
""", unsafe_allow_html=True)

                with st.expander("More Info", expanded=False):
                    st.write(f"**Genres:** {row['genres'].replace(' ', ', ')}")
                    if 'tag' in row and row['tag']:
                        st.write(f"**Tags:** {row['tag']}")

def main():
    st.title("🎬 Movie Recommendation System")
    st.markdown("### AI-Powered Hybrid Recommendations")

    # Initialize system
    recommender, movies = initialize_system()
    
    if recommender is None:
        st.error("Failed to load data. Please check if the CSV files exist.")
        return

    # Sidebar for settings
    st.sidebar.header("User Preferences")
    
    with st.sidebar.expander("⚙️ Model Settings", expanded=True):
        # User ID selection (for personalization simulation)
        user_ids = [1, 2, 3, 4, 5] # Example users
        selected_user = st.selectbox("Select User ID", user_ids)
        
        # Hybrid Weights
        st.subheader("Hybrid Model Weights")
        weight_cf = st.slider("Collaborative Filtering Weight", 0.0, 1.0, 0.5, 0.1)
        weight_content = st.slider("Content-Based Weight", 0.0, 1.0, 0.5, 0.1)
    
    with st.sidebar.expander("🔍 Filter Settings", expanded=True):
        # Filters
        all_genres = sorted(list(set([g for sublist in movies['genres'].str.split(' ') for g in sublist if g])))
        selected_genres = st.multiselect("Filter by Genre", all_genres)
        min_year = st.slider("Minimum Release Year", 1900, 2023, 1990)
    
    # Normalize weights
    total_weight = weight_cf + weight_content
    if total_weight > 0:
        normalized_cf = weight_cf / total_weight
        normalized_content = weight_content / total_weight
    else:
        normalized_cf = 0.5
        normalized_content = 0.5

    # Main content
    tab1, tab2 = st.tabs(["🎯 Recommendations", "🔍 Find by Description"])
    
    with tab1:
        st.subheader("Select a Movie you like:")
        movie_list = movies['title'].values
        selected_movie = st.selectbox("Search for a movie...", movie_list)
        
        if st.button("Get Recommendations"):
            if selected_movie:
                st.markdown("### 🍿 Recommended Movies")
                
                # Get recommendations
                recommendations = recommender.get_hybrid_recommendations(
                    userId=selected_user,
                    title=selected_movie,
                    weight_cf=normalized_cf,
                    weight_content=normalized_content,
                    top_n=10,
                    target_genres=selected_genres,
                    min_year=min_year
                )
                
                if not recommendations.empty:
                    display_stats(recommendations)
                    display_movies_grid(recommendations)
                else:
                    st.warning("No recommendations found. Try adjusting your filters.")
            
            # Show model info in an expander instead of a column to save space
            with st.expander("ℹ️ How this works"):
                st.info(f"""
                **Hybrid Model Config:**
                - CF Weight: {normalized_cf:.2f}
                - Content Weight: {normalized_content:.2f}
                
                **Logic:**
                1. **Collaborative Filtering (CF)**: Predicts ratings based on similar users.
                2. **Content-Based Filtering**: Finds movies with similar genres/tags.
                3. **Hybrid**: Combines scores.
                """)

    with tab2:
        st.subheader("Describe what you want to watch")
        
        # Quick Search Chips
        st.markdown("Try these:")
        cols = st.columns(4)
        examples = ["Space adventure", "Romantic comedy", "Action hero", "Post-apocalyptic"]
        
        clicked_example = None
        for i, ex in enumerate(examples):
            if cols[i].button(ex):
                clicked_example = ex
        
        if clicked_example:
            user_query = st.text_area("Enter a description", value=clicked_example, height=100)
        else:
            user_query = st.text_area("Enter a description (e.g., 'A robot falls in love in space')", height=100)
        
        if st.button("Search Movies"):
            if user_query:
                st.markdown("### 🎬 Search Results")
                results = recommender.search_by_description(user_query)
                
                if not results.empty:
                    display_movies_grid(results)
                else:
                    st.warning("No movies found matching your description.")

if __name__ == "__main__":
    main()
