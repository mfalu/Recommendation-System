import streamlit as st
import requests

@st.cache_data(ttl=3600)
def fetch_poster(title):
    """
    Fetch the movie poster URL from TMDB API.
    Cached for 1 hour to optimize performance.
    """
    # Access API key from secrets
    try:
        api_key = st.secrets["tmdb_api_key"]
    except FileNotFoundError:
        # Fallback for scripts running outside Streamlit (e.g. diagnostic scripts)
        # In a real production env, use os.environ or a .env file loaded by python-dotenv
        api_key = "7be9f930e4468135965227ada723d231" 
    
    base_url = "https://api.themoviedb.org/3/search/movie"
    image_base_url = "https://image.tmdb.org/t/p/w500"
    
    try:
        # Remove year from title (e.g., "Toy Story (1995)" -> "Toy Story")
        import re
        clean_title = re.sub(r'\s*\(\d{4}\)', '', title).strip()
        
        response = requests.get(base_url, params={
            'api_key': api_key,
            'query': clean_title
        }, timeout=5) # Add timeout for safety
        
        if response.status_code == 200:
            data = response.json()
            if data['results']:
                poster_path = data['results'][0].get('poster_path')
                if poster_path:
                    return image_base_url + poster_path
    except Exception as e:
        print(f"Error fetching poster for {title}: {e}")
        
    # Return a default placeholder image if no poster found
    return "https://via.placeholder.com/500x750?text=No+Image"
