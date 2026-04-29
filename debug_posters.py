from utils import fetch_poster
import requests

def test_api():
    print("Testing TMDB API...")
    
    # Test Case 1: Known Movie
    title = "Toy Story"
    print(f"\nFetching poster for '{title}'...")
    url = fetch_poster(title)
    print(f"URL: {url}")
    
    if "tmdb.org" in url:
        print("✅ URL format looks correct.")
        # Try to reach the image
        try:
            response = requests.head(url)
            print(f"Image Status Code: {response.status_code}")
            if response.status_code == 200:
                print("✅ Image is accessible.")
            else:
                print("❌ Image is NOT accessible.")
        except Exception as e:
            print(f"❌ Error checking image: {e}")
    else:
        print("⚠️ Returned placeholder or invalid URL.")

    # Test Case 2: Another Movie
    title = "The Matrix"
    print(f"\nFetching poster for '{title}'...")
    url = fetch_poster(title)
    print(f"URL: {url}")

if __name__ == "__main__":
    test_api()
