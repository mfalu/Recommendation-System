import requests
import base64
from utils import fetch_poster

def test_base64():
    title = "Toy Story"
    print(f"Fetching poster for '{title}'...")
    url = fetch_poster(title)
    print(f"URL: {url}")
    
    if "tmdb" in url:
        try:
            print("Downloading image...")
            response = requests.get(url, timeout=10)
            print(f"Status Code: {response.status_code}")
            
            if response.status_code == 200:
                b64 = base64.b64encode(response.content).decode()
                print(f"Base64 length: {len(b64)}")
                print(f"First 50 chars: {b64[:50]}")
                
                # Create a simple HTML file to test rendering
                html = f'<img src="data:image/jpeg;base64,{b64}" width="200">'
                with open("test_image.html", "w") as f:
                    f.write(html)
                print("Created test_image.html. Please check if it opens.")
            else:
                print("Failed to download image.")
        except Exception as e:
            print(f"Error: {e}")
    else:
        print("Got placeholder URL.")

if __name__ == "__main__":
    test_base64()
