from utils import fetch_poster

def test_titles():
    # Case 1: Title with year (as in dataset)
    title_with_year = "Toy Story (1995)"
    print(f"Searching for: '{title_with_year}'")
    url1 = fetch_poster(title_with_year)
    print(f"Result: {url1}")
    
    # Case 2: Title without year
    title_clean = "Toy Story"
    print(f"Searching for: '{title_clean}'")
    url2 = fetch_poster(title_clean)
    print(f"Result: {url2}")

    if "placeholder" in url1 and "tmdb" in url2:
        print("\nCONCLUSION: The year in the title is causing the search to fail.")
    else:
        print("\nCONCLUSION: Both work or both fail.")

if __name__ == "__main__":
    test_titles()
