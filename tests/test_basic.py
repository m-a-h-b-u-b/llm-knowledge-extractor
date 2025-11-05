"""
LLM Knowledge Extractor
Author: Md Mahbubur Rahman
GitHub: https://github.com/m-a-h-b-u-b/llm-knowledge-extractor
"""

# -------------------------------------------------
# File: tests/test_basic.py
# Purpose:
#   Basic integration tests for the FastAPI app.
#   Covers edge cases and normal workflow for analyze + search.
# -------------------------------------------------

import requests

BASE_URL = "http://127.0.0.1:8000"

def test_empty_input():
    """
    Check that /analyze endpoint rejects empty input.
    Expect a 400 Bad Request.
    """
    payload = {'text': ''}
    response = requests.post(f"{BASE_URL}/analyze", json=payload)

    # Make sure server correctly handles empty input
    assert response.status_code == 400, f"Expected 400, got {response.status_code}"

def test_analyze_and_search():
    """
    Test normal workflow:
      1. Send a sample text to /analyze
      2. Confirm the response is either successful (200) or fallback (502)
      3. If successful, check that 'summary' exists
      4. Then test searching a keyword in /search
    """
    sample_text = (
        "OpenAI released a new model that improves speed and accuracy "
        "for many NLP tasks."
    )

    # Step 1: Call /analyze
    analyze_resp = requests.post(f"{BASE_URL}/analyze", json={'text': sample_text})
    assert analyze_resp.status_code in (200, 502), (
        f"Unexpected status code: {analyze_resp.status_code}"
    )

    if analyze_resp.status_code == 200:
        # Step 2: Check that the response has the expected fields
        analyze_data = analyze_resp.json()
        assert 'summary' in analyze_data, "Response missing 'summary' field"

        # Step 3: Try searching for a keyword
        search_resp = requests.get(f"{BASE_URL}/search", params={'q': 'openai'})
        assert search_resp.status_code == 200, f"Search failed: {search_resp.status_code}"
        search_data = search_resp.json()
        
        # Optional: make sure search returned at least 1 result
        assert search_data.get('count', 0) > 0, "Expected at least one search result"
