# LLM Knowledge Extractor - Prototype

Hey there! This is a **prototype backend** that takes text, analyzes it using an LLM (or a local fallback), extracts keywords, and lets you search past analyses. Think of it as a “quick way to get summaries, topics, sentiment, and confidence” from any text you throw at it.

---

## **Setup & Run Instructions**

Here’s how to get it running on your machine:

1. **Grab the code** and go into the project folder:

    ```bash
    git clone <repo_url>
    cd llm-knowledge-extractor
    ```

2. **Set up a virtual environment** (highly recommended):

    ```bash
    python -m venv .venv
    source .venv/bin/activate   # Linux/Mac
    .venv\Scripts\activate     # Windows
    ```

3. **Install the dependencies**:

    ```bash
    pip install -r requirements.txt
    ```

4. **Optional:** Hook it up to OpenAI for real LLM magic:

    ```bash
    cp .env.example .env
    # edit .env and paste your OpenAI API key
    export OPENAI_API_KEY="sk-..."
    ```

5. **Run the API**:

    ```bash
    uvicorn main:app --reload --host 0.0.0.0 --port 8000
    ```

6. **Check out the interactive docs** in your browser:  
   [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)  
   You can test endpoints directly from here—super handy!

---

## **Why I built it this way**

- **FastAPI** makes spinning up a REST API super quick.  
- **SQLite** keeps it simple—no heavy database setup.  
- **SQLModel** gives us typed models and easy database access without extra boilerplate.  
- The LLM integration is flexible: if you have an API key, it uses OpenAI; otherwise, it falls back to a local deterministic analyzer.  
- Keyword extraction happens locally, so it’s fast and predictable.  
- Overall, this setup was meant for clarity and speed—easy to iterate on in under 2 hours.

---

## **Trade-offs & Limitations**

- Keyword extraction is **heuristic-based**, not fancy NLP tagging, to keep it fast.  
- No auth, user accounts, or rate-limiting—this is a prototype.  
- LLM output parsing is simple: either JSON or fallback text; results may vary slightly depending on the model.  
- No batch processing or advanced confidence metrics yet—these could be added later.  
