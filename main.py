"""
LLM Knowledge Extractor
Author: Md Mahbubur Rahman
GitHub: https://github.com/m-a-h-b-u-b/llm-knowledge-extractor
"""

# -------------------------------------------------
# File: main.py
# Purpose:
#   This is the main backend for the LLM Knowledge Extractor.
#   Basically, it takes text from users and 
#   gives you a nice structured analysis:
#       - a short summary
#       - a possible title
#       - key topics
#       - sentiment (positive/neutral/negative)
#       - confidence score
# -------------------------------------------------

import os
import re
import json
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from sqlmodel import SQLModel, Field, create_engine, Session, select
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
OPENAI_KEY = os.getenv('OPENAI_API_KEY', None)

# --- Stopwords for simple keyword filtering ---
STOPWORDS = {
    'the', 'and', 'is', 'in', 'to', 'a', 'of', 'that', 'it', 'on', 'for', 'with',
    'as', 'are', 'this', 'was', 'by', 'an', 'be', 'or', 'from', 'at', 'which',
    'you', 'we', 'have', 'has', 'but', 'not', 'they', 'their', 'his', 'her',
    'its', 'can', 'will', 'if', 'about', 'more'
}

# --- Simple keyword extraction ---
def extract_keywords(text: str, top_n: int = 3) -> List[str]:
    """
    Get top N meaningful words from a text.

    Steps:
      1. Lowercase the text.
      2. Extract words with at least 3 letters.
      3. Remove common stopwords.
      4. Count frequency and pick top N.

    Args:
        text: The input text.
        top_n: How many keywords to return.

    Returns:
        List of top keywords.
    """
    words = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
    filtered = [w for w in words if w not in STOPWORDS]

    # Count frequencies manually (human style)
    freq = {}
    for word in filtered:
        if word in freq:
            freq[word] += 1
        else:
            freq[word] = 1

    # Sort by frequency descending, then alphabetically
    sorted_words = sorted(freq.items(), key=lambda x: (-x[1], x[0]))
    top_keywords = [w for w, _ in sorted_words[:top_n]]
    return top_keywords


# --- Call LLM or fallback ---
async def call_llm(text: str) -> dict:
    """
    Analyze text using LLM or fallback mock.

    Returns:
      - summary
      - title
      - topics
      - sentiment
      - confidence
    """
    if not OPENAI_KEY:
        # Use simple mock if no API key
        short_summary = text.strip()
        if len(short_summary) > 200:
            short_summary = short_summary[:300] + "..."
        title = short_summary.split("\n")[0][:60]
        keywords = extract_keywords(text, 6)
        topics = keywords[:3] if keywords else ["general"]
        sentiment = "neutral"
        confidence = min(1.0, 0.35 + len(text)/2000)
        return {
            "summary": short_summary,
            "title": title,
            "topics": topics,
            "sentiment": sentiment,
            "confidence": round(confidence, 2)
        }

    # Try calling OpenAI
    try:
        import openai
        openai.api_key = OPENAI_KEY

        prompt = (
            "Analyze the following text and return JSON with:\n"
            "summary (1-2 sentences), title (or null), topics (3 short), "
            "sentiment (positive|neutral|negative), confidence (0-1)\n\n"
            f"Text:\n{text}"
        )

        response = openai.ChatCompletion.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=300
        )

        raw = response.choices[0].message.content.strip()

        try:
            data = json.loads(raw)
        except Exception:
            # Try to extract JSON if LLM added extra text
            m = re.search(r"(\{.*\})", raw, re.S)
            if m:
                data = json.loads(m.group(1))
            else:
                # fallback
                data = {
                    "summary": raw,
                    "title": None,
                    "topics": [],
                    "sentiment": "neutral",
                    "confidence": 0.5
                }

        # Ensure all keys exist
        data["topics"] = (data.get("topics") or [])[:3]
        data["sentiment"] = data.get("sentiment") or "neutral"
        data["confidence"] = float(data.get("confidence") or 0.5)
        data["summary"] = data.get("summary") or ""
        data["title"] = data.get("title")
        return data

    except Exception as e:
        raise RuntimeError(f"LLM call failed: {e}") from e


# --- DB Model ---
class Analysis(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    text: str
    summary: str
    title: Optional[str] = None
    topics: str = "[]"
    sentiment: str = "neutral"
    keywords: str = "[]"
    confidence: float = 0.0


# --- DB setup ---
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./data.db")
engine = create_engine(DATABASE_URL, echo=False)
SQLModel.metadata.create_all(engine)

# --- FastAPI app ---
app = FastAPI(title="LLM Knowledge Extractor")


# --- Request / Response models ---
class AnalyzeRequest(BaseModel):
    text: str

class AnalyzeResponse(BaseModel):
    id: int
    summary: str
    metadata: dict


# --- POST /analyze ---
@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(req: AnalyzeRequest):
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Empty input")

    keywords = extract_keywords(text, 3)

    try:
        llm_data = await call_llm(text)
    except Exception as e:
        # Save minimal record if LLM fails
        with Session(engine) as session:
            rec = Analysis(
                text=text,
                summary="",
                title=None,
                topics=json.dumps([]),
                sentiment="unknown",
                keywords=json.dumps(keywords),
                confidence=0.0
            )
            session.add(rec)
            session.commit()
            session.refresh(rec)
            raise HTTPException(
                status_code=502,
                detail=f"LLM error: {e}; saved minimal record with id={rec.id}"
            )

    # Save full record
    with Session(engine) as session:
        rec = Analysis(
            text=text,
            summary=llm_data.get("summary",""),
            title=llm_data.get("title"),
            topics=json.dumps(llm_data.get("topics", [])),
            sentiment=llm_data.get("sentiment","neutral"),
            keywords=json.dumps(keywords),
            confidence=float(llm_data.get("confidence", 0.0))
        )
        session.add(rec)
        session.commit()
        session.refresh(rec)

        return AnalyzeResponse(
            id=rec.id,
            summary=rec.summary,
            metadata={
                "title": rec.title,
                "topics": json.loads(rec.topics),
                "sentiment": rec.sentiment,
                "keywords": json.loads(rec.keywords),
                "confidence": rec.confidence
            }
        )


# --- GET /search ---
@app.get("/search")
def search(q: Optional[str] = Query(None, description="topic or keyword to search for")):
    if not q:
        raise HTTPException(status_code=400, detail="Please provide a search query `q`")

    qlower = q.lower()
    with Session(engine) as session:
        stmt = select(Analysis)
        results = session.exec(stmt).all()
        filtered = []

        for r in results:
            topics = json.loads(r.topics or "[]")
            keywords = json.loads(r.keywords or "[]")
            combined = [t.lower() for t in topics] + [k.lower() for k in keywords]

            if any(qlower in item for item in combined):
                filtered.append({
                    "id": r.id,
                    "summary": r.summary,
                    "title": r.title,
                    "topics": topics,
                    "keywords": keywords,
                    "sentiment": r.sentiment,
                    "confidence": r.confidence
                })

        return {"count": len(filtered), "results": filtered}
