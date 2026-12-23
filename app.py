import io
from pathlib import Path
from typing import List

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.keywords import extract_keywords, extract_word_frequencies
from src.ml_model import predict_sentiment
from src.preprocess import clean_text
from src.sentiment import analyze_text

BASE_DIR = Path(__file__).resolve().parent
INDEX_FILE = BASE_DIR / "public" / "index.html"

app = FastAPI(title="Customer Sentiment Dashboard")


class TextAnalysisRequest(BaseModel):
    reviews: List[str]


def _run_analysis(reviews: List[str]) -> dict:
    df = pd.DataFrame({"review": reviews})
    df = df.head(10000)
    df["review"] = df["review"].astype(str).str.strip()
    df = df[df["review"].ne("") & df["review"].ne("nan")]

    if df.empty:
        raise HTTPException(status_code=400, detail="No valid review rows found.")

    df["cleaned"] = df["review"].apply(clean_text)
    df["sentiment_vader"] = df["cleaned"].apply(lambda x: analyze_text(x)["label"])
    df["sentiment_ml"] = df["cleaned"].apply(predict_sentiment)
    df["match"] = df["sentiment_vader"] == df["sentiment_ml"]

    all_text = " ".join(df["cleaned"])
    keywords = extract_keywords(all_text, top_n=8)
    word_frequencies = extract_word_frequencies(all_text, top_n=40)

    total = int(len(df))
    pos = int((df["sentiment_ml"] == "Positive").sum())
    neg = int((df["sentiment_ml"] == "Negative").sum())
    neu = int((df["sentiment_ml"] == "Neutral").sum())
    agreement = round(float(df["match"].mean()) * 100, 2)

    vader_counts = {
        k: int(v)
        for k, v in df["sentiment_vader"].value_counts().to_dict().items()
    }
    ml_counts = {
        k: int(v)
        for k, v in df["sentiment_ml"].value_counts().to_dict().items()
    }

    disagreements = (
        df[df["match"] == False][["review", "sentiment_vader", "sentiment_ml"]]  # noqa: E712
        .head(20)
        .to_dict(orient="records")
    )

    rows = (
        df[["review", "cleaned", "sentiment_vader", "sentiment_ml", "match"]]
        .head(2000)
        .to_dict(orient="records")
    )

    return {
        "total": total,
        "positive": pos,
        "negative": neg,
        "neutral": neu,
        "agreement": agreement,
        "vader_counts": vader_counts,
        "ml_counts": ml_counts,
        "keywords": keywords,
        "word_frequencies": word_frequencies,
        "disagreements": disagreements,
        "rows": rows,
    }


@app.get("/")
def serve_home():
    if not INDEX_FILE.exists():
        raise HTTPException(status_code=404, detail="Frontend not found.")
    return FileResponse(INDEX_FILE)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/analyze")
async def analyze_csv(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")

    content = await file.read()
    if len(content) > 4_400_000:
        raise HTTPException(
            status_code=413,
            detail="CSV exceeds 4.4 MB limit for serverless request bodies.",
        )

    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}") from exc

    if df.empty or df.shape[1] < 1:
        raise HTTPException(status_code=400, detail="CSV file is empty.")

    reviews = df.iloc[:10000, 0].dropna().astype(str).tolist()
    return _run_analysis(reviews)


@app.post("/api/analyze-text")
def analyze_text_list(payload: TextAnalysisRequest):
    return _run_analysis(payload.reviews)
