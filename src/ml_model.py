from pathlib import Path
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent
model = joblib.load(BASE_DIR / "model" / "sentiment_model.pkl")
vectorizer = joblib.load(BASE_DIR / "model" / "vectorizer.pkl")


def predict_sentiment(text):
    if not text:
        return "Neutral"

    text_vec = vectorizer.transform([text])

    probs = model.predict_proba(text_vec)[0]
    confidence = max(probs)

    prediction = model.predict(text_vec)[0]

    text_lower = text.lower()

    if "not" in text_lower:
        return "Negative"

    if confidence < 0.55:
        return "Neutral"

    return "Positive" if prediction == 1 else "Negative"
