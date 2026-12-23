from collections import Counter
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


def extract_keywords(text, top_n=5):
    """Extract top keywords/bigrams without heavy deep-learning dependencies."""
    if not text or not str(text).strip():
        return []

    tokens = [
        w for w in str(text).lower().split()
        if len(w) > 2 and w not in ENGLISH_STOP_WORDS
    ]
    if not tokens:
        return []

    counts = Counter(tokens)
    return [word for word, _ in counts.most_common(top_n)]


def extract_word_frequencies(text, top_n=40):
    """Return top word frequencies for rendering a word cloud."""
    if not text or not str(text).strip():
        return []

    tokens = [
        w for w in str(text).lower().split()
        if len(w) > 2 and w not in ENGLISH_STOP_WORDS
    ]
    counts = Counter(tokens)
    return [{"word": word, "count": count} for word, count in counts.most_common(top_n)]
