"""TF-IDF based repeated phrase extractor for docboost."""
import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# --- Constants ---
DEFAULT_MIN_FREQ: int = 2          # lowered from 3 → captures case-specific terms that appear only twice
DEFAULT_MAX_FREQ: int = 8
DEFAULT_NGRAM_RANGE: tuple[int, int] = (3, 5)
BAND_A_MIN: int = 1                # lowered from 2 to capture single-occurrence key terms
BAND_A_MAX: int = 5
BAND_B_MIN: int = 6
BAND_B_MAX: int = 10
MIN_PHRASE_WORDS: int = 2   # filter single-word + numeric-only phrases

# Numeric single-occurrence phrases get this score multiplier (lower priority
# than repeated phrases but still surfaced when budget allows)
_NUMERIC_SCORE_MULTIPLIER: float = 0.4


def _clean_text(text: str) -> str:
    """Strip URLs, markdown headers, HTML tags before extraction."""
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"^#+\s+", " ", text, flags=re.MULTILINE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _count_raw_freq(text: str, ngram: str) -> int:
    """Count raw occurrences of an n-gram in the text (case-insensitive)."""
    return len(re.findall(re.escape(ngram.lower()), text.lower()))


def _contains_numeric(phrase: str) -> bool:
    """
    Return True if the phrase contains at least one numeric token.
    Matches integers, decimals, and mixed alphanumeric codes that carry
    a quantitative meaning (e.g. '55.5', '12', 'BUN' is excluded but
    '55.5 percent', 'creatinine ratio 0.9' would match).
    """
    return bool(re.search(r'\b\d[\d\.]*\b', phrase))


def _is_meaningful_phrase(phrase: str) -> bool:
    """
    Return True if phrase has >=2 words and is not purely numeric.
    Filters out: single words, years, page numbers, pure digits.
    """
    words = phrase.split()
    if len(words) < MIN_PHRASE_WORDS:
        return False
    # reject if ALL tokens are numeric or single chars
    if all(re.match(r'^[\d\.\-]+$', w) for w in words):
        return False
    return True


def extract_repeated_phrases(
    text: str,
    min_freq: int = DEFAULT_MIN_FREQ,
    max_freq: int = DEFAULT_MAX_FREQ,
    ngram_range: tuple[int, int] = DEFAULT_NGRAM_RANGE,
) -> list[str]:
    """
    Extract n-grams appearing between min_freq and max_freq times.
    Returns list of phrases sorted by TF-IDF score descending.

    Additionally appends single-occurrence numeric phrases (e.g. exact
    percentages, measurements, lab values) at reduced priority so that
    critical one-time statistics are available for the LLM without
    overwhelming the header with low-value singletons.
    """
    cleaned = _clean_text(text)
    if not cleaned:
        return []

    vectorizer = TfidfVectorizer(
        ngram_range=ngram_range,
        stop_words="english",
        max_features=5000,
        sublinear_tf=True,
    )
    try:
        tfidf_matrix = vectorizer.fit_transform([cleaned])
    except ValueError:
        return []

    feature_names: list[str] = vectorizer.get_feature_names_out().tolist()
    tfidf_scores: list[float] = tfidf_matrix.toarray()[0].tolist()

    results: list[tuple[str, float]] = []
    included_phrases: set[str] = set()

    for phrase, score in zip(feature_names, tfidf_scores):
        if score == 0.0:
            continue
        freq = _count_raw_freq(cleaned, phrase)
        if min_freq <= freq <= max_freq and _is_meaningful_phrase(phrase):
            results.append((phrase, score))
            included_phrases.add(phrase)

    # Secondary pass: single-occurrence numeric phrases carry critical
    # quantitative facts (exact percentages, lab values, measurements)
    # that are systematically excluded by min_freq but are precisely what
    # the LLM needs for high-precision answers.
    numeric_bonus: list[tuple[str, float]] = []
    for phrase, score in zip(feature_names, tfidf_scores):
        if score == 0.0:
            continue
        if phrase in included_phrases:
            continue
        freq = _count_raw_freq(cleaned, phrase)
        if (
            freq == 1
            and _is_meaningful_phrase(phrase)
            and _contains_numeric(phrase)
        ):
            numeric_bonus.append((phrase, score * _NUMERIC_SCORE_MULTIPLIER))

    results.extend(numeric_bonus)
    results.sort(key=lambda x: x[1], reverse=True)
    return [phrase for phrase, _ in results]


def extract_dual_bands(text: str) -> tuple[list[str], list[str]]:
    """
    Extract two frequency bands separately.
    Returns (band_a, band_b):
      band_a: phrases appearing 2–5 times (primary thesis candidates, includes rare case-specific terms)
      band_b: phrases appearing 6–10 times (elaboration candidates)
    """
    band_a = extract_repeated_phrases(text, min_freq=BAND_A_MIN, max_freq=BAND_A_MAX)
    band_b = extract_repeated_phrases(text, min_freq=BAND_B_MIN, max_freq=BAND_B_MAX)
    return band_a, band_b
