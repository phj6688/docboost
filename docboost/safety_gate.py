"""TTR-based safety gate: skip extraction on boilerplate-heavy or sparse documents."""

# --- Constants ---
TTR_MIN: float = 0.10   # below = pure boilerplate (legal, regulatory)
TTR_MAX: float = 0.85   # above = too sparse, nothing meaningful repeats
MIN_WORDS: int = 500    # below = too short to matter


def compute_ttr(text: str) -> float:
    """
    Type-Token Ratio: unique_words / total_words.
    Tokenized by whitespace (str.split()).
    Returns 0.0 for empty text.
    """
    tokens = text.split()
    if not tokens:
        return 0.0
    return len(set(t.lower() for t in tokens)) / len(tokens)


def should_extract(text: str) -> bool:
    """
    Returns False if extraction is unlikely to yield useful signal:
    - TTR < TTR_MIN: document is dominated by repeated boilerplate
    - TTR > TTR_MAX: document is too sparse, nothing repeats meaningfully
    - word count < MIN_WORDS: document too short to benefit
    """
    words = text.split()
    if len(words) < MIN_WORDS:
        return False
    ttr = compute_ttr(text)
    return TTR_MIN <= ttr <= TTR_MAX
