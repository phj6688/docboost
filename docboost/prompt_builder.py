"""Assemble enriched prompts from extracted phrases."""
import re
from dataclasses import dataclass

MAX_PHRASES: int = 20
MAX_HEADER_WORDS: int = 100

CONCISENESS_INSTRUCTION: str = (
    "Answer concisely and directly in 1-2 sentences. "
    "Do not add commentary, formatting, or explanation beyond what is asked."
)

# Common English stopwords to exclude from the focus hint
_FOCUS_STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "need", "dare", "ought",
    "used", "to", "of", "in", "on", "at", "by", "for", "with", "about",
    "against", "between", "through", "during", "before", "after", "above",
    "below", "from", "up", "down", "out", "off", "over", "under", "again",
    "then", "once", "and", "but", "or", "nor", "so", "yet", "both", "either",
    "neither", "not", "only", "own", "same", "than", "too", "very", "just",
    "what", "which", "who", "whom", "this", "that", "these", "those",
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you",
    "your", "yours", "he", "him", "his", "she", "her", "hers", "it", "its",
    "they", "them", "their", "theirs", "how", "when", "where", "why",
    "all", "each", "few", "more", "most", "other", "some", "such",
    "any", "no", "into", "if", "as", "describe", "described", "according",
    "based", "specific", "provided", "document", "text", "following",
    "given", "related", "regarding", "mentioned", "stated", "noted",
})

_MAX_FOCUS_TOKENS: int = 8  # cap to keep the hint compact


def _extract_focus_terms(task_prompt: str) -> list[str]:
    """
    Extract meaningful content words from the task prompt to serve as a
    focus hint. Returns up to _MAX_FOCUS_TOKENS tokens that are:
      - alphabetic only (no pure digits / symbols)
      - longer than 2 characters
      - not in the stopword list
    Order preserves original left-to-right appearance (first meaningful
    words tend to be the most question-critical entities).
    """
    tokens = re.findall(r"[a-zA-Z]+", task_prompt)
    seen: set[str] = set()
    focus: list[str] = []
    for tok in tokens:
        lower = tok.lower()
        if (
            len(lower) > 2
            and lower not in _FOCUS_STOPWORDS
            and lower not in seen
        ):
            focus.append(tok.lower())
            seen.add(lower)
        if len(focus) >= _MAX_FOCUS_TOKENS:
            break
    return focus


@dataclass
class EnrichedPrompt:
    enriched_prompt: str
    extracted_phrases: list[str]
    filtered_phrases: list[str]    # removed as boilerplate
    ttr: float
    token_overhead: float          # fractional: enriched_words/raw_words - 1.0
    extraction_active: bool        # False if TTR gate skipped extraction


def build_enriched_prompt(
    document: str,
    task_prompt: str,
    phrases: list[str],
    ttr: float,
    extraction_active: bool,
    filtered_phrases: list[str] | None = None,
) -> EnrichedPrompt:
    """
    Assemble an enriched prompt using Injection Format A.

    Format A (extraction active):
        Key concepts in this document: phrase1, phrase2, ...
        Focus on: term1, term2, ...   ← NEW: derived from the question

        {task_prompt}

        Answer concisely and directly in 1-2 sentences. ...

        {document}

    Format B (extraction inactive):
        Focus on: term1, term2, ...   ← NEW: derived from the question

        {task_prompt}

        Answer concisely and directly in 1-2 sentences. ...

        {document}

    Caps injected header at MAX_PHRASES phrases and MAX_HEADER_WORDS words.
    If extraction_active is False, returns the raw prompt with only the
    conciseness instruction and focus hint prepended.
    """
    raw_words = len((task_prompt + " " + document).split())

    focus_terms = _extract_focus_terms(task_prompt)
    focus_line = "Focus on: " + ", ".join(focus_terms) if focus_terms else ""

    if not extraction_active or not phrases:
        parts = []
        if focus_line:
            parts.append(focus_line)
        parts.extend([task_prompt, CONCISENESS_INSTRUCTION, document])
        enriched = "\n\n".join(parts)
        enriched_words = len(enriched.split())
        overhead = (enriched_words / raw_words) - 1.0 if raw_words > 0 else 0.0
        return EnrichedPrompt(
            enriched_prompt=enriched,
            extracted_phrases=[],
            filtered_phrases=filtered_phrases or [],
            ttr=ttr,
            token_overhead=overhead,
            extraction_active=False,
        )

    # Truncate to MAX_PHRASES, then trim to MAX_HEADER_WORDS budget
    selected: list[str] = phrases[:MAX_PHRASES]
    header_words: list[str] = []
    word_count = 0
    trimmed: list[str] = []
    for phrase in selected:
        phrase_words = phrase.split()
        if word_count + len(phrase_words) > MAX_HEADER_WORDS:
            break
        trimmed.append(phrase)
        header_words.extend(phrase_words)
        word_count += len(phrase_words)

    concepts_line = "Key concepts in this document: " + ", ".join(trimmed)
    parts = [concepts_line]
    if focus_line:
        parts.append(focus_line)
    parts.extend([task_prompt, CONCISENESS_INSTRUCTION, document])
    enriched = "\n\n".join(parts)
    enriched_words = len(enriched.split())
    overhead = (enriched_words / raw_words) - 1.0 if raw_words > 0 else 0.0

    return EnrichedPrompt(
        enriched_prompt=enriched,
        extracted_phrases=trimmed,
        filtered_phrases=filtered_phrases or [],
        ttr=ttr,
        token_overhead=overhead,
        extraction_active=True,
    )
