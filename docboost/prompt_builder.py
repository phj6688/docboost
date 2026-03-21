"""Assemble enriched prompts from extracted phrases."""
import re
from dataclasses import dataclass

MAX_PHRASES: int = 12
MAX_HEADER_WORDS: int = 100

CONCISENESS_INSTRUCTION: str = (
    "The answer to this question is present in the document. "
    "Answer concisely and directly in 1-2 sentences using only information from the document. "
    "Do not add notes, caveats, or disclaimers about what the document does or does not contain. "
    "Do not add commentary, formatting, or explanation beyond what is asked. "
    "Do not use markdown formatting such as bold (**text**), italics, or bullet points. "
    "CRITICAL: Give your single best answer immediately and do not revise it. "
    "Do not use phrases like 'Wait', 'However', 'But', 'Actually', 'Note:', "
    "'Please note', 'Important note', 'Disclaimer', 'Important:', "
    "or any language that retracts, qualifies, or comments on your initial answer. "
    "Commit to your first answer without backtracking or appending any follow-up remarks. "
    "Never start your answer with 'According to the document' or 'The document states'. "
    "Keep your answer under 50 words. "
    "Be specific. "
    "Give only the answer, nothing else. "
    "Copy the exact words from the document verbatim. Do not paraphrase."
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


def _rerank_by_focus(phrases: list[str], focus_terms: list[str]) -> list[str]:
    """
    Reorder phrases so that those containing at least one focus term appear
    first (preserving relative order within each group). Phrases with more
    focus-term hits are ranked higher within the promoted group.
    This steers the 'Key concepts' header toward question-relevant vocabulary
    in multi-topic documents where globally frequent phrases may belong to
    unrelated sections.
    """
    if not focus_terms:
        return phrases

    focus_set: set[str] = {t.lower() for t in focus_terms}

    def _hit_count(phrase: str) -> int:
        phrase_tokens = set(re.findall(r"[a-zA-Z]+", phrase.lower()))
        return len(phrase_tokens & focus_set)

    promoted: list[tuple[int, str]] = []
    demoted: list[str] = []
    for phrase in phrases:
        hits = _hit_count(phrase)
        if hits > 0:
            promoted.append((hits, phrase))
        else:
            demoted.append(phrase)

    # Sort promoted group by hit count descending, stable within same count
    promoted.sort(key=lambda x: x[0], reverse=True)
    return [p for _, p in promoted] + demoted


def _build_focus_instruction(focus_terms: list[str], document: str = "") -> str:
    """
    Build a strong section-targeting instruction from focus terms.
    When focus terms are present, instruct the LLM to locate and use ONLY
    the passage that discusses those specific terms, preventing it from
    drifting to unrelated sections in multi-topic documents.

    IMPORTANT: Only terms that actually appear in the document are included.
    If no focus terms appear in the document, returns empty string to avoid
    generating a focus instruction that causes the LLM to falsely conclude
    the document lacks the relevant passage.
    """
    if not focus_terms:
        return ""

    # Cross-reference focus terms against document vocabulary.
    # Only keep terms that appear as whole words in the document text.
    if document:
        doc_lower = document.lower()
        matched_terms = [
            t for t in focus_terms
            if re.search(r'\b' + re.escape(t.lower()) + r'\b', doc_lower)
        ]
        # If none of the focus terms appear in the document, suppress the
        # instruction entirely — a mismatched restriction is worse than none.
        if not matched_terms:
            return ""
        focus_terms = matched_terms

    terms_str = ", ".join(focus_terms)
    return (
        f"Focus on the parts of the document related to: {terms_str}."
    )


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
        IMPORTANT: Find and use ONLY the passage that specifically discusses: ...

        {task_prompt}

        Answer concisely and directly in 1-2 sentences. ...

        {document}

    Format B (extraction inactive):
        IMPORTANT: Find and use ONLY the passage that specifically discusses: ...

        {task_prompt}

        Answer concisely and directly in 1-2 sentences. ...

        {document}

    Caps injected header at MAX_PHRASES phrases and MAX_HEADER_WORDS words.
    If extraction_active is False, returns the raw prompt with only the
    conciseness instruction and focus instruction prepended.

    Phrases are reranked so those overlapping with question focus terms
    appear first, guiding the LLM toward question-relevant document sections.

    Focus instruction is suppressed when none of the question-derived focus
    terms appear in the document, preventing false refusals on multi-topic docs.
    """
    raw_words = len((task_prompt + " " + document).split())

    focus_terms = _extract_focus_terms(task_prompt)
    # Pass document so mismatched focus terms are filtered out before
    # the restrictive instruction is built.
    focus_instruction = _build_focus_instruction(focus_terms, document)

    if not extraction_active or not phrases:
        parts = []
        if focus_instruction:
            parts.append(focus_instruction)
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

    # Rerank phrases to surface question-relevant ones first
    reranked_phrases = _rerank_by_focus(phrases, focus_terms)

    # Truncate to MAX_PHRASES, then trim to MAX_HEADER_WORDS budget
    selected: list[str] = reranked_phrases[:MAX_PHRASES]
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

    concepts_line = "Key phrases that may help answer the question: " + ", ".join(trimmed)
    parts = [concepts_line]
    if focus_instruction:
        parts.append(focus_instruction)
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
