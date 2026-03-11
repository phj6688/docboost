"""Assemble enriched prompts from extracted phrases."""
from dataclasses import dataclass

MAX_PHRASES: int = 20
MAX_HEADER_WORDS: int = 100

CONCISENESS_INSTRUCTION: str = (
    "Answer concisely and directly in 1-2 sentences. "
    "Do not add commentary, formatting, or explanation beyond what is asked."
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

        {task_prompt}

        Answer concisely and directly in 1-2 sentences. ...

        {document}

    Format B (extraction inactive):
        {task_prompt}

        Answer concisely and directly in 1-2 sentences. ...

        {document}

    Caps injected header at MAX_PHRASES phrases and MAX_HEADER_WORDS words.
    If extraction_active is False, returns the raw prompt with only the
    conciseness instruction prepended.
    """
    raw_words = len((task_prompt + " " + document).split())

    if not extraction_active or not phrases:
        enriched = f"{task_prompt}\n\n{CONCISENESS_INSTRUCTION}\n\n{document}"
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

    header = "Key concepts in this document: " + ", ".join(trimmed)
    enriched = f"{header}\n\n{task_prompt}\n\n{CONCISENESS_INSTRUCTION}\n\n{document}"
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
