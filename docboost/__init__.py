"""docboost — repetition-based LLM signal extraction."""
from __future__ import annotations

__version__ = "0.2.0"

import json
import hashlib
import os
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

from .extractor import extract_dual_bands
from .safety_gate import compute_ttr, should_extract
from .stoplist import filter_boilerplate
from .dedup import semantic_dedup
from .prompt_builder import EnrichedPrompt, build_enriched_prompt

from .api import DocBoost
from .types import BoostedPrompt, AnswerResult, BoostConfig

__all__ = [
    "enrich", "EnrichedPrompt",
    "DocBoost", "BoostedPrompt", "AnswerResult", "BoostConfig",
]

# --- Config ---
_DEFAULT_LOG_PATH = Path(os.environ.get("DOCBOOST_LOG_PATH", "./docboost.log"))


@dataclass
class EnrichedResult:
    """Full result returned by enrich()."""
    enriched_prompt: str
    extracted_phrases: list[str]
    filtered_phrases: list[str]
    ttr: float
    token_overhead: float
    extraction_active: bool
    response: str | None = None  # populated if call_llm=True


def _log_call(
    doc_hash: str,
    ttr: float,
    extraction_active: bool,
    extracted: list[str],
    filtered: list[str],
    overhead: float,
    log_path: Path,
) -> None:
    """Append a JSON-lines entry to the docboost log."""
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "doc_hash": doc_hash,
        "ttr": round(ttr, 4),
        "extraction_active": extraction_active,
        "extracted": extracted,
        "filtered_boilerplate": filtered,
        "token_overhead": round(overhead, 4),
    }
    try:
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except OSError:
        pass  # never crash on logging failure


def enrich(
    document: str,
    task: str,
    model: str = "claude-haiku-20240307",
    call_llm: bool = False,
    min_freq: int = 3,
    max_freq: int = 8,
    dedup_threshold: float = 0.75,
    extra_stoplist: list[str] | None = None,
    log_path: Path | None = None,
) -> EnrichedResult:
    """
    Preprocess a document for LLM consumption.

    Extracts repeated phrases, filters boilerplate, deduplicates semantically,
    and injects a signal header before the task prompt and document.

    Args:
        document: The full document text.
        task: The task prompt / question to ask about the document.
        model: LLM model name (used only if call_llm=True).
        call_llm: If True, calls the LLM via Anthropic proxy and returns response.
        min_freq: Minimum phrase frequency for extraction.
        max_freq: Maximum phrase frequency for extraction.
        dedup_threshold: Cosine similarity threshold for deduplication.
        extra_stoplist: Additional boilerplate phrases to filter.
        log_path: Path for JSON-lines log. Defaults to DOCBOOST_LOG_PATH env var.

    Returns:
        EnrichedResult with enriched_prompt, extracted_phrases, and metadata.
    """
    _log = log_path or _DEFAULT_LOG_PATH
    doc_hash = hashlib.sha256(document[:1000].encode()).hexdigest()[:16]

    ttr = compute_ttr(document)
    active = should_extract(document)

    extracted: list[str] = []
    filtered: list[str] = []

    if active:
        band_a, band_b = extract_dual_bands(document)
        combined = band_a + [p for p in band_b if p not in band_a]
        deduped = semantic_dedup(combined, threshold=dedup_threshold)
        filtered_out = [p for p in combined if p not in deduped]
        extracted = filter_boilerplate(deduped, extra_stoplist=extra_stoplist)
        filtered = filter_boilerplate(
            [p for p in combined if p not in extracted],
            extra_stoplist=extra_stoplist,
        )

    prompt_result: EnrichedPrompt = build_enriched_prompt(
        document=document,
        task_prompt=task,
        phrases=extracted,
        ttr=ttr,
        extraction_active=active,
        filtered_phrases=filtered,
    )

    _log_call(doc_hash, ttr, active, extracted, filtered, prompt_result.token_overhead, _log)

    response: str | None = None
    if call_llm:
        try:
            import anthropic
            base_url = os.environ.get("ANTHROPIC_BASE_URL", "http://localhost:18791")
            api_key = os.environ.get("ANTHROPIC_API_KEY", "placeholder")
            client = anthropic.Anthropic(base_url=base_url, api_key=api_key)
            resp = client.messages.create(
                model=model,
                max_tokens=1024,
                messages=[{"role": "user", "content": prompt_result.enriched_prompt}],
            )
            response = resp.content[0].text
        except Exception as e:
            response = f"ERROR: {e}"

    return EnrichedResult(
        enriched_prompt=prompt_result.enriched_prompt,
        extracted_phrases=prompt_result.extracted_phrases,
        filtered_phrases=prompt_result.filtered_phrases,
        ttr=ttr,
        token_overhead=prompt_result.token_overhead,
        extraction_active=active,
        response=response,
    )
