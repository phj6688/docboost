"""Public API for docboost."""
from __future__ import annotations

from typing import Callable

from .extractor import extract_dual_bands
from .safety_gate import compute_ttr, should_extract
from .stoplist import filter_boilerplate
from .dedup import semantic_dedup
from .prompt_builder import build_enriched_prompt
from .types import BoostConfig, BoostedPrompt, AnswerResult


class DocBoost:
    def __init__(self, model: str = "auto", verbose: bool = False):
        self.model = model
        self.verbose = verbose

    def boost(
        self,
        document: str,
        question: str,
        config: BoostConfig | None = None,
    ) -> BoostedPrompt:
        cfg = config or BoostConfig()

        ttr = compute_ttr(document)
        active = should_extract(document)

        extracted: list[str] = []
        if active:
            band_a, band_b = extract_dual_bands(document)
            combined = band_a + [p for p in band_b if p not in band_a]
            deduped = semantic_dedup(combined)
            extracted = filter_boilerplate(deduped)

        prompt_result = build_enriched_prompt(
            document=document,
            task_prompt=question,
            phrases=extracted,
            ttr=ttr,
            extraction_active=active,
        )

        return BoostedPrompt(
            prompt=prompt_result.enriched_prompt,
            extracted_phrases=prompt_result.extracted_phrases,
            token_overhead=prompt_result.token_overhead,
            extraction_active=prompt_result.extraction_active,
            config=cfg,
        )

    def ask(
        self,
        document: str,
        question: str,
        llm_fn: Callable[[str], str],
        config: BoostConfig | None = None,
    ) -> AnswerResult:
        boosted = self.boost(document, question, config=config)
        answer = llm_fn(boosted.prompt)
        return AnswerResult(answer=answer, boosted_prompt=boosted)
