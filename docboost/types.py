"""Public data types for docboost."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class BoostConfig:
    placement: Literal["end", "start", "middle"] = "end"
    verbatim: bool = True
    band_a_range: tuple[int, int] = (1, 7)
    band_b_range: tuple[int, int] = (6, 10)
    max_phrases: int = 12


@dataclass
class BoostedPrompt:
    prompt: str
    extracted_phrases: list[str]
    token_overhead: float
    extraction_active: bool
    config: BoostConfig


@dataclass
class AnswerResult:
    answer: str
    boosted_prompt: BoostedPrompt
    raw_answer: str | None = None
    f1_delta: float | None = None
