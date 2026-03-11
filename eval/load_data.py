"""
Load evaluation data for docboost eval harness.
Uses the 3 real-world Wikipedia documents from probe/docs/
with synthetic QA pairs since QASPER requires deprecated loader.
IMMUTABLE after Session 3. Do not modify.
"""
from __future__ import annotations
import random
from dataclasses import dataclass
from pathlib import Path

DOCS_DIR = Path(__file__).parent.parent / "probe" / "docs"
RANDOM_SEED: int = 42

# Synthetic QA pairs per genre — ground truths are verifiable facts
# inserted at known positions (same approach as gate probe)
_INJECTED_FACTS: list[dict] = [
    {"code": "ALPHA-1001", "name": "alpha", "position": 0.15},
    {"code": "BETA-2002",  "name": "beta",  "position": 0.35},
    {"code": "GAMMA-3003", "name": "gamma", "position": 0.55},
    {"code": "DELTA-4004", "name": "delta", "position": 0.70},
    {"code": "EPSILON-5005","name": "epsilon","position": 0.85},
]


@dataclass
class EvalItem:
    doc_id: str
    category: str
    document: str         # full document with injected fact
    question: str
    answer: str           # ground truth


def _inject_fact(text: str, position_pct: float, fact_name: str, fact_code: str) -> str:
    """Insert a synthetic fact at position_pct of text length."""
    idx = int(len(text) * position_pct)
    while idx < len(text) and text[idx] != " ":
        idx += 1
    sentence = f" The {fact_name} identifier is {fact_code}. "
    return text[:idx] + sentence + text[idx:]


def load_eval_data(n_docs: int = 50) -> list[EvalItem]:
    """
    Load n_docs evaluation items from real Wikipedia documents.
    Each item is a document with one injected fact and a QA pair.
    Documents are truncated to 20K chars for cost control (~5K tokens).
    Seeded with RANDOM_SEED for reproducibility.
    """
    rng = random.Random(RANDOM_SEED)
    categories = ["scientific", "legal", "technical"]
    items: list[EvalItem] = []

    for category in categories:
        doc_path = DOCS_DIR / f"{category}.txt"
        if not doc_path.exists():
            raise FileNotFoundError(f"Missing eval doc: {doc_path}")
        full_text = doc_path.read_text(encoding="utf-8")

        # Split into non-overlapping 20K-char chunks
        chunk_size = 20_000
        chunks = [
            full_text[i:i + chunk_size]
            for i in range(0, len(full_text) - chunk_size, chunk_size // 2)
        ]
        rng.shuffle(chunks)

        per_category = n_docs // len(categories)
        fact_cycle = list(_INJECTED_FACTS)

        for i, chunk in enumerate(chunks[:per_category]):
            fact = fact_cycle[i % len(fact_cycle)]
            doc_with_fact = _inject_fact(
                chunk, fact["position"], fact["name"], fact["code"]
            )
            items.append(EvalItem(
                doc_id=f"{category}_{i:03d}",
                category=category,
                document=doc_with_fact,
                question=f"What is the {fact['name']} identifier mentioned in this document? Reply with only the identifier code.",
                answer=fact["code"],
            ))

    rng.shuffle(items)
    return items[:n_docs]
