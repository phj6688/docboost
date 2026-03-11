"""
Load evaluation data for docboost eval harness.
Uses real documents + Sonnet-generated ground-truth QA pairs.
IMMUTABLE after Session 3. Do not modify.
"""
from __future__ import annotations
import json
import random
from dataclasses import dataclass
from pathlib import Path

DOCS_DIR = Path(__file__).parent / "docs"
QA_PATH = Path(__file__).parent / "qa_pairs.json"
RANDOM_SEED: int = 42
DOC_CONTEXT_CHARS: int = 100_000  # chars of document sent to test model


@dataclass
class EvalItem:
    doc_id: str
    doc: str           # document name (medicine/law/cs)
    domain: str
    position: str      # early/middle/late
    position_pct: float
    document: str      # 100K-char window containing the answer
    question: str
    answer: str        # ground truth from Sonnet


def _load_doc(doc_name: str) -> str:
    path = DOCS_DIR / f"{doc_name}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Missing document: {path}")
    return path.read_text(encoding="utf-8")


def _get_context_window(full_text: str, position_pct: float, window_size: int) -> str:
    """
    Extract a window of window_size chars centered around position_pct.
    The answer was generated from this region — so it's guaranteed to be findable.
    """
    center = int(len(full_text) * position_pct)
    start = max(0, center - window_size // 2)
    end = min(len(full_text), start + window_size)
    # Adjust start if end hit the boundary
    if end == len(full_text):
        start = max(0, end - window_size)
    return full_text[start:end]


def load_eval_data(n_docs: int = 45) -> list[EvalItem]:
    """
    Load QA pairs and attach document context windows.
    n_docs: number of items to return (max 45).
    Seeded with RANDOM_SEED for reproducibility.
    """
    qa_pairs = json.loads(QA_PATH.read_text(encoding="utf-8"))
    rng = random.Random(RANDOM_SEED)
    rng.shuffle(qa_pairs)

    # Cache full documents
    doc_cache: dict[str, str] = {}
    for pair in qa_pairs:
        name = pair["doc"]
        if name not in doc_cache:
            doc_cache[name] = _load_doc(name)

    items: list[EvalItem] = []
    for pair in qa_pairs[:n_docs]:
        full_text = doc_cache[pair["doc"]]
        context = _get_context_window(full_text, pair["position_pct"], DOC_CONTEXT_CHARS)
        items.append(EvalItem(
            doc_id=f"{pair['doc']}_{pair['position']}_{len(items):03d}",
            doc=pair["doc"],
            domain=pair["domain"],
            position=pair["position"],
            position_pct=pair["position_pct"],
            document=context,
            question=pair["question"],
            answer=pair["answer"],
        ))

    return items
