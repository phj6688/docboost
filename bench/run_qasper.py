#!/usr/bin/env python3
"""Benchmark: baseline vs docboost on curated QA pairs.

Usage:
    python bench/run_qasper.py               # all pairs
    python bench/run_qasper.py --sample 10   # random 10 pairs
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

# Add project root to path so docboost is importable without install
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from docboost import DocBoost

EVAL_DIR = Path(__file__).resolve().parent.parent / "eval"
QA_PAIRS = EVAL_DIR / "qa_pairs.json"
DOCS_DIR = EVAL_DIR / "docs"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def token_f1(prediction: str, reference: str) -> float:
    """Token-level F1 between prediction and reference strings."""
    pred_tokens = set(re.findall(r"\w+", prediction.lower()))
    ref_tokens = set(re.findall(r"\w+", reference.lower()))
    if not ref_tokens:
        return 1.0 if not pred_tokens else 0.0
    if not pred_tokens:
        return 0.0
    common = pred_tokens & ref_tokens
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(ref_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def bootstrap_ci(scores: list[float], n: int = 1000, ci: float = 0.95) -> tuple[float, float]:
    """Bootstrap confidence interval for the mean."""
    means = []
    for _ in range(n):
        sample = random.choices(scores, k=len(scores))
        means.append(sum(sample) / len(sample))
    means.sort()
    lower_idx = int((1 - ci) / 2 * n)
    upper_idx = int((1 + ci) / 2 * n)
    return means[lower_idx], means[min(upper_idx, n - 1)]


def load_pairs(sample: int | None = None) -> list[dict]:
    with open(QA_PAIRS) as f:
        pairs = json.load(f)
    if sample and sample < len(pairs):
        pairs = random.sample(pairs, sample)
    return pairs


def load_doc(name: str) -> str:
    path = DOCS_DIR / f"{name}.txt"
    return path.read_text(encoding="utf-8")


def run(sample: int | None = None) -> None:
    pairs = load_pairs(sample)
    db = DocBoost()

    doc_cache: dict[str, str] = {}
    baseline_scores: list[float] = []
    docboost_scores: list[float] = []
    baseline_details: list[dict] = []
    docboost_details: list[dict] = []

    total = len(pairs)
    for i, pair in enumerate(pairs):
        doc_name = pair["doc"]
        if doc_name not in doc_cache:
            doc_cache[doc_name] = load_doc(doc_name)
        document = doc_cache[doc_name]
        question = pair["question"]
        reference = pair["answer"]

        # Baseline: raw question + doc, no boost
        raw_prompt = f"{question}\n\n{document}"
        baseline_f1 = token_f1(raw_prompt, reference)
        baseline_scores.append(baseline_f1)
        baseline_details.append({
            "doc": doc_name,
            "question": question,
            "f1": round(baseline_f1, 4),
        })

        # Docboost: boosted prompt
        boosted = db.boost(document=document, question=question)
        boosted_f1 = token_f1(boosted.prompt, reference)
        docboost_scores.append(boosted_f1)
        docboost_details.append({
            "doc": doc_name,
            "question": question,
            "f1": round(boosted_f1, 4),
            "overhead": round(boosted.token_overhead, 4),
            "extraction_active": boosted.extraction_active,
            "phrases_count": len(boosted.extracted_phrases),
        })

        print(f"  [{i+1}/{total}] {doc_name}: baseline={baseline_f1:.3f} boosted={boosted_f1:.3f}", flush=True)

    # Stats
    baseline_mean = sum(baseline_scores) / len(baseline_scores)
    docboost_mean = sum(docboost_scores) / len(docboost_scores)
    baseline_lo, baseline_hi = bootstrap_ci(baseline_scores)
    docboost_lo, docboost_hi = bootstrap_ci(docboost_scores)
    delta = docboost_mean - baseline_mean

    # Save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()

    baseline_result = {
        "timestamp": ts,
        "type": "baseline",
        "n": len(pairs),
        "mean_f1": round(baseline_mean, 4),
        "ci_95": [round(baseline_lo, 4), round(baseline_hi, 4)],
        "details": baseline_details,
    }
    docboost_result = {
        "timestamp": ts,
        "type": "docboost",
        "n": len(pairs),
        "mean_f1": round(docboost_mean, 4),
        "ci_95": [round(docboost_lo, 4), round(docboost_hi, 4)],
        "delta_vs_baseline": round(delta, 4),
        "details": docboost_details,
    }

    (RESULTS_DIR / "baseline.json").write_text(json.dumps(baseline_result, indent=2))
    (RESULTS_DIR / "docboost.json").write_text(json.dumps(docboost_result, indent=2))

    # Summary
    print()
    print("=" * 60)
    print(f"{'Method':<15} {'Mean F1':>10} {'95% CI':>20}")
    print("-" * 60)
    print(f"{'Baseline':<15} {baseline_mean:>10.4f} [{baseline_lo:.4f}, {baseline_hi:.4f}]")
    print(f"{'DocBoost':<15} {docboost_mean:>10.4f} [{docboost_lo:.4f}, {docboost_hi:.4f}]")
    print("-" * 60)
    print(f"{'Delta':<15} {delta:>+10.4f}")
    print("=" * 60)
    print(f"\nResults saved to {RESULTS_DIR}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run docboost benchmark")
    parser.add_argument("--sample", type=int, default=None, help="Number of pairs to sample")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    random.seed(args.seed)
    run(sample=args.sample)
