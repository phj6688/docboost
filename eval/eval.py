"""
IMMUTABLE EVAL HARNESS — DO NOT MODIFY AFTER SESSION 3.
This is the fixed ground truth for the docboost autoresearch loop.

Usage:
    python eval/eval.py --method baseline --n-docs 50
    python eval/eval.py --method treatment --n-docs 50
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from eval.load_data import load_eval_data, EvalItem
from eval.metrics import compute_f1, compute_token_efficiency
from docboost import enrich

# --- LOCKED CONSTANTS — never change after Session 3 ---
RANDOM_SEED: int = 42
MODEL: str = "claude-haiku-20240307"
MAX_DOC_TOKENS_APPROX: int = 100_000   # chars — controlled in load_data
RESULTS_DIR: Path = Path(__file__).parent / "results"

PROCEED_THRESHOLD: float = 3.0    # F1 delta → build full pipeline
TEST_THRESHOLD: float = 1.0       # F1 delta → test injection variants


@dataclass
class RunResult:
    method: str
    n_docs: int
    mean_f1: float
    std_f1: float
    mean_token_overhead: float
    per_doc: list[dict]
    timestamp: str


def _call_llm(prompt: str) -> str:
    """Call LLM via local Anthropic proxy."""
    import anthropic
    base_url = os.environ.get("ANTHROPIC_BASE_URL", "http://localhost:18791")
    api_key = os.environ.get("ANTHROPIC_API_KEY", "placeholder")
    client = anthropic.Anthropic(base_url=base_url, api_key=api_key)
    resp = client.messages.create(
        model=MODEL,
        max_tokens=50,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.content[0].text.strip()


def run_eval(
    n_docs: int = 50,
    method: str = "treatment",
    threshold_band: str = "combined",
    verbose: bool = False,
) -> RunResult:
    """
    Run evaluation on n_docs items.
    method: "baseline" (raw doc → LLM) or "treatment" (enrich() → LLM)
    Returns RunResult with F1 scores and token efficiency.
    """
    items: list[EvalItem] = load_eval_data(n_docs=n_docs)
    f1_scores: list[float] = []
    overhead_scores: list[float] = []
    per_doc: list[dict] = []

    for i, item in enumerate(items):
        raw_prompt = f"{item.question}\n\nDocument:\n{item.document}"

        if method == "baseline":
            prompt = raw_prompt
            overhead = 0.0
            extracted: list[str] = []
        else:
            result = enrich(
                document=item.document,
                task=item.question,
                call_llm=False,
            )
            prompt = result.enriched_prompt
            overhead = result.token_overhead
            extracted = result.extracted_phrases

        response = _call_llm(prompt)
        f1 = compute_f1(response, item.answer)
        f1_scores.append(f1)
        overhead_scores.append(overhead)

        per_doc.append({
            "doc_id": item.doc_id,
            "category": item.doc,
            "f1": round(f1, 4),
            "answer": item.answer,
            "response": response,
            "overhead": round(overhead, 4),
            "extracted_count": len(extracted),
        })

        if verbose:
            status = "✅" if f1 >= 0.5 else "❌"
            print(f"  [{i+1:2d}/{n_docs}] {item.doc:10s} [{item.position:6s}] {status} F1={f1:.2f} | {response!r}")

        time.sleep(0.1)  # rate limit courtesy

    import statistics
    mean_f1 = statistics.mean(f1_scores) * 100
    std_f1 = statistics.stdev(f1_scores) * 100 if len(f1_scores) > 1 else 0.0
    mean_overhead = statistics.mean(overhead_scores) * 100

    return RunResult(
        method=method,
        n_docs=n_docs,
        mean_f1=round(mean_f1, 2),
        std_f1=round(std_f1, 2),
        mean_token_overhead=round(mean_overhead, 2),
        per_doc=per_doc,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


def print_decision(baseline_f1: float | None, treatment_f1: float) -> None:
    """Print delta and PROCEED/TEST/PIVOT decision."""
    print("\n" + "=" * 50)
    if baseline_f1 is not None:
        delta = treatment_f1 - baseline_f1
        print(f"  Mean F1 (baseline):  {baseline_f1:.1f}")
        print(f"  Mean F1 (treatment): {treatment_f1:.1f}")
        print(f"  Delta:               {delta:+.1f} points")
        print()
        if delta >= PROCEED_THRESHOLD:
            decision = "✅ PROCEED — build full pipeline"
        elif delta >= TEST_THRESHOLD:
            decision = "⚠️  TEST INJECTION VARIANTS"
        else:
            decision = "🔴 PIVOT — fix injection mechanism first"
        print(f"  DECISION: {decision}")
    else:
        print(f"  Mean F1 ({treatment_f1:.1f}%)  — run baseline to compare")
    print("=" * 50)


def main() -> None:
    parser = argparse.ArgumentParser(description="docboost eval harness")
    parser.add_argument("--method", choices=["baseline", "treatment"], default="treatment")
    parser.add_argument("--n-docs", type=int, default=50)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")

    print(f"\ndocboost eval — method={args.method} n_docs={args.n_docs} model={MODEL}")
    print("-" * 50)

    result = run_eval(n_docs=args.n_docs, method=args.method, verbose=args.verbose)

    # Save results
    out_path = RESULTS_DIR / f"run_{ts}_{args.method}.json"
    out_path.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
    print(f"\nResults saved → {out_path.name}")

    # Load baseline for comparison if available
    baseline_f1: float | None = None
    baseline_files = sorted(RESULTS_DIR.glob("run_*_baseline.json"))
    if baseline_files:
        latest = json.loads(baseline_files[-1].read_text())
        baseline_f1 = latest["mean_f1"]

    print(f"  Mean F1:        {result.mean_f1:.1f}% (±{result.std_f1:.1f})")
    print(f"  Token overhead: +{result.mean_token_overhead:.1f}%")

    if args.method == "treatment":
        print_decision(baseline_f1, result.mean_f1)


if __name__ == "__main__":
    main()
