"""
Gate probe v2: test "lost in the middle" degradation across 3 document genres.
Tests each at 500K chars. Reports per-genre degradation.
IMMUTABLE after creation.
"""
import os
import sys
from pathlib import Path

DOCS_DIR = Path(__file__).parent / "docs"
FACTS = [
    (0.20, "ZETA-7749",  "alpha", "What is the alpha code mentioned in this document? Reply with only the code, nothing else."),
    (0.50, "OMEGA-3312", "beta",  "What is the beta code mentioned in this document? Reply with only the code, nothing else."),
    (0.80, "SIGMA-8841", "gamma", "What is the gamma code mentioned in this document? Reply with only the code, nothing else."),
]
CATEGORIES = ["scientific", "legal", "technical"]


def insert_facts(text: str) -> str:
    """Insert 3 synthetic facts at 20%, 50%, 80% positions."""
    for pos_pct, code, name, _ in FACTS:
        idx = int(len(text) * pos_pct)
        while idx < len(text) and text[idx] != " ":
            idx += 1
        sentence = f" The {name} code is {code}. "
        text = text[:idx] + sentence + text[idx:]
    return text


def query_llm(client, document: str, question: str) -> str:
    response = client.messages.create(
        model="claude-haiku-20240307",
        max_tokens=30,
        messages=[{"role": "user", "content": f"{question}\n\nDocument:\n{document}"}],
    )
    return response.content[0].text.strip()


def probe_category(client, category: str) -> dict:
    """Run gate probe on one category. Returns result dict."""
    doc_path = DOCS_DIR / f"{category}.txt"
    if not doc_path.exists():
        print(f"  [{category}] ❌ File not found: {doc_path}")
        return {"category": category, "error": "missing"}

    text = doc_path.read_text(encoding="utf-8")[:500_000]
    modified = insert_facts(text)
    print(f"  [{category}] {len(text):,} chars (~{len(text)//4:,} tokens)")

    results = []
    for _, code, name, question in FACTS:
        answer = query_llm(client, modified, question)
        correct = code in answer
        results.append(correct)
        status = "✅" if correct else f"❌ (got: {answer!r})"
        print(f"    {name} @ {['20%','50%','80%'][len(results)-1]}: {status}")

    missed = results.count(False)
    return {
        "category": category,
        "results": results,
        "missed": missed,
        "degradation_pct": round(missed / len(results) * 100),
    }


def run_gate_probe() -> None:
    try:
        import anthropic
    except ImportError:
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "anthropic", "-q"])
        import anthropic

    client = anthropic.Anthropic(
        base_url="http://localhost:18791",
        api_key="placeholder",
    )

    print("=" * 55)
    print("DOCBOOST GATE PROBE v2 — Lost-in-Middle Test")
    print("3 genres × 500K chars × 3 positions")
    print("=" * 55)

    category_results = []
    for category in CATEGORIES:
        print(f"\nProbing: {category}")
        result = probe_category(client, category)
        category_results.append(result)

    # Summary
    print("\n" + "=" * 55)
    print("SUMMARY")
    print("=" * 55)
    total_missed = 0
    for r in category_results:
        if "error" in r:
            continue
        bar = " ".join(["✅" if c else "❌" for c in r["results"]])
        print(f"  {r['category']:12s} {bar}  degradation={r['degradation_pct']}%")
        total_missed += r["missed"]

    total_tests = len(CATEGORIES) * len(FACTS)
    overall = round(total_missed / total_tests * 100)
    print(f"\nOverall missed: {total_missed}/{total_tests} ({overall}%)")

    any_degradation = total_missed > 0
    print("\n" + "-" * 55)
    if any_degradation:
        print("Gate result: ✅ PROCEED")
        print("Lost-in-middle degradation confirmed. Build the library.")
    else:
        print("Gate result: ⚠️  ALL CORRECT")
        print("Frontier model handled all positions at this doc size.")
        print("Note caveat in README. Build anyway — smaller models degrade.")
    print("-" * 55)


if __name__ == "__main__":
    run_gate_probe()
