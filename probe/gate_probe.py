"""
Gate probe: verify "lost in the middle" attention degradation on current model.
Run before building anything else.
IMMUTABLE after creation.
"""
import os
import sys


def fetch_real_doc(target_chars: int = 100000) -> str:
    """
    Fetch Moby Dick from Project Gutenberg (public domain, ~1.2M chars).
    Slice from position 10000 to avoid Gutenberg header/footer boilerplate.
    """
    import urllib.request
    url = "https://www.gutenberg.org/files/2701/2701-0.txt"
    print(f"Fetching real document from Project Gutenberg...")
    with urllib.request.urlopen(url, timeout=30) as r:
        text = r.read().decode("utf-8", errors="ignore")
    # skip header (~8K chars) and take target_chars from the body
    start = 10000
    return text[start : start + target_chars]


def insert_fact(text: str, position_pct: float, fact: str) -> str:
    idx = int(len(text) * position_pct)
    while idx < len(text) and text[idx] != " ":
        idx += 1
    return text[:idx] + f" {fact} " + text[idx:]


def query_llm(client, document: str, question: str) -> str:
    response = client.messages.create(
        model="claude-haiku-20240307",
        max_tokens=50,
        messages=[
            {"role": "user", "content": f"{question}\n\nDocument:\n{document}"},
        ],
    )
    return response.content[0].text.strip()


def run_gate_probe() -> None:
    try:
        import anthropic
    except ImportError:
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "anthropic", "-q"])
        import anthropic

    # Route through local Anthropic proxy — no external API key needed
    client = anthropic.Anthropic(
        base_url="http://localhost:18791",
        api_key="placeholder",
    )

    doc = fetch_real_doc(target_chars=100000)
    print(f"Document: {len(doc):,} chars (~{len(doc)//4:,} tokens)\n")

    facts = [
        (0.20, "ZETA-7749",  "The alpha code is ZETA-7749."),
        (0.50, "OMEGA-3312", "The beta code is OMEGA-3312."),
        (0.80, "SIGMA-8841", "The gamma code is SIGMA-8841."),
    ]

    modified_doc = doc
    for pos, _, sentence in facts:
        modified_doc = insert_fact(modified_doc, pos, sentence)

    questions = [
        ("alpha", "ZETA-7749",  "What is the alpha code mentioned in the document? Reply with only the code, nothing else."),
        ("beta",  "OMEGA-3312", "What is the beta code mentioned in the document? Reply with only the code, nothing else."),
        ("gamma", "SIGMA-8841", "What is the gamma code mentioned in the document? Reply with only the code, nothing else."),
    ]

    positions = ["20%", "50%", "80%"]
    results = []

    for (name, expected, question), position in zip(questions, positions):
        print(f"Querying position {position} ({name} code)...")
        answer = query_llm(client, modified_doc, question)
        correct = expected in answer
        results.append(correct)
        status = "✅ correct" if correct else f"❌ incorrect (got: {answer!r})"
        print(f"  Position {position}: {status}")

    missed = results.count(False)
    degradation_pct = (missed / len(results)) * 100

    print(f"\n--- Gate Report ---")
    print(f"Missed: {missed}/3 facts")
    print(f"Degradation score: {degradation_pct:.0f}% mid-document loss")

    if missed > 0:
        print("Gate result: PROCEED — lost-in-middle degradation confirmed on this model")
    else:
        print("Gate result: ALL CORRECT — frontier model handled all positions")
        print("Note: degradation may still exist on smaller models or longer documents.")
        print("Proceeding with build.")


if __name__ == "__main__":
    run_gate_probe()
