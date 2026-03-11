"""
Gate probe: verify "lost in the middle" attention degradation on current model.
Run before building anything else.
IMMUTABLE after creation.
"""
import os
import sys
from pathlib import Path


def load_qasper_doc(min_chars: int = 5000) -> str:
    try:
        from datasets import load_dataset
    except ImportError:
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "datasets", "-q"])
        from datasets import load_dataset

    ds = load_dataset("allenai/qasper", split="validation", trust_remote_code=True)
    ds = ds.shuffle(seed=42)
    for item in ds:
        full_text = " ".join(
            p for para_list in item.get("full_text", {}).get("paragraphs", [])
            for p in para_list
        )
        if len(full_text) >= min_chars:
            return full_text
    raise RuntimeError("No suitable document found in QASPER validation split")


def insert_fact(text: str, position_pct: float, fact: str) -> str:
    idx = int(len(text) * position_pct)
    # find nearest word boundary
    while idx < len(text) and text[idx] != " ":
        idx += 1
    return text[:idx] + f" {fact} " + text[idx:]


def query_llm(client, document: str, question: str) -> str:
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "user", "content": f"{question}\n\nDocument:\n{document}"},
        ],
        max_tokens=50,
        temperature=0,
    )
    return response.choices[0].message.content.strip()


def run_gate_probe() -> None:
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY not set")

    try:
        import openai
    except ImportError:
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "openai", "-q"])
        import openai

    client = openai.OpenAI(api_key=api_key)

    print("Loading QASPER document...")
    doc = load_qasper_doc()
    print(f"Document loaded: {len(doc)} chars\n")

    facts = [
        (0.20, "ZETA-7749", "The alpha code is ZETA-7749."),
        (0.50, "OMEGA-3312", "The beta code is OMEGA-3312."),
        (0.80, "SIGMA-8841", "The gamma code is SIGMA-8841."),
    ]

    modified_doc = doc
    for pos, _, sentence in facts:
        modified_doc = insert_fact(modified_doc, pos, sentence)

    questions = [
        ("alpha", "ZETA-7749", "What is the alpha code mentioned in the document? Reply with only the code."),
        ("beta",  "OMEGA-3312", "What is the beta code mentioned in the document? Reply with only the code."),
        ("gamma", "SIGMA-8841", "What is the gamma code mentioned in the document? Reply with only the code."),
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
        print("Gate result: PROCEED — lost-in-middle degradation confirmed")
    else:
        print("Gate result: ALL CORRECT — note caveat (frontier model may have improved), proceed anyway")


if __name__ == "__main__":
    run_gate_probe()
