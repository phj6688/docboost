"""
Fetch 3 real-world document categories for docboost gate probe.
Each category: 500K+ chars of real prose from Wikipedia (public domain).
Strips wiki markup to plain text.

Categories:
  1. scientific  — physics, biology, medicine
  2. legal       — law, court, constitution
  3. technical   — computer science, software, networking
"""
import re
import time
import urllib.request
import urllib.parse
import json
from pathlib import Path

OUTPUT_DIR = Path("/home/lumo/docboost/probe/docs")
TARGET_CHARS = 520_000

CATEGORIES = {
    "scientific": [
        "Quantum_mechanics",
        "DNA",
        "Evolution",
        "Human_brain",
        "Cancer",
        "Photosynthesis",
        "Relativity",
        "Protein",
        "Immune_system",
        "Metabolism",
        "Nervous_system",
        "Climate_change",
    ],
    "legal": [
        "Common_law",
        "United_States_Constitution",
        "Supreme_Court_of_the_United_States",
        "Contract",
        "Tort",
        "Criminal_law",
        "Civil_procedure",
        "International_law",
        "European_Convention_on_Human_Rights",
        "Due_process",
        "Habeas_corpus",
        "Rule_of_law",
    ],
    "technical": [
        "Linux_kernel",
        "Python_(programming_language)",
        "PostgreSQL",
        "Internet_protocol_suite",
        "Transmission_Control_Protocol",
        "Computer_network",
        "Database",
        "Algorithm",
        "Operating_system",
        "Computer_architecture",
        "Compiler",
        "Cryptography",
    ],
}


def fetch_wikipedia_text(title: str) -> str:
    """Fetch plain wikitext for a Wikipedia article via the API."""
    encoded = urllib.parse.quote(title)
    url = (
        f"https://en.wikipedia.org/w/api.php"
        f"?action=query&titles={encoded}&prop=revisions"
        f"&rvprop=content&rvslots=main&format=json"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "docboost-probe/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read().decode("utf-8"))
    pages = data["query"]["pages"]
    page = next(iter(pages.values()))
    if "missing" in page:
        return ""
    return page["revisions"][0]["slots"]["main"]["*"]


def strip_wiki_markup(text: str) -> str:
    """Remove the most common wiki markup to get readable plain text."""
    # Remove templates {{...}}
    while "{{" in text:
        text = re.sub(r"\{\{[^{}]*\}\}", " ", text)
    # Remove file/Image links
    text = re.sub(r"\[\[(?:File|Image):[^\]]*\]\]", " ", text, flags=re.IGNORECASE)
    # Convert wikilinks [[target|label]] → label, [[target]] → target
    text = re.sub(r"\[\[(?:[^|\]]+\|)?([^\]]+)\]\]", r"\1", text)
    # Remove external links [url label] → label
    text = re.sub(r"\[https?://\S+\s+([^\]]+)\]", r"\1", text)
    text = re.sub(r"\[https?://\S+\]", "", text)
    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)
    # Remove section headers (=== Header ===) — keep text
    text = re.sub(r"={2,6}\s*(.+?)\s*={2,6}", r"\1", text)
    # Remove bold/italic markup
    text = re.sub(r"'{2,3}", "", text)
    # Remove tables
    text = re.sub(r"\{\|.*?\|\}", " ", text, flags=re.DOTALL)
    # Remove ref tags
    text = re.sub(r"<ref[^>]*>.*?</ref>", " ", text, flags=re.DOTALL)
    text = re.sub(r"<ref[^/]*/?>", " ", text)
    # Collapse whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def build_category_doc(category: str, articles: list[str], target: int) -> str:
    """Fetch and concatenate articles until target char count is reached."""
    parts: list[str] = []
    total = 0
    for title in articles:
        if total >= target:
            break
        print(f"  Fetching: {title}...", end=" ", flush=True)
        try:
            raw = fetch_wikipedia_text(title)
            clean = strip_wiki_markup(raw)
            if len(clean) < 500:
                print("too short, skip")
                continue
            parts.append(f"\n\n=== {title.replace('_', ' ')} ===\n\n" + clean)
            total += len(clean)
            print(f"{len(clean):,} chars (total: {total:,})")
        except Exception as e:
            print(f"ERROR: {e}")
        time.sleep(0.5)  # be polite to Wikipedia
    return "".join(parts)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for category, articles in CATEGORIES.items():
        out_path = OUTPUT_DIR / f"{category}.txt"
        if out_path.exists() and out_path.stat().st_size > TARGET_CHARS * 0.9:
            print(f"[{category}] Already exists ({out_path.stat().st_size:,} chars), skipping.")
            continue

        print(f"\n[{category}] Building document...")
        doc = build_category_doc(category, articles, TARGET_CHARS)
        out_path.write_text(doc, encoding="utf-8")
        print(f"[{category}] Saved: {len(doc):,} chars → {out_path}")


if __name__ == "__main__":
    main()
