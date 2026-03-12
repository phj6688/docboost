"""
Docboost Autoresearch Loop — runs unattended overnight.
Each iteration:
  1. Read current extractor.py + failing eval examples
  2. Ask claude-opus-4-5 to propose ONE targeted improvement
  3. Apply the change
  4. Run eval (45 docs)
  5. Keep if F1 improves, revert otherwise
  6. Log and commit winners

LOCKED FILES (never touch):
  eval/eval.py, eval/load_data.py, eval/metrics.py, eval/qa_pairs.json

MUTABLE FILES (agent modifies only these):
  docboost/extractor.py
  docboost/stoplist.py
  docboost/dedup.py
  docboost/prompt_builder.py
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import argparse
import anthropic

# --- Config ---
REPO_DIR = Path("/home/lumo/docboost")
MUTABLE_FILES = [
    "docboost/extractor.py",
    "docboost/stoplist.py",
    "docboost/dedup.py",
    "docboost/prompt_builder.py",
]
# N_ITERATIONS set via --iterations CLI arg (default 10)
_parser = argparse.ArgumentParser()
_parser.add_argument('--iterations', type=int, default=10)
_args, _ = _parser.parse_known_args()
N_ITERATIONS = _args.iterations
BASELINE_F1 = 32.47   # locked from run_20260311T210435_baseline.json
RESEARCH_MODEL = "claude-opus-4-5"
EVAL_N_DOCS = 45
LOG_PATH = REPO_DIR / "research_loop.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("research_loop")


def read_file(rel_path: str) -> str:
    return (REPO_DIR / rel_path).read_text(encoding="utf-8")


def write_file(rel_path: str, content: str) -> None:
    (REPO_DIR / rel_path).write_text(content, encoding="utf-8")


def backup_files() -> dict[str, str]:
    return {f: read_file(f) for f in MUTABLE_FILES if (REPO_DIR / f).exists()}


def restore_files(backup: dict[str, str]) -> None:
    for path, content in backup.items():
        write_file(path, content)


def get_failing_examples(results_path: Path, n: int = 8) -> list[dict]:
    """Return the n worst-scoring examples from a results file."""
    data = json.loads(results_path.read_text())
    items = sorted(data["per_doc"], key=lambda x: x["f1"])
    return items[:n]


def get_latest_results(method: str) -> Path | None:
    results_dir = REPO_DIR / "eval" / "results"
    files = sorted(results_dir.glob(f"run_*_{method}.json"))
    return files[-1] if files else None


def run_eval(method: str = "treatment") -> float:
    """Run eval and return mean F1. Returns -1 on failure."""
    result = subprocess.run(
        [sys.executable, "eval/eval.py", "--method", method, "--n-docs", str(EVAL_N_DOCS)],
        cwd=REPO_DIR,
        capture_output=True,
        text=True,
        timeout=1200,
        env={**os.environ, "ANTHROPIC_BASE_URL": "http://localhost:18791", "ANTHROPIC_API_KEY": "placeholder"},
    )
    if result.returncode != 0:
        log.error(f"Eval failed: {result.stderr[-500:]}")
        return -1.0
    latest = get_latest_results(method)
    if not latest:
        return -1.0
    data = json.loads(latest.read_text())
    return data["mean_f1"]


def ask_llm_to_improve(
    client: anthropic.Anthropic,
    iteration: int,
    best_f1: float,
    failing_examples: list[dict],
    iteration_history: list[dict],
) -> dict[str, str] | None:
    """
    Ask Opus to propose ONE improvement to one of the mutable files.
    Returns {"file": rel_path, "content": new_file_content} or None.
    """
    # Build context
    files_content = "\n\n".join(
        f"=== {f} ===\n{read_file(f)}"
        for f in MUTABLE_FILES
        if (REPO_DIR / f).exists()
    )

    history_str = "\n".join(
        f"  Iter {h['iteration']}: {h['change_summary']} → F1={h['f1']:.1f}% ({'+' if h['kept'] else '-'})"
        for h in iteration_history[-5:]
    ) or "  (no history yet)"

    failing_str = json.dumps(failing_examples[:5], indent=2)

    prompt = f"""You are an AI researcher improving a Python library called **docboost**.

docboost prepends extracted key phrases from a document before an LLM answers a question about it.
Goal: maximize F1 score (LLM answer quality vs ground truth) on 45 real QA pairs across medicine, law, and computer science documents.

**Current status:**
- Baseline F1 (no docboost): {BASELINE_F1:.1f}%
- Best treatment F1 so far: {best_f1:.1f}%
- Iteration: {iteration + 1}/{N_ITERATIONS}

**Iteration history:**
{history_str}

**Worst-performing examples this iteration:**
{failing_str}

**Current mutable files:**
{files_content}

**Your task:**
Propose ONE specific, targeted improvement to ONE of these files:
  - docboost/extractor.py
  - docboost/stoplist.py
  - docboost/dedup.py
  - docboost/prompt_builder.py

Rules:
- Do NOT modify eval files or any other file
- Make ONE focused change — not a full rewrite
- The change must be grounded in evidence from the failing examples
- Reason step-by-step before proposing the change

Respond in this EXACT JSON format (no markdown, no explanation outside the JSON):
{{
  "diagnosis": "one sentence — what is causing the failures",
  "hypothesis": "one sentence — what change will fix it and why",
  "file": "docboost/extractor.py",
  "content": "<<< FULL FILE CONTENT HERE — complete valid Python >>>"
}}"""

    response = client.messages.create(
        model=RESEARCH_MODEL,
        max_tokens=4000,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = response.content[0].text.strip()

    # Strip markdown if present
    if raw.startswith("```"):
        lines = raw.split("\n")
        raw = "\n".join(lines[1:-1])

    try:
        proposal = json.loads(raw)
        log.info(f"  Diagnosis: {proposal.get('diagnosis', '?')}")
        log.info(f"  Hypothesis: {proposal.get('hypothesis', '?')}")
        return proposal
    except json.JSONDecodeError:
        # Try to extract JSON block
        start = raw.find("{")
        end = raw.rfind("}") + 1
        if start >= 0 and end > start:
            try:
                proposal = json.loads(raw[start:end])
                log.info(f"  Diagnosis: {proposal.get('diagnosis', '?')}")
                log.info(f"  Hypothesis: {proposal.get('hypothesis', '?')}")
                return proposal
            except Exception:
                pass
        log.error(f"Failed to parse LLM response: {raw[:300]}")
        return None


def git_commit(message: str) -> None:
    subprocess.run(
        ["git", "commit", "-am", message],
        cwd=REPO_DIR,
        capture_output=True,
    )


def main() -> None:
    log.info("=" * 60)
    log.info(f"Docboost Autoresearch Loop — {N_ITERATIONS} iterations")
    log.info(f"Baseline F1: {BASELINE_F1:.1f}%")
    log.info(f"Model: {RESEARCH_MODEL}")
    log.info("=" * 60)

    client = anthropic.Anthropic(
        base_url=os.environ.get("ANTHROPIC_BASE_URL", "http://localhost:18791"),
        api_key=os.environ.get("ANTHROPIC_API_KEY", "placeholder"),
    )

    best_f1 = 0.0
    # Get current treatment F1 as starting point
    latest_treatment = get_latest_results("treatment")
    if latest_treatment:
        best_f1 = json.loads(latest_treatment.read_text())["mean_f1"]
        log.info(f"Starting treatment F1: {best_f1:.1f}%")

    iteration_history: list[dict] = []

    for iteration in range(N_ITERATIONS):
        log.info(f"\n--- Iteration {iteration + 1}/{N_ITERATIONS} ---")

        # Get failing examples from latest treatment run
        latest = get_latest_results("treatment")
        failing = get_failing_examples(latest) if latest else []

        # Ask LLM for improvement
        log.info("Asking Opus for improvement proposal...")
        proposal = ask_llm_to_improve(client, iteration, best_f1, failing, iteration_history)
        if not proposal:
            log.warning("No valid proposal — skipping iteration")
            continue

        target_file = proposal.get("file", "")
        new_content = proposal.get("content", "")

        if target_file not in MUTABLE_FILES:
            log.warning(f"Proposed file not in mutable list: {target_file} — skipping")
            continue
        if not new_content.strip():
            log.warning("Empty file content — skipping")
            continue

        # Backup and apply
        backup = backup_files()
        write_file(target_file, new_content)
        log.info(f"Applied change to {target_file}")

        # Validate syntax
        check = subprocess.run(
            [sys.executable, "-c", f"import ast; ast.parse(open('{REPO_DIR / target_file}').read())"],
            capture_output=True
        )
        if check.returncode != 0:
            log.error("Syntax error in proposed file — reverting")
            restore_files(backup)
            iteration_history.append({
                "iteration": iteration + 1,
                "change_summary": f"{target_file}: syntax error",
                "f1": best_f1,
                "kept": False,
            })
            continue

        # Run eval
        log.info(f"Running eval ({EVAL_N_DOCS} docs)...")
        new_f1 = run_eval()
        log.info(f"Result: {new_f1:.1f}% (was {best_f1:.1f}%)")

        change_summary = proposal.get("hypothesis", target_file)[:80]

        if new_f1 > best_f1:
            log.info(f"✅ IMPROVEMENT +{new_f1 - best_f1:.1f} points — keeping")
            best_f1 = new_f1
            git_commit(f"research iter {iteration+1}: +{new_f1-best_f1:.1f}F1 — {change_summary}")
            kept = True
        else:
            log.info(f"❌ No improvement ({new_f1:.1f}% vs {best_f1:.1f}%) — reverting")
            restore_files(backup)
            kept = False

        iteration_history.append({
            "iteration": iteration + 1,
            "file": target_file,
            "change_summary": change_summary,
            "f1": new_f1,
            "kept": kept,
            "diagnosis": proposal.get("diagnosis", ""),
        })

        time.sleep(2)

    log.info("\n" + "=" * 60)
    log.info(f"DONE — Best F1: {best_f1:.1f}% (baseline: {BASELINE_F1:.1f}%, delta: {best_f1 - BASELINE_F1:+.1f})")
    log.info("Iteration summary:")
    for h in iteration_history:
        status = "✅" if h["kept"] else "❌"
        log.info(f"  {status} Iter {h['iteration']}: {h['change_summary'][:60]} → {h['f1']:.1f}%")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
