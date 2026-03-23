"""CLI for docboost."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import typer

app = typer.Typer(add_completion=False)


def _read_doc(path: str) -> str:
    p = Path(path)
    if not p.exists():
        typer.echo(f"Error: file not found: {path}", err=True)
        raise typer.Exit(1)
    return p.read_text(encoding="utf-8")


def _make_llm_fn(model: str):
    """Return a callable that sends a prompt to the right provider."""
    if model.startswith(("gpt-", "o1-", "o3-")):
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            typer.echo("Error: OPENAI_API_KEY not set", err=True)
            raise typer.Exit(1)
        try:
            import openai
        except ImportError:
            typer.echo("Error: openai package not installed. Run: pip install openai", err=True)
            raise typer.Exit(1)
        client = openai.OpenAI(api_key=api_key)

        def call_openai(prompt: str) -> str:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
            )
            return resp.choices[0].message.content or ""

        return call_openai

    elif model.startswith("claude-"):
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            typer.echo("Error: ANTHROPIC_API_KEY not set", err=True)
            raise typer.Exit(1)
        try:
            import anthropic
        except ImportError:
            typer.echo("Error: anthropic package not installed. Run: pip install anthropic", err=True)
            raise typer.Exit(1)
        kwargs: dict = {"api_key": api_key}
        base_url = os.environ.get("ANTHROPIC_BASE_URL")
        if base_url:
            kwargs["base_url"] = base_url
        client = anthropic.Anthropic(**kwargs)

        def call_anthropic(prompt: str) -> str:
            resp = client.messages.create(
                model=model,
                max_tokens=1024,
                messages=[{"role": "user", "content": prompt}],
            )
            return resp.content[0].text

        return call_anthropic

    else:
        typer.echo(f"Error: unknown model prefix: {model}. Use gpt-*, o1-*, o3-*, or claude-*", err=True)
        raise typer.Exit(1)


@app.command()
def boost(
    doc: str = typer.Option(..., "--doc", help="Path to document file"),
    question: str = typer.Option(..., "--question", help="Question to ask"),
    verbose: bool = typer.Option(False, "--verbose", help="Show phrases and overhead"),
):
    """Boost a document+question, print the enriched prompt."""
    from .api import DocBoost

    document = _read_doc(doc)
    db = DocBoost()
    result = db.boost(document=document, question=question)

    if verbose:
        typer.echo(f"Phrases: {result.extracted_phrases}", err=True)
        typer.echo(f"Overhead: {result.token_overhead:.2%}", err=True)
        typer.echo(f"Extraction active: {result.extraction_active}", err=True)
        typer.echo("---", err=True)

    typer.echo(result.prompt)


@app.command()
def ask(
    doc: str = typer.Option(..., "--doc", help="Path to document file"),
    question: str = typer.Option(..., "--question", help="Question to ask"),
    model: str = typer.Option(..., "--model", help="Model name (gpt-*, claude-*)"),
    verbose: bool = typer.Option(False, "--verbose", help="Show config details"),
):
    """Boost + call an LLM, print the answer."""
    from .api import DocBoost

    document = _read_doc(doc)
    llm_fn = _make_llm_fn(model)
    db = DocBoost()
    result = db.ask(document=document, question=question, llm_fn=llm_fn)

    if verbose:
        typer.echo(f"Phrases: {result.boosted_prompt.extracted_phrases}", err=True)
        typer.echo(f"Overhead: {result.boosted_prompt.token_overhead:.2%}", err=True)
        typer.echo("---", err=True)

    typer.echo(result.answer)


@app.command()
def compare(
    doc: str = typer.Option(..., "--doc", help="Path to document file"),
    question: str = typer.Option(..., "--question", help="Question to ask"),
    model: str = typer.Option(..., "--model", help="Model name (gpt-*, claude-*)"),
):
    """Run with and without boost, compare answers."""
    from .api import DocBoost

    document = _read_doc(doc)
    llm_fn = _make_llm_fn(model)
    db = DocBoost()

    # Boosted
    result = db.ask(document=document, question=question, llm_fn=llm_fn)

    # Raw (no boost)
    raw_prompt = f"{question}\n\n{document}"
    raw_answer = llm_fn(raw_prompt)

    typer.echo("=== WITHOUT BOOST ===")
    typer.echo(raw_answer)
    typer.echo()
    typer.echo("=== WITH BOOST ===")
    typer.echo(result.answer)
    typer.echo()
    typer.echo(f"Token overhead: {result.boosted_prompt.token_overhead:.2%}")
