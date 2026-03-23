"""FastAPI service for docboost."""
from __future__ import annotations

import os
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .api import DocBoost
from .types import BoostConfig

app = FastAPI(title="docboost", version="0.2.0")
_db = DocBoost()


# --- Request / Response models ---

class BoostConfigRequest(BaseModel):
    placement: str = "end"
    verbatim: bool = True
    band_a_range: list[int] = [1, 7]
    band_b_range: list[int] = [6, 10]
    max_phrases: int = 12


class BoostRequest(BaseModel):
    document: str
    question: str
    config: BoostConfigRequest | None = None


class BoostResponse(BaseModel):
    prompt: str
    phrases: list[str]
    overhead: float
    extraction_active: bool


class AskRequest(BaseModel):
    document: str
    question: str
    model: str
    config: BoostConfigRequest | None = None


class AskResponse(BaseModel):
    answer: str
    prompt_used: str
    overhead: float


class HealthResponse(BaseModel):
    status: str
    version: str


class ConfigDefaultsResponse(BaseModel):
    placement: str
    verbatim: bool
    band_a_range: list[int]
    band_b_range: list[int]
    max_phrases: int


# --- Helpers ---

def _to_boost_config(req: BoostConfigRequest | None) -> BoostConfig | None:
    if req is None:
        return None
    return BoostConfig(
        placement=req.placement,
        verbatim=req.verbatim,
        band_a_range=tuple(req.band_a_range),
        band_b_range=tuple(req.band_b_range),
        max_phrases=req.max_phrases,
    )


def _make_llm_fn(model: str):
    """Build an LLM callable, or raise HTTPException if deps/keys missing."""
    if model.startswith(("gpt-", "o1-", "o3-")):
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise HTTPException(status_code=503, detail="OPENAI_API_KEY not configured")
        try:
            import openai
        except ImportError:
            raise HTTPException(status_code=503, detail="openai package not installed")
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
            raise HTTPException(status_code=503, detail="ANTHROPIC_API_KEY not configured")
        try:
            import anthropic
        except ImportError:
            raise HTTPException(status_code=503, detail="anthropic package not installed")
        kwargs: dict[str, Any] = {"api_key": api_key}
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
        raise HTTPException(status_code=400, detail=f"Unknown model prefix: {model}")


# --- Endpoints ---

@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok", version="0.2.0")


@app.get("/config/defaults", response_model=ConfigDefaultsResponse)
def config_defaults():
    cfg = BoostConfig()
    return ConfigDefaultsResponse(
        placement=cfg.placement,
        verbatim=cfg.verbatim,
        band_a_range=list(cfg.band_a_range),
        band_b_range=list(cfg.band_b_range),
        max_phrases=cfg.max_phrases,
    )


@app.post("/boost", response_model=BoostResponse)
def boost(req: BoostRequest):
    result = _db.boost(
        document=req.document,
        question=req.question,
        config=_to_boost_config(req.config),
    )
    return BoostResponse(
        prompt=result.prompt,
        phrases=result.extracted_phrases,
        overhead=result.token_overhead,
        extraction_active=result.extraction_active,
    )


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    llm_fn = _make_llm_fn(req.model)
    result = _db.ask(
        document=req.document,
        question=req.question,
        llm_fn=llm_fn,
        config=_to_boost_config(req.config),
    )
    return AskResponse(
        answer=result.answer,
        prompt_used=result.boosted_prompt.prompt,
        overhead=result.boosted_prompt.token_overhead,
    )
