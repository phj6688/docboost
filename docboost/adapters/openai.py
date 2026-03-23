"""OpenAI adapter for docboost."""
from __future__ import annotations

from typing import Any

try:
    import openai
except ImportError:
    raise ImportError(
        "openai is required for the OpenAI adapter. "
        "Install with: pip install openai"
    )

from docboost.api import DocBoost
from docboost.types import BoostConfig


class DocBoostOpenAI:
    """Wraps openai.OpenAI. Boosts the document before calling the API."""

    def __init__(
        self,
        client: openai.OpenAI,
        boost_config: BoostConfig | None = None,
    ):
        self.client = client
        self.boost_config = boost_config

    def chat_complete(
        self,
        document: str,
        question: str,
        **openai_kwargs: Any,
    ) -> openai.types.chat.ChatCompletion:
        db = DocBoost()
        boosted = db.boost(document=document, question=question, config=self.boost_config)
        return self.client.chat.completions.create(
            messages=[{"role": "user", "content": boosted.prompt}],
            **openai_kwargs,
        )
