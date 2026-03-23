"""Anthropic adapter for docboost."""
from __future__ import annotations

from typing import Any

try:
    import anthropic
except ImportError:
    raise ImportError(
        "anthropic is required for the Anthropic adapter. "
        "Install with: pip install anthropic"
    )

from docboost.api import DocBoost
from docboost.types import BoostConfig


class DocBoostAnthropic:
    """Wraps anthropic.Anthropic. Boosts the document before calling the API."""

    def __init__(
        self,
        client: anthropic.Anthropic,
        boost_config: BoostConfig | None = None,
    ):
        self.client = client
        self.boost_config = boost_config

    def message(
        self,
        document: str,
        question: str,
        **anthropic_kwargs: Any,
    ) -> anthropic.types.Message:
        db = DocBoost()
        boosted = db.boost(document=document, question=question, config=self.boost_config)
        return self.client.messages.create(
            messages=[{"role": "user", "content": boosted.prompt}],
            **anthropic_kwargs,
        )
