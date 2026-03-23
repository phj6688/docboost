"""LangChain adapter for docboost."""
from __future__ import annotations

from typing import Any

try:
    from langchain_core.callbacks import CallbackManagerForRetrieverRun
    from langchain_core.retrievers import BaseRetriever
    from langchain_core.documents import Document
except ImportError:
    raise ImportError(
        "langchain-core is required for the LangChain adapter. "
        "Install with: pip install langchain-core"
    )

from docboost.api import DocBoost
from docboost.types import BoostConfig, AnswerResult


class DocBoostRetriever(BaseRetriever):
    """Wraps a full document with DocBoost preprocessing.

    Use in place of a vector store retriever when you have the full document.
    Returns a single Document whose page_content is the boosted prompt.
    """

    document: str
    boost_config: BoostConfig | None = None

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun | None = None
    ) -> list[Document]:
        db = DocBoost()
        result = db.boost(document=self.document, question=query, config=self.boost_config)
        return [Document(page_content=result.prompt)]

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: Any = None
    ) -> list[Document]:
        raise NotImplementedError("Async not supported")

    def get_relevant_documents(self, query: str, **kwargs: Any) -> list[Document]:
        """Backward-compat alias for invoke()."""
        return self._get_relevant_documents(query)


class DocBoostChain:
    """Ready-to-use QA chain. Give it a document and an LLM."""

    def __init__(
        self, document: str, llm: Any, config: BoostConfig | None = None
    ):
        self.document = document
        self.llm = llm
        self.config = config

    def run(self, question: str) -> AnswerResult:
        db = DocBoost()
        return db.ask(
            document=self.document,
            question=question,
            llm_fn=lambda p: self.llm.invoke(p),
            config=self.config,
        )
