"""Policy retriever with citation support and relevance threshold."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.rag.vector_store import VectorStore


@dataclass
class RetrievalResult:
    query: str
    passages: list[dict[str, Any]] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    found: bool = False


class PolicyRetriever:
    """Retrieves relevant policy passages from the vector store."""

    def __init__(
        self,
        vector_store: VectorStore,
        top_k: int = 3,
        relevance_threshold: float = 1.0,
    ):
        self.vector_store = vector_store
        self.top_k = top_k
        self.relevance_threshold = relevance_threshold

    def retrieve(self, query: str) -> RetrievalResult:
        """Retrieve relevant policy passages for a query.

        Returns RetrievalResult with found=False if no relevant passages.
        """
        raw_results = self.vector_store.query(query, top_k=self.top_k)

        relevant = [
            r for r in raw_results
            if r["distance"] <= self.relevance_threshold
        ]

        if not relevant:
            return RetrievalResult(
                query=query,
                found=False,
            )

        citations = []
        for r in relevant:
            source = r["metadata"].get("filename", "unknown")
            chunk_idx = r["metadata"].get("chunk_index", 0)
            citations.append(f"{source}#chunk{chunk_idx}")

        return RetrievalResult(
            query=query,
            passages=relevant,
            citations=citations,
            found=True,
        )
