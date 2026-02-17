"""ChromaDB vector store wrapper."""

from __future__ import annotations

from typing import Any

import chromadb

from src.rag.chunker import Chunk
from src.rag.embedder import Embedder


class VectorStore:
    """ChromaDB-backed vector store for policy documents."""

    def __init__(
        self,
        embedder: Embedder,
        collection_name: str = "policies",
        persist_directory: str | None = None,
    ):
        self.embedder = embedder
        if persist_directory:
            self._client = chromadb.PersistentClient(path=persist_directory)
        else:
            self._client = chromadb.Client()
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def ingest(self, chunks: list[Chunk]) -> int:
        """Ingest chunks into the vector store. Returns count ingested."""
        if not chunks:
            return 0

        texts = [c.text for c in chunks]
        embeddings = self.embedder.embed(texts)
        ids = [f"{c.source}::{c.chunk_index}" for c in chunks]
        metadatas = [c.metadata for c in chunks]

        self._collection.add(
            documents=texts,
            embeddings=embeddings,
            ids=ids,
            metadatas=metadatas,
        )
        return len(chunks)

    def query(
        self,
        query_text: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Query the store and return top-k results with metadata."""
        query_embedding = self.embedder.embed([query_text])[0]
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        items = []
        for i in range(len(results["ids"][0])):
            items.append({
                "id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
            })
        return items

    @property
    def count(self) -> int:
        return self._collection.count()
