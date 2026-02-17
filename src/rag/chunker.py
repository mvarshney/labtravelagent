"""Document chunker for RAG pipeline."""

from __future__ import annotations

from dataclasses import dataclass

from src.rag.document_loader import Document


@dataclass
class Chunk:
    text: str
    metadata: dict
    source: str
    chunk_index: int


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 500,
    overlap: int = 100,
) -> list[Chunk]:
    """Split documents into overlapping chunks."""
    chunks = []
    for doc in documents:
        text = doc.content
        start = 0
        idx = 0
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end]
            if chunk_text.strip():
                chunks.append(Chunk(
                    text=chunk_text,
                    metadata={**doc.metadata, "chunk_index": idx},
                    source=doc.source,
                    chunk_index=idx,
                ))
            idx += 1
            start = end - overlap
    return chunks
