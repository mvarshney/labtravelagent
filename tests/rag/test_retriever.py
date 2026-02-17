"""Tests for RAG retriever pipeline."""

import pytest

from src.rag.chunker import chunk_documents
from src.rag.document_loader import load_policy_documents
from src.rag.embedder import FakeEmbedder
from src.rag.retriever import PolicyRetriever
from src.rag.vector_store import VectorStore


@pytest.fixture
def loaded_retriever():
    """Build a full RAG pipeline with fake embedder and real policy docs."""
    embedder = FakeEmbedder()
    store = VectorStore(embedder=embedder, collection_name="test_policies")
    docs = load_policy_documents()
    chunks = chunk_documents(docs, chunk_size=500, overlap=100)
    store.ingest(chunks)
    return PolicyRetriever(vector_store=store, top_k=3, relevance_threshold=2.0)


def test_retrieval_finds_results(loaded_retriever):
    result = loaded_retriever.retrieve("cancellation policy refund")
    assert result.found is True
    assert len(result.passages) > 0
    assert len(result.citations) > 0


def test_retrieval_has_citations(loaded_retriever):
    result = loaded_retriever.retrieve("baggage weight limit")
    if result.found:
        for citation in result.citations:
            assert "#chunk" in citation


def test_no_policy_found():
    """With strict threshold, unrelated query returns no results."""
    embedder = FakeEmbedder()
    store = VectorStore(embedder=embedder, collection_name="test_empty")
    retriever = PolicyRetriever(
        vector_store=store, top_k=3, relevance_threshold=0.001
    )
    result = retriever.retrieve("quantum physics equations")
    assert result.found is False
    assert len(result.passages) == 0


def test_vector_store_count(loaded_retriever):
    assert loaded_retriever.vector_store.count > 0


def test_fake_embedder_deterministic():
    embedder = FakeEmbedder()
    v1 = embedder.embed(["test query"])
    v2 = embedder.embed(["test query"])
    assert v1 == v2


def test_fake_embedder_dimension():
    embedder = FakeEmbedder()
    assert embedder.dimension == 64
    vectors = embedder.embed(["hello"])
    assert len(vectors[0]) == 64
