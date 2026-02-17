"""Tests for document loader."""

from src.rag.document_loader import load_policy_documents


def test_loads_all_policy_documents():
    docs = load_policy_documents()
    assert len(docs) == 4


def test_document_has_content():
    docs = load_policy_documents()
    for doc in docs:
        assert len(doc.content) > 100


def test_document_metadata():
    docs = load_policy_documents()
    for doc in docs:
        assert "filename" in doc.metadata
        assert doc.metadata["type"] == "policy"
        assert doc.source.endswith(".md")
