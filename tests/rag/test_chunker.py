"""Tests for document chunker."""

from src.rag.chunker import chunk_documents
from src.rag.document_loader import Document


def test_chunks_single_document():
    doc = Document(content="A" * 1000, metadata={"test": True}, source="test.md")
    chunks = chunk_documents([doc], chunk_size=500, overlap=100)
    assert len(chunks) >= 2


def test_chunk_overlap():
    doc = Document(content="ABCDEFGHIJ" * 100, metadata={}, source="test.md")
    chunks = chunk_documents([doc], chunk_size=500, overlap=100)
    if len(chunks) >= 2:
        end_of_first = chunks[0].text[-100:]
        start_of_second = chunks[1].text[:100]
        assert end_of_first == start_of_second


def test_chunk_metadata_preserved():
    doc = Document(content="X" * 600, metadata={"filename": "test.md"}, source="s.md")
    chunks = chunk_documents([doc])
    for chunk in chunks:
        assert "filename" in chunk.metadata
        assert "chunk_index" in chunk.metadata


def test_empty_document():
    doc = Document(content="", metadata={}, source="empty.md")
    chunks = chunk_documents([doc])
    assert len(chunks) == 0


def test_chunk_indexes_sequential():
    doc = Document(content="Y" * 2000, metadata={}, source="t.md")
    chunks = chunk_documents([doc], chunk_size=500, overlap=100)
    for i, chunk in enumerate(chunks):
        assert chunk.chunk_index == i


def test_chunks_from_real_policies():
    from src.rag.document_loader import load_policy_documents
    docs = load_policy_documents()
    chunks = chunk_documents(docs, chunk_size=500, overlap=100)
    assert len(chunks) > 10  # should produce many chunks from 4 docs
