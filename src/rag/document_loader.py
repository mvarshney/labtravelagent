"""Load policy documents from markdown files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

POLICY_DIR = Path(__file__).parent / "policy_documents"


@dataclass
class Document:
    content: str
    metadata: dict
    source: str


def load_policy_documents(directory: Path | None = None) -> list[Document]:
    """Load all markdown policy documents from the directory."""
    dir_path = directory or POLICY_DIR
    documents = []
    for path in sorted(dir_path.glob("*.md")):
        content = path.read_text()
        documents.append(Document(
            content=content,
            metadata={"filename": path.name, "type": "policy"},
            source=str(path),
        ))
    return documents
