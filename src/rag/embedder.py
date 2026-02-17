"""Embedding providers: OpenAI and Fake."""

from __future__ import annotations

import hashlib
from typing import Protocol, runtime_checkable

from openai import OpenAI


@runtime_checkable
class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]:
        ...

    @property
    def dimension(self) -> int:
        ...


class FakeEmbedder:
    """Deterministic fake embedder for testing.

    Produces 64-dim vectors from text hashes for reproducibility.
    """

    @property
    def dimension(self) -> int:
        return 64

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._text_to_vector(t) for t in texts]

    @staticmethod
    def _text_to_vector(text: str) -> list[float]:
        # Use two hashes to get 64 bytes (128 hex chars)
        h1 = hashlib.sha256(text.encode()).hexdigest()
        h2 = hashlib.sha256((text + "_salt").encode()).hexdigest()
        h = h1 + h2  # 128 hex chars
        values = []
        for i in range(0, 128, 2):
            byte_val = int(h[i:i+2], 16)
            values.append((byte_val - 128) / 128.0)
        return values


class OpenAIEmbedder:
    """OpenAI embeddings provider."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-small"):
        self._client = OpenAI(api_key=api_key)
        self._model = model

    @property
    def dimension(self) -> int:
        return 1536

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self._client.embeddings.create(
            model=self._model,
            input=texts,
        )
        return [item.embedding for item in response.data]
