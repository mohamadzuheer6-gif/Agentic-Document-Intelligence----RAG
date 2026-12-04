"""Embedding generation service."""

from __future__ import annotations

import hashlib
import math

from openai import AsyncOpenAI

from app.core.config import Settings, get_settings

EMBEDDING_DIMENSION = 3072


class EmbeddingService:
    """Generate embeddings with OpenAI and deterministic fallback."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._client = (
            AsyncOpenAI(api_key=self._settings.openai_api_key)
            if self._settings.openai_api_key
            else None
        )

    async def embed_text(self, text: str) -> list[float]:
        """Generate vector embedding for input text."""
        vecs = await self.embed_texts([text])
        return vecs[0]

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Batch embeddings (single API call when using OpenAI)."""
        if not texts:
            return []
        if self._client is not None:
            response = await self._client.embeddings.create(
                model=self._settings.embedding_model,
                input=texts,
            )
            ordered = sorted(response.data, key=lambda d: d.index)
            return [[float(value) for value in item.embedding] for item in ordered]

        if not self._settings.embedding_fallback_enabled:
            raise RuntimeError("OPENAI_API_KEY is required when fallback is disabled")
        return [_deterministic_fallback_embedding(text) for text in texts]


def _deterministic_fallback_embedding(text: str) -> list[float]:
    """Create deterministic unit-normalized vector for local/testing runs."""
    values: list[float] = []
    for index in range(EMBEDDING_DIMENSION):
        digest = hashlib.sha256(f"{index}:{text}".encode("utf-8")).digest()
        raw = int.from_bytes(digest[:4], "big") / 2**32
        values.append((raw * 2.0) - 1.0)
    norm = math.sqrt(sum(component * component for component in values))
    if norm == 0:
        return values
    return [component / norm for component in values]
