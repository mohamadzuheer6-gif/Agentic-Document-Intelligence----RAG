"""Cache-first behavior for exact retrieval responses."""

from __future__ import annotations

import hashlib
import json

from redis.asyncio import Redis

from app.core.config import Settings, get_settings
from app.retrieval.schemas import RetrievalResult
from app.storage.cache.redis_client import get_redis_client


class CacheService:
    """Exact response cache helper."""

    def __init__(self, redis_client: Redis | None = None, settings: Settings | None = None) -> None:
        self._redis = redis_client or get_redis_client()
        self._settings = settings or get_settings()

    @staticmethod
    def make_key(query: str, document_ids: list[str] | None = None) -> str:
        """Cache key includes document scope so scoped retrieval does not reuse global results."""
        if document_ids:
            scope = "|".join(sorted(document_ids))
            payload = f"{query}\n{scope}"
        else:
            payload = query
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return f"retrieval_cache:{digest}"

    async def get(self, query: str, document_ids: list[str] | None = None) -> RetrievalResult | None:
        raw = await self._redis.get(self.make_key(query, document_ids))
        if not raw:
            return None
        return RetrievalResult.model_validate(json.loads(raw))

    async def set(self, query: str, value: RetrievalResult, document_ids: list[str] | None = None) -> None:
        await self._redis.set(
            self.make_key(query, document_ids),
            json.dumps(value.model_dump()),
            ex=self._settings.cache_ttl_seconds,
        )
