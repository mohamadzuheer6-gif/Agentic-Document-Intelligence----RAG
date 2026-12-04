"""Idempotency helpers backed by Redis."""

from redis.asyncio import Redis

from app.storage.cache.redis_client import get_redis_client


class IdempotencyService:
    """Acquire one-time keys to prevent duplicate external dispatch."""

    def __init__(self, redis_client: Redis | None = None) -> None:
        self._redis = redis_client or get_redis_client()

    async def acquire(self, key: str, ttl_seconds: int = 3600) -> bool:
        """Return True only for first successful acquisition."""
        return bool(await self._redis.set(name=f"idempotency:{key}", value="1", ex=ttl_seconds, nx=True))
