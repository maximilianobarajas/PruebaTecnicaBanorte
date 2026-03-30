import json
import structlog
from typing import Any
from redis.asyncio import Redis, ConnectionPool
from redis.exceptions import RedisError, ConnectionError as RedisConnectionError

from src.domain.errors import CacheUnavailableError
from src.infrastructure.config import Settings

logger = structlog.get_logger(__name__)


class RedisCacheStore:
    def __init__(self, settings: Settings) -> None:
        self._pool = ConnectionPool.from_url(
            settings.redis_url,
            max_connections=20,
            socket_connect_timeout=5,
            socket_timeout=5,
            decode_responses=True,
        )
        self._default_ttl = settings.redis_cache_ttl_seconds

    def _client(self) -> Redis:
        return Redis(connection_pool=self._pool)

    async def get(self, key: str) -> Any | None:
        try:
            async with self._client() as client:
                raw = await client.get(key)
                if raw is None:
                    return None
                return json.loads(raw)
        except RedisConnectionError as exc:
            logger.warning("redis_connection_error_get", key=key, error=str(exc))
            raise CacheUnavailableError(f"Redis unavailable: {exc}")
        except RedisError as exc:
            logger.error("redis_error_get", key=key, error=str(exc))
            raise CacheUnavailableError(f"Redis error: {exc}")
        except json.JSONDecodeError as exc:
            logger.error("redis_json_decode_error", key=key, error=str(exc))
            return None

    async def set(self, key: str, value: Any, ttl: int | None = None) -> None:
        effective_ttl = ttl if ttl is not None else self._default_ttl
        try:
            async with self._client() as client:
                await client.setex(key, effective_ttl, json.dumps(value))
        except RedisConnectionError as exc:
            logger.warning("redis_connection_error_set", key=key, error=str(exc))
            raise CacheUnavailableError(f"Redis unavailable: {exc}")
        except RedisError as exc:
            logger.error("redis_error_set", key=key, error=str(exc))
            raise CacheUnavailableError(f"Redis error: {exc}")

    async def delete(self, key: str) -> None:
        try:
            async with self._client() as client:
                await client.delete(key)
        except RedisError as exc:
            logger.warning("redis_error_delete", key=key, error=str(exc))
            raise CacheUnavailableError(f"Redis error: {exc}")

    async def exists(self, key: str) -> bool:
        try:
            async with self._client() as client:
                return bool(await client.exists(key))
        except RedisError as exc:
            logger.warning("redis_error_exists", key=key, error=str(exc))
            return False

    async def health_check(self) -> bool:
        try:
            async with self._client() as client:
                return await client.ping()
        except Exception as exc:
            logger.error("redis_health_check_failed", error=str(exc))
            return False

    async def close(self) -> None:
        await self._pool.aclose()
