import json
import structlog
from datetime import datetime
from redis.asyncio import Redis, ConnectionPool
from redis.exceptions import RedisError

from src.domain.models.conversation import ConversationSession, ConversationMessage, MessageRole
from src.domain.errors import CacheUnavailableError
from src.infrastructure.config import Settings

logger = structlog.get_logger(__name__)


class RedisSessionRepository:
    def __init__(self, settings: Settings) -> None:
        self._pool = ConnectionPool.from_url(
            settings.redis_url,
            max_connections=10,
            socket_connect_timeout=5,
            socket_timeout=5,
            decode_responses=True,
        )
        self._ttl = settings.redis_session_ttl_seconds

    def _client(self) -> Redis:
        return Redis(connection_pool=self._pool)

    def _session_key(self, session_id: str) -> str:
        return f"session:{session_id}"

    async def get_session(self, session_id: str) -> ConversationSession | None:
        try:
            async with self._client() as client:
                raw = await client.get(self._session_key(session_id))
                if raw is None:
                    return None
                data = json.loads(raw)
                messages = [
                    ConversationMessage(
                        role=MessageRole(m["role"]),
                        content=m.get("content") or "",
                        tool_call_id=m.get("tool_call_id"),
                        tool_calls=m.get("tool_calls"),
                    )
                    for m in data["messages"]
                ]
                session = ConversationSession(
                    session_id=session_id,
                    messages=messages,
                    created_at=datetime.fromisoformat(data["created_at"]),
                    last_active=datetime.fromisoformat(data["last_active"]),
                )
                return session
        except RedisError as exc:
            logger.error("redis_session_get_error", session_id=session_id, error=str(exc))
            raise CacheUnavailableError(f"Redis error: {exc}")

    async def save_session(self, session: ConversationSession) -> None:
        data = {
            "session_id": session.session_id,
            "created_at": session.created_at.isoformat(),
            "last_active": session.last_active.isoformat(),
            "messages": [
                {
                    "role": m.role.value,
                    "content": m.content,
                    "tool_call_id": m.tool_call_id,
                    "tool_calls": m.tool_calls,
                }
                for m in session.messages
            ],
        }
        try:
            async with self._client() as client:
                await client.setex(
                    self._session_key(session.session_id),
                    self._ttl,
                    json.dumps(data),
                )
        except RedisError as exc:
            logger.error("redis_session_save_error", session_id=session.session_id, error=str(exc))
            raise CacheUnavailableError(f"Redis error: {exc}")

    async def delete_session(self, session_id: str) -> bool:
        try:
            async with self._client() as client:
                deleted = await client.delete(self._session_key(session_id))
                return deleted > 0
        except RedisError as exc:
            logger.error("redis_session_delete_error", session_id=session_id, error=str(exc))
            raise CacheUnavailableError(f"Redis error: {exc}")

    async def close(self) -> None:
        await self._pool.aclose()
