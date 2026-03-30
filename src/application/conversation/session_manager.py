import uuid
import structlog

from src.domain.models.conversation import (
    ConversationSession,
    ConversationMessage,
    MessageRole,
)
from src.domain.ports.session_repo_port import SessionRepositoryPort
from src.domain.errors import SessionNotFoundError

logger = structlog.get_logger(__name__)


class SessionMemoryUseCase:
    def __init__(self, session_repo: SessionRepositoryPort) -> None:
        self._repo = session_repo

    async def get_or_create(self, session_id: str | None) -> ConversationSession:
        if session_id:
            session = await self._repo.get_session(session_id)
            if session is not None:
                return session
            logger.info("session_not_found_creating_new", session_id=session_id)

        new_id = session_id or str(uuid.uuid4())
        session = ConversationSession(session_id=new_id)
        await self._repo.save_session(session)
        return session

    async def save(self, session: ConversationSession) -> None:
        await self._repo.save_session(session)

    async def delete(self, session_id: str) -> bool:
        deleted = await self._repo.delete_session(session_id)
        if deleted:
            logger.info("session_deleted", session_id=session_id)
        return deleted

    async def append_and_save(
        self,
        session: ConversationSession,
        message: ConversationMessage,
    ) -> None:
        session.add_message(message)
        await self._repo.save_session(session)
