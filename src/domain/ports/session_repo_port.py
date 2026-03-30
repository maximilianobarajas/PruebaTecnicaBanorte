from typing import Protocol, runtime_checkable
from src.domain.models.conversation import ConversationSession


@runtime_checkable
class SessionRepositoryPort(Protocol):
    async def get_session(self, session_id: str) -> ConversationSession | None:
        ...

    async def save_session(self, session: ConversationSession) -> None:
        ...

    async def delete_session(self, session_id: str) -> bool:
        ...
