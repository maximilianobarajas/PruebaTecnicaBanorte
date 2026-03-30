from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum


class MessageRole(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass(frozen=True)
class ConversationMessage:
    role: MessageRole
    content: str
    tool_call_id: str | None = None
    tool_calls: list[dict] | None = None


@dataclass
class ConversationSession:
    session_id: str
    messages: list[ConversationMessage] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.utcnow)
    last_active: datetime = field(default_factory=datetime.utcnow)

    def add_message(self, message: ConversationMessage) -> None:
        self.messages.append(message)
        self.last_active = datetime.utcnow()

    def get_recent_messages(self, max_turns: int = 10) -> list[ConversationMessage]:
        non_system = [m for m in self.messages if m.role != MessageRole.SYSTEM]
        return non_system[-(max_turns * 2):]
