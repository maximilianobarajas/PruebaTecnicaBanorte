from typing import Protocol, runtime_checkable
from src.domain.models.analysis import LLMToolResponse


@runtime_checkable
class LLMPort(Protocol):
    async def complete_json(
        self,
        messages: list[dict],
        response_schema: dict,
    ) -> dict:
        ...

    async def complete_with_tools(
        self,
        messages: list[dict],
        tools: list[dict],
    ) -> LLMToolResponse:
        ...

    async def complete(
        self,
        messages: list[dict],
    ) -> str:
        ...

    async def health_check(self) -> bool:
        ...
