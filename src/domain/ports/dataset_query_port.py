from typing import Protocol, runtime_checkable
from src.domain.models.analysis import QueryResult


@runtime_checkable
class DatasetQueryPort(Protocol):
    async def execute_tool(
        self,
        tool_name: str,
        parameters: dict,
    ) -> QueryResult:
        ...

    async def reload(self, path: str) -> int:
        ...

    def is_loaded(self) -> bool:
        ...

    def get_schema(self) -> dict:
        ...
