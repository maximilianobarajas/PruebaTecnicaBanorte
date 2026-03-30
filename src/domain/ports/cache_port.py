from typing import Protocol, runtime_checkable, Any


@runtime_checkable
class CachePort(Protocol):
    async def get(self, key: str) -> Any | None:
        ...

    async def set(self, key: str, value: Any, ttl: int | None = None) -> None:
        ...

    async def delete(self, key: str) -> None:
        ...

    async def exists(self, key: str) -> bool:
        ...

    async def health_check(self) -> bool:
        ...
