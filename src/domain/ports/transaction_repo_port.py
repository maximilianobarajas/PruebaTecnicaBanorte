from typing import Protocol, runtime_checkable
from src.domain.models.transaction import RawTransaction, StandardizedTransaction


@runtime_checkable
class TransactionRepositoryPort(Protocol):
    async def load_raw(self, path: str) -> list[RawTransaction]:
        ...

    async def save_standardized(
        self,
        transactions: list[StandardizedTransaction],
        path: str,
    ) -> int:
        ...

    async def load_standardized(self, path: str) -> list[StandardizedTransaction]:
        ...
