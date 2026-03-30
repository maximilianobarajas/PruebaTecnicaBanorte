import asyncio
import hashlib
import json
import structlog
from dataclasses import dataclass

from src.domain.models.transaction import RawTransaction, StandardizedTransaction, VALID_CATEGORIES
from src.domain.ports.llm_port import LLMPort
from src.domain.ports.cache_port import CachePort
from src.domain.ports.transaction_repo_port import TransactionRepositoryPort
from src.domain.errors import LLMValidationError, CacheUnavailableError
from src.infrastructure.llm.prompt_builder import (
    STANDARDIZATION_SYSTEM_PROMPT,
    build_standardization_user_message,
)

logger = structlog.get_logger(__name__)

STANDARDIZATION_SCHEMA = {
    "required": ["merchant_estandarizado", "categoria", "confidence", "explicacion_corta"]
}

CACHE_PREFIX = "std:v1:"


@dataclass
class BatchResult:
    total: int
    processed: int
    cached: int
    failed: int
    results: list[StandardizedTransaction]
    failed_ids: list[str]


class StandardizeBatchUseCase:
    def __init__(
        self,
        llm: LLMPort,
        cache: CachePort,
        repo: TransactionRepositoryPort,
        batch_size: int = 10,
        concurrency: int = 5,
    ) -> None:
        self._llm = llm
        self._cache = cache
        self._repo = repo
        self._batch_size = batch_size
        self._semaphore = asyncio.Semaphore(concurrency)

    @staticmethod
    def _cache_key(tx: RawTransaction) -> str:
        canonical = f"{tx.descripcion_original}|{tx.monto}|{tx.canal}|{tx.pais}"
        digest = hashlib.sha256(canonical.encode()).hexdigest()
        return f"{CACHE_PREFIX}{digest}"

    async def execute(self, input_path: str, output_path: str) -> BatchResult:
        raw_transactions = await self._repo.load_raw(input_path)
        total = len(raw_transactions)
        logger.info("standardize_batch_start", total=total, input_path=input_path)

        results: list[StandardizedTransaction] = []
        failed_ids: list[str] = []
        cached_count = 0

        cache_keys = [self._cache_key(tx) for tx in raw_transactions]
        cached_map: dict[str, StandardizedTransaction] = {}
        uncached_transactions: list[RawTransaction] = []

        for tx, key in zip(raw_transactions, cache_keys):
            try:
                cached = await self._cache.get(key)
                if cached is not None:
                    from datetime import datetime
                    standardized = StandardizedTransaction(
                        id_transaccion=tx.id_transaccion,
                        descripcion_original=tx.descripcion_original,
                        monto=tx.monto,
                        canal=tx.canal,
                        pais=tx.pais,
                        fecha=tx.fecha,
                        merchant_estandarizado=cached["merchant_estandarizado"],
                        categoria=cached["categoria"],
                        confidence=cached["confidence"],
                        explicacion_corta=cached["explicacion_corta"],
                        from_cache=True,
                    )
                    cached_map[tx.id_transaccion] = standardized
                    cached_count += 1
                else:
                    uncached_transactions.append(tx)
            except CacheUnavailableError:
                logger.warning("cache_unavailable_fallback", tx_id=tx.id_transaccion)
                uncached_transactions.append(tx)

        logger.info(
            "cache_check_complete",
            cached=cached_count,
            uncached=len(uncached_transactions),
        )

        batches = [
            uncached_transactions[i:i + self._batch_size]
            for i in range(0, len(uncached_transactions), self._batch_size)
        ]

        api_results: dict[str, StandardizedTransaction] = {}
        api_failed: list[str] = []

        async def process_batch(batch: list[RawTransaction]) -> None:
            tasks = [self._process_single(tx) for tx in batch]
            batch_results = await asyncio.gather(*tasks, return_exceptions=True)
            for tx, result in zip(batch, batch_results):
                if isinstance(result, Exception):
                    logger.error(
                        "transaction_failed",
                        tx_id=tx.id_transaccion,
                        error=str(result),
                    )
                    api_failed.append(tx.id_transaccion)
                else:
                    api_results[tx.id_transaccion] = result

        for batch in batches:
            await process_batch(batch)

        for tx in raw_transactions:
            if tx.id_transaccion in cached_map:
                results.append(cached_map[tx.id_transaccion])
            elif tx.id_transaccion in api_results:
                results.append(api_results[tx.id_transaccion])
            else:
                failed_ids.append(tx.id_transaccion)

        if results:
            await self._repo.save_standardized(results, output_path)

        batch_result = BatchResult(
            total=total,
            processed=len(results),
            cached=cached_count,
            failed=len(failed_ids),
            results=results,
            failed_ids=failed_ids,
        )

        logger.info(
            "standardize_batch_complete",
            total=total,
            processed=batch_result.processed,
            cached=cached_count,
            failed=batch_result.failed,
        )
        return batch_result

    async def _process_single(self, tx: RawTransaction) -> StandardizedTransaction:
        async with self._semaphore:
            messages = [
                {"role": "system", "content": STANDARDIZATION_SYSTEM_PROMPT},
                {"role": "user", "content": build_standardization_user_message(tx)},
            ]

            raw_result = await self._llm.complete_json(messages, STANDARDIZATION_SCHEMA)
            validated = self._validate_and_normalize(raw_result, tx)

            cache_key = self._cache_key(tx)
            cache_payload = {
                "merchant_estandarizado": validated.merchant_estandarizado,
                "categoria": validated.categoria,
                "confidence": validated.confidence,
                "explicacion_corta": validated.explicacion_corta,
            }
            try:
                await self._cache.set(cache_key, cache_payload)
            except CacheUnavailableError:
                logger.warning("cache_set_failed", tx_id=tx.id_transaccion)

            return validated

    @staticmethod
    def _validate_and_normalize(
        raw: dict,
        tx: RawTransaction,
    ) -> StandardizedTransaction:
        merchant = str(raw.get("merchant_estandarizado", "")).strip()
        if not merchant:
            raise LLMValidationError(
                "merchant_estandarizado is empty",
                context={"tx_id": tx.id_transaccion},
            )

        categoria = str(raw.get("categoria", "")).strip()
        if categoria not in VALID_CATEGORIES:
            logger.warning(
                "invalid_category_fallback",
                received=categoria,
                tx_id=tx.id_transaccion,
            )
            categoria = "Otros"

        try:
            confidence = float(raw.get("confidence", 0.0))
            confidence = max(0.0, min(1.0, confidence))
        except (TypeError, ValueError):
            confidence = 0.0

        explicacion = str(raw.get("explicacion_corta", "")).strip()[:500]

        return StandardizedTransaction(
            id_transaccion=tx.id_transaccion,
            descripcion_original=tx.descripcion_original,
            monto=tx.monto,
            canal=tx.canal,
            pais=tx.pais,
            fecha=tx.fecha,
            merchant_estandarizado=merchant,
            categoria=categoria,
            confidence=confidence,
            explicacion_corta=explicacion,
            from_cache=False,
        )
