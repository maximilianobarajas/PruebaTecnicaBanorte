import asyncio
import random
import structlog

from src.domain.models.analysis import QualityReport
from src.domain.models.transaction import StandardizedTransaction
from src.domain.ports.llm_port import LLMPort
from src.domain.ports.transaction_repo_port import TransactionRepositoryPort
from src.domain.errors import DatasetNotFoundError
from src.infrastructure.llm.prompt_builder import (
    QUALITY_EVALUATOR_SYSTEM_PROMPT,
    build_quality_user_message,
)

logger = structlog.get_logger(__name__)

QUALITY_SCHEMA = {"required": ["quality_score", "issues"]}


class AssessQualityUseCase:
    def __init__(
        self,
        llm: LLMPort,
        repo: TransactionRepositoryPort,
        concurrency: int = 3,
    ) -> None:
        self._llm = llm
        self._repo = repo
        self._semaphore = asyncio.Semaphore(concurrency)

    async def execute(self, output_path: str, sample_size: int = 30) -> QualityReport:
        transactions = await self._repo.load_standardized(output_path)
        if not transactions:
            raise DatasetNotFoundError(
                "No standardized transactions found. Run standardization first."
            )

        actual_sample_size = min(sample_size, len(transactions))
        sample = random.sample(transactions, actual_sample_size)

        confidences = [tx.confidence for tx in sample]
        avg_confidence = sum(confidences) / len(confidences)
        low_conf_threshold = 0.7
        low_confidence_count = sum(1 for c in confidences if c < low_conf_threshold)

        categories = [tx.categoria for tx in sample]
        category_distribution: dict[str, int] = {}
        for cat in categories:
            category_distribution[cat] = category_distribution.get(cat, 0) + 1

        sorted_conf = sorted(confidences)
        n = len(sorted_conf)
        p25 = sorted_conf[int(n * 0.25)]
        p50 = sorted_conf[int(n * 0.50)]
        p75 = sorted_conf[int(n * 0.75)]

        llm_scores = await self._evaluate_sample_quality(sample[:min(10, actual_sample_size)])

        avg_llm_score = sum(llm_scores) / len(llm_scores) if llm_scores else 0.0

        return QualityReport(
            sample_size=actual_sample_size,
            avg_confidence=avg_confidence,
            low_confidence_count=low_confidence_count,
            low_confidence_threshold=low_conf_threshold,
            category_distribution=category_distribution,
            confidence_p25=p25,
            confidence_p50=p50,
            confidence_p75=p75,
            llm_quality_scores=llm_scores,
            avg_llm_quality_score=avg_llm_score,
        )

    async def _evaluate_sample_quality(
        self,
        sample: list[StandardizedTransaction],
    ) -> list[float]:
        tasks = [self._evaluate_single(tx) for tx in sample]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        scores = []
        for tx, result in zip(sample, results):
            if isinstance(result, Exception):
                logger.warning(
                    "quality_eval_failed",
                    tx_id=tx.id_transaccion,
                    error=str(result),
                )
            else:
                scores.append(result)
        return scores

    async def _evaluate_single(self, tx: StandardizedTransaction) -> float:
        async with self._semaphore:
            messages = [
                {"role": "system", "content": QUALITY_EVALUATOR_SYSTEM_PROMPT},
                {"role": "user", "content": build_quality_user_message(tx.to_dict())},
            ]
            raw = await self._llm.complete_json(messages, QUALITY_SCHEMA)
            score = float(raw.get("quality_score", 0.0))
            return max(0.0, min(1.0, score))
