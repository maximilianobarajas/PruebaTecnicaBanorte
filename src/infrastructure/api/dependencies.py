from functools import lru_cache
from typing import Annotated
from fastapi import Depends

from src.infrastructure.config import Settings, get_settings
from src.infrastructure.llm.openai_client import OpenAILLMClient
from src.infrastructure.persistence.redis_cache_store import RedisCacheStore
from src.infrastructure.persistence.redis_session_repo import RedisSessionRepository
from src.infrastructure.persistence.csv_transaction_repo import CSVTransactionRepository
from src.infrastructure.dataset.pandas_query_engine import PandasQueryEngine
from src.application.standardization.standardize_batch import StandardizeBatchUseCase
from src.application.standardization.quality_assessor import AssessQualityUseCase
from src.application.conversation.session_manager import SessionMemoryUseCase
from src.application.conversation.conversational_agent import ConversationalQueryUseCase

_llm_client: OpenAILLMClient | None = None
_cache_store: RedisCacheStore | None = None
_session_repo: RedisSessionRepository | None = None
_csv_repo: CSVTransactionRepository | None = None
_query_engine: PandasQueryEngine | None = None


def init_dependencies(settings: Settings) -> None:
    global _llm_client, _cache_store, _session_repo, _csv_repo, _query_engine
    _llm_client = OpenAILLMClient(settings)
    _cache_store = RedisCacheStore(settings)
    _session_repo = RedisSessionRepository(settings)
    _csv_repo = CSVTransactionRepository()
    _query_engine = PandasQueryEngine()


async def shutdown_dependencies() -> None:
    if _cache_store:
        await _cache_store.close()
    if _session_repo:
        await _session_repo.close()


def get_llm() -> OpenAILLMClient:
    assert _llm_client is not None, "Dependencies not initialized"
    return _llm_client


def get_cache() -> RedisCacheStore:
    assert _cache_store is not None, "Dependencies not initialized"
    return _cache_store


def get_session_repo() -> RedisSessionRepository:
    assert _session_repo is not None, "Dependencies not initialized"
    return _session_repo


def get_csv_repo() -> CSVTransactionRepository:
    assert _csv_repo is not None, "Dependencies not initialized"
    return _csv_repo


def get_query_engine() -> PandasQueryEngine:
    assert _query_engine is not None, "Dependencies not initialized"
    return _query_engine


def get_standardize_use_case(
    settings: Annotated[Settings, Depends(get_settings)],
    llm: Annotated[OpenAILLMClient, Depends(get_llm)],
    cache: Annotated[RedisCacheStore, Depends(get_cache)],
    repo: Annotated[CSVTransactionRepository, Depends(get_csv_repo)],
) -> StandardizeBatchUseCase:
    return StandardizeBatchUseCase(
        llm=llm,
        cache=cache,
        repo=repo,
        batch_size=settings.batch_size,
        concurrency=settings.batch_concurrency,
    )


def get_quality_use_case(
    llm: Annotated[OpenAILLMClient, Depends(get_llm)],
    repo: Annotated[CSVTransactionRepository, Depends(get_csv_repo)],
) -> AssessQualityUseCase:
    return AssessQualityUseCase(llm=llm, repo=repo)


def get_session_manager(
    session_repo: Annotated[RedisSessionRepository, Depends(get_session_repo)],
) -> SessionMemoryUseCase:
    return SessionMemoryUseCase(session_repo=session_repo)


def get_conversational_use_case(
    llm: Annotated[OpenAILLMClient, Depends(get_llm)],
    query_engine: Annotated[PandasQueryEngine, Depends(get_query_engine)],
    session_manager: Annotated[SessionMemoryUseCase, Depends(get_session_manager)],
) -> ConversationalQueryUseCase:
    return ConversationalQueryUseCase(
        llm=llm,
        query_engine=query_engine,
        session_manager=session_manager,
    )
