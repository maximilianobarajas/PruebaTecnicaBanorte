from typing import Annotated
from fastapi import APIRouter, Depends, HTTPException, status
import structlog

from src.infrastructure.api.schemas.conversation import (
    ChatRequest,
    ChatResponse,
    QueryExecutedSchema,
    DeleteSessionResponse,
    ReloadDatasetRequest,
    ReloadDatasetResponse,
)
from src.infrastructure.api.dependencies import (
    get_conversational_use_case,
    get_session_manager,
    get_query_engine,
)
from src.application.conversation.conversational_agent import ConversationalQueryUseCase
from src.application.conversation.session_manager import SessionMemoryUseCase
from src.infrastructure.dataset.pandas_query_engine import PandasQueryEngine
from src.domain.errors import (
    DatasetNotFoundError,
    DatasetToolError,
    DatasetColumnError,
    LLMError,
    CacheUnavailableError,
    SessionNotFoundError,
)

router = APIRouter(prefix="/chat", tags=["conversation"])
logger = structlog.get_logger(__name__)


@router.post("", response_model=ChatResponse, status_code=status.HTTP_200_OK)
async def chat(
    request: ChatRequest,
    use_case: Annotated[ConversationalQueryUseCase, Depends(get_conversational_use_case)],
    query_engine: Annotated[PandasQueryEngine, Depends(get_query_engine)],
) -> ChatResponse:
    if not query_engine.is_loaded():
        try:
            await query_engine.reload(request.dataset_path)
        except DatasetNotFoundError:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=(
                    f"Standardized dataset not found at '{request.dataset_path}'. "
                    "Run POST /api/v1/standardize first."
                ),
            )

    try:
        result = await use_case.execute(
            session_id=request.session_id,
            user_message=request.message,
        )
        return ChatResponse(
            session_id=result.session_id,
            answer=result.answer,
            queries_executed=[
                QueryExecutedSchema(
                    tool_name=q.tool_name,
                    parameters=q.parameters,
                    row_count=q.row_count,
                    columns=q.columns,
                    data=q.data,
                )
                for q in result.queries_executed
            ],
            is_out_of_scope=result.is_out_of_scope,
        )
    except DatasetToolError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=exc.message,
        )
    except DatasetColumnError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=exc.message,
        )
    except LLMError as exc:
        logger.error("chat_llm_error", error=exc.message)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"LLM error: {exc.message}",
        )
    except CacheUnavailableError as exc:
        logger.error("chat_cache_error", error=exc.message)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Session storage unavailable",
        )
    except Exception as exc:
        logger.exception("chat_unexpected_error", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unexpected error processing chat request",
        )


@router.delete("/{session_id}", response_model=DeleteSessionResponse)
async def delete_session(
    session_id: str,
    session_manager: Annotated[SessionMemoryUseCase, Depends(get_session_manager)],
) -> DeleteSessionResponse:
    try:
        deleted = await session_manager.delete(session_id)
        return DeleteSessionResponse(session_id=session_id, deleted=deleted)
    except CacheUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Session storage unavailable",
        )
    except Exception as exc:
        logger.exception("delete_session_error", session_id=session_id, error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete session",
        )


@router.post("/reload-dataset", response_model=ReloadDatasetResponse)
async def reload_dataset(
    request: ReloadDatasetRequest,
    query_engine: Annotated[PandasQueryEngine, Depends(get_query_engine)],
) -> ReloadDatasetResponse:
    try:
        rows = await query_engine.reload(request.path)
        return ReloadDatasetResponse(path=request.path, rows_loaded=rows)
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=exc.message)
    except Exception as exc:
        logger.exception("reload_dataset_error", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to reload dataset",
        )
