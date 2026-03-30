from typing import Annotated
from fastapi import APIRouter, Depends, HTTPException, status
import structlog

from src.infrastructure.api.schemas.standardization import (
    StandardizeRequest,
    StandardizeResponse,
    QualityRequest,
    QualityResponse,
    ConfidencePercentiles,
)
from src.infrastructure.api.dependencies import (
    get_standardize_use_case,
    get_quality_use_case,
    get_query_engine,
)
from src.application.standardization.standardize_batch import StandardizeBatchUseCase
from src.application.standardization.quality_assessor import AssessQualityUseCase
from src.infrastructure.dataset.pandas_query_engine import PandasQueryEngine
from src.domain.errors import (
    DatasetNotFoundError,
    RepositoryError,
    LLMError,
    CacheUnavailableError,
)

router = APIRouter(prefix="/standardize", tags=["standardization"])
logger = structlog.get_logger(__name__)


@router.post("", response_model=StandardizeResponse, status_code=status.HTTP_200_OK)
async def run_standardization(
    request: StandardizeRequest,
    use_case: Annotated[StandardizeBatchUseCase, Depends(get_standardize_use_case)],
    query_engine: Annotated[PandasQueryEngine, Depends(get_query_engine)],
) -> StandardizeResponse:
    try:
        result = await use_case.execute(
            input_path=request.input_path,
            output_path=request.output_path,
        )
        if result.processed > 0:
            await query_engine.reload(request.output_path)
        return StandardizeResponse(
            total=result.total,
            processed=result.processed,
            cached=result.cached,
            failed=result.failed,
            failed_ids=result.failed_ids,
            output_path=request.output_path,
        )
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=exc.message)
    except RepositoryError as exc:
        logger.error("standardize_repo_error", error=exc.message)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=exc.message,
        )
    except LLMError as exc:
        logger.error("standardize_llm_error", error=exc.message)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"LLM error: {exc.message}",
        )
    except Exception as exc:
        logger.exception("standardize_unexpected_error", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unexpected error during standardization",
        )


@router.post("/quality", response_model=QualityResponse, status_code=status.HTTP_200_OK)
async def assess_quality(
    request: QualityRequest,
    use_case: Annotated[AssessQualityUseCase, Depends(get_quality_use_case)],
) -> QualityResponse:
    try:
        report = await use_case.execute(
            output_path=request.output_path,
            sample_size=request.sample_size,
        )
        data = report.to_dict()
        return QualityResponse(
            sample_size=data["sample_size"],
            avg_confidence=data["avg_confidence"],
            low_confidence_count=data["low_confidence_count"],
            low_confidence_threshold=data["low_confidence_threshold"],
            pct_low_confidence=data["pct_low_confidence"],
            category_distribution=data["category_distribution"],
            confidence_percentiles=ConfidencePercentiles(
                **data["confidence_percentiles"]
            ),
            avg_llm_quality_score=data["avg_llm_quality_score"],
        )
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=exc.message)
    except LLMError as exc:
        logger.error("quality_llm_error", error=exc.message)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"LLM error: {exc.message}",
        )
    except Exception as exc:
        logger.exception("quality_unexpected_error", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unexpected error during quality assessment",
        )
