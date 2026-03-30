import structlog
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from src.infrastructure.config import get_settings
from src.infrastructure.api.dependencies import (
    init_dependencies,
    shutdown_dependencies,
    get_llm,
    get_cache,
    get_query_engine,
)
from src.infrastructure.api.routers.standardization import router as standardization_router
from src.infrastructure.api.routers.conversation import router as conversation_router
from src.infrastructure.api.middleware.request_id import RequestIDMiddleware
from src.domain.errors import DomainError


def configure_logging(log_level: str) -> None:
    logging.basicConfig(
        format="%(message)s",
        level=getattr(logging, log_level, logging.INFO),
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.stdlib.add_log_level,
            structlog.processors.StackInfoRenderer(),
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, log_level, logging.INFO)
        ),
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level)
    logger = structlog.get_logger(__name__)

    logger.info("app_starting", env=settings.app_env)
    init_dependencies(settings)

    query_engine = get_query_engine()
    from pathlib import Path
    if Path(settings.dataset_output_path).exists():
        try:
            rows = await query_engine.reload(settings.dataset_output_path)
            logger.info("dataset_preloaded", rows=rows, path=settings.dataset_output_path)
        except Exception as exc:
            logger.warning("dataset_preload_failed", error=str(exc))

    logger.info("app_started")
    yield

    logger.info("app_shutting_down")
    await shutdown_dependencies()
    logger.info("app_stopped")


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title="PT BanFinal - GenAI Transaction Processor",
        version="1.0.0",
        description="Transaction standardization and conversational analytics API",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    app.add_middleware(RequestIDMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(standardization_router, prefix="/api/v1")
    app.include_router(conversation_router, prefix="/api/v1")

    @app.get("/health", tags=["health"])
    async def health_check():
        llm = get_llm()
        cache = get_cache()
        engine = get_query_engine()

        redis_ok = await cache.health_check()
        openai_ok = await llm.health_check()

        status = "healthy" if (redis_ok and openai_ok) else "degraded"
        return {
            "status": status,
            "services": {
                "openai": "ok" if openai_ok else "unavailable",
                "redis": "ok" if redis_ok else "unavailable",
                "dataset": "loaded" if engine.is_loaded() else "not_loaded",
            },
        }

    @app.exception_handler(DomainError)
    async def domain_error_handler(request: Request, exc: DomainError) -> JSONResponse:
        structlog.get_logger(__name__).warning(
            "unhandled_domain_error",
            error=exc.message,
            context=exc.context,
        )
        return JSONResponse(
            status_code=422,
            content={"detail": exc.message, "context": exc.context},
        )

    @app.exception_handler(Exception)
    async def generic_error_handler(request: Request, exc: Exception) -> JSONResponse:
        structlog.get_logger(__name__).exception("unhandled_exception", error=str(exc))
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error"},
        )

    return app


app = create_app()
