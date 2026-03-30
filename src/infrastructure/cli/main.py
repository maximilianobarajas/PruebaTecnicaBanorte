import asyncio
import sys
import uuid
from pathlib import Path
import typer
import structlog

app = typer.Typer(name="banfinal", help="PT BanFinal - GenAI Transaction Processor CLI")
logger = structlog.get_logger(__name__)


def _get_settings():
    from src.infrastructure.config import get_settings
    return get_settings()


def _build_deps(settings):
    from src.infrastructure.llm.openai_client import OpenAILLMClient
    from src.infrastructure.persistence.redis_cache_store import RedisCacheStore
    from src.infrastructure.persistence.redis_session_repo import RedisSessionRepository
    from src.infrastructure.persistence.csv_transaction_repo import CSVTransactionRepository
    from src.infrastructure.dataset.pandas_query_engine import PandasQueryEngine

    return {
        "llm": OpenAILLMClient(settings),
        "cache": RedisCacheStore(settings),
        "session_repo": RedisSessionRepository(settings),
        "csv_repo": CSVTransactionRepository(),
        "query_engine": PandasQueryEngine(),
    }


@app.command()
def standardize(
    input_path: str = typer.Option(None, help="Path to input CSV"),
    output_path: str = typer.Option(None, help="Path to output CSV"),
    batch_size: int = typer.Option(None, help="Batch size for LLM calls"),
    concurrency: int = typer.Option(None, help="Max concurrent LLM calls"),
):
    from src.application.standardization.standardize_batch import StandardizeBatchUseCase

    settings = _get_settings()
    input_path = input_path or settings.dataset_input_path
    output_path = output_path or settings.dataset_output_path
    batch_size = batch_size or settings.batch_size
    concurrency = concurrency or settings.batch_concurrency

    deps = _build_deps(settings)
    use_case = StandardizeBatchUseCase(
        llm=deps["llm"],
        cache=deps["cache"],
        repo=deps["csv_repo"],
        batch_size=batch_size,
        concurrency=concurrency,
    )

    async def run():
        typer.echo(f"Starting standardization: {input_path} -> {output_path}")
        result = await use_case.execute(input_path, output_path)
        typer.echo(
            f"Complete. Total: {result.total} | Processed: {result.processed} | "
            f"Cached: {result.cached} | Failed: {result.failed}"
        )
        if result.failed_ids:
            typer.echo(f"Failed IDs: {', '.join(result.failed_ids)}")
        typer.echo(f"Output saved to: {output_path}")

    try:
        asyncio.run(run())
    except Exception as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1)


@app.command()
def quality(
    output_path: str = typer.Option(None, help="Path to standardized CSV"),
    sample_size: int = typer.Option(30, help="Number of records to sample"),
):
    from src.application.standardization.quality_assessor import AssessQualityUseCase

    settings = _get_settings()
    output_path = output_path or settings.dataset_output_path
    deps = _build_deps(settings)
    use_case = AssessQualityUseCase(llm=deps["llm"], repo=deps["csv_repo"])

    async def run():
        typer.echo(f"Assessing quality on {output_path} (sample={sample_size})")
        report = await use_case.execute(output_path, sample_size)
        data = report.to_dict()
        typer.echo(f"Sample size: {data['sample_size']}")
        typer.echo(f"Avg confidence: {data['avg_confidence']:.4f}")
        typer.echo(f"Avg LLM quality score: {data['avg_llm_quality_score']:.4f}")
        typer.echo(f"Low confidence (< {data['low_confidence_threshold']}): {data['low_confidence_count']} ({data['pct_low_confidence']}%)")
        typer.echo(f"Category distribution: {data['category_distribution']}")
        p = data["confidence_percentiles"]
        typer.echo(f"Confidence percentiles: p25={p['p25']} p50={p['p50']} p75={p['p75']}")

    try:
        asyncio.run(run())
    except Exception as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1)


@app.command()
def chat(
    dataset_path: str = typer.Option(None, help="Path to standardized CSV"),
    session_id: str = typer.Option(None, help="Resume a session by ID"),
):
    from src.application.conversation.conversational_agent import ConversationalQueryUseCase
    from src.application.conversation.session_manager import SessionMemoryUseCase

    settings = _get_settings()
    dataset_path = dataset_path or settings.dataset_output_path
    deps = _build_deps(settings)

    session_manager = SessionMemoryUseCase(session_repo=deps["session_repo"])
    use_case = ConversationalQueryUseCase(
        llm=deps["llm"],
        query_engine=deps["query_engine"],
        session_manager=session_manager,
    )

    async def run():
        rows = await deps["query_engine"].reload(dataset_path)
        typer.echo(f"Loaded {rows} transactions from {dataset_path}")

        current_session_id = session_id
        typer.echo("Type your question (Ctrl+C or 'exit' to quit)")
        typer.echo("-" * 60)

        while True:
            try:
                user_input = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                typer.echo("\nGoodbye.")
                break

            if user_input.lower() in ("exit", "quit", "q"):
                typer.echo("Goodbye.")
                break

            if not user_input:
                continue

            try:
                result = await use_case.execute(current_session_id, user_input)
                current_session_id = result.session_id

                if result.is_out_of_scope:
                    typer.echo(f"[Out of scope] {result.answer}")
                else:
                    typer.echo(f"\n{result.answer}")

                if result.queries_executed:
                    for q in result.queries_executed:
                        typer.echo(
                            f"  [Query: {q.tool_name}({q.parameters}) -> {q.row_count} rows]"
                        )

                typer.echo(f"  [Session: {current_session_id}]")
                typer.echo()

            except Exception as exc:
                typer.echo(f"Error: {exc}", err=True)

    try:
        asyncio.run(run())
    except Exception as exc:
        typer.echo(f"Fatal error: {exc}", err=True)
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
