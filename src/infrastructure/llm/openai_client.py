import json
import structlog
from openai import AsyncOpenAI, RateLimitError, APITimeoutError, APIConnectionError, APIStatusError
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    before_sleep_log,
)
import logging

from src.domain.models.analysis import LLMToolResponse, ToolCall
from src.domain.errors import LLMError, LLMRateLimitError, LLMTimeoutError, LLMValidationError
from src.infrastructure.config import Settings

logger = structlog.get_logger(__name__)


class OpenAILLMClient:
    def __init__(self, settings: Settings) -> None:
        self._client = AsyncOpenAI(
            api_key=settings.openai_api_key,
            timeout=settings.openai_timeout_seconds,
            max_retries=0,
        )
        self._standardization_model = settings.openai_standardization_model
        self._conversation_model = settings.openai_conversation_model
        self._max_retries = settings.openai_max_retries

    def _make_retry_decorator(self):
        return retry(
            stop=stop_after_attempt(self._max_retries),
            wait=wait_exponential(multiplier=1, min=2, max=30),
            retry=retry_if_exception_type((RateLimitError, APIConnectionError)),
            before_sleep=before_sleep_log(logging.getLogger(__name__), logging.WARNING),
            reraise=True,
        )

    async def complete_json(self, messages: list[dict], response_schema: dict) -> dict:
        @self._make_retry_decorator()
        async def _call() -> dict:
            try:
                response = await self._client.chat.completions.create(
                    model=self._standardization_model,
                    messages=messages,
                    response_format={"type": "json_object"},
                    temperature=0.1,
                )
                raw = response.choices[0].message.content
                if not raw:
                    raise LLMValidationError("LLM returned empty content")
                parsed = json.loads(raw)
                self._validate_json_schema(parsed, response_schema)
                return parsed
            except json.JSONDecodeError as exc:
                raise LLMValidationError(
                    f"LLM returned invalid JSON: {exc}",
                    context={"raw_response": raw if "raw" in dir() else ""},
                )
            except RateLimitError as exc:
                logger.warning("openai_rate_limit", error=str(exc))
                raise LLMRateLimitError(f"Rate limit exceeded: {exc}")
            except APITimeoutError as exc:
                raise LLMTimeoutError(f"Request timed out: {exc}")
            except APIStatusError as exc:
                raise LLMError(
                    f"OpenAI API error {exc.status_code}: {exc.message}",
                    context={"status_code": exc.status_code},
                )
            except APIConnectionError as exc:
                raise LLMError(f"Connection error: {exc}")

        return await _call()

    async def complete_with_tools(
        self,
        messages: list[dict],
        tools: list[dict],
    ) -> LLMToolResponse:
        @self._make_retry_decorator()
        async def _call() -> LLMToolResponse:
            try:
                response = await self._client.chat.completions.create(
                    model=self._conversation_model,
                    messages=messages,
                    tools=tools,
                    tool_choice="auto",
                    temperature=0.0,
                )
                choice = response.choices[0]
                message = choice.message

                tool_calls = []
                if message.tool_calls:
                    for tc in message.tool_calls:
                        try:
                            args = json.loads(tc.function.arguments)
                        except json.JSONDecodeError:
                            args = {}
                        tool_calls.append(
                            ToolCall(
                                tool_id=tc.id,
                                tool_name=tc.function.name,
                                arguments=args,
                            )
                        )

                return LLMToolResponse(
                    content=message.content,
                    tool_calls=tool_calls,
                )
            except RateLimitError as exc:
                logger.warning("openai_rate_limit_tools", error=str(exc))
                raise LLMRateLimitError(f"Rate limit exceeded: {exc}")
            except APITimeoutError as exc:
                raise LLMTimeoutError(f"Request timed out: {exc}")
            except APIStatusError as exc:
                raise LLMError(
                    f"OpenAI API error {exc.status_code}: {exc.message}",
                    context={"status_code": exc.status_code},
                )
            except APIConnectionError as exc:
                raise LLMError(f"Connection error: {exc}")

        return await _call()

    async def complete(self, messages: list[dict]) -> str:
        @self._make_retry_decorator()
        async def _call() -> str:
            try:
                response = await self._client.chat.completions.create(
                    model=self._conversation_model,
                    messages=messages,
                    temperature=0.2,
                )
                content = response.choices[0].message.content
                if not content:
                    raise LLMValidationError("LLM returned empty content")
                return content
            except RateLimitError as exc:
                logger.warning("openai_rate_limit_complete", error=str(exc))
                raise LLMRateLimitError(f"Rate limit exceeded: {exc}")
            except APITimeoutError as exc:
                raise LLMTimeoutError(f"Request timed out: {exc}")
            except APIStatusError as exc:
                raise LLMError(
                    f"OpenAI API error {exc.status_code}: {exc.message}",
                    context={"status_code": exc.status_code},
                )
            except APIConnectionError as exc:
                raise LLMError(f"Connection error: {exc}")

        return await _call()

    async def health_check(self) -> bool:
        try:
            await self._client.models.list()
            return True
        except Exception as exc:
            logger.error("openai_health_check_failed", error=str(exc))
            return False

    @staticmethod
    def _validate_json_schema(data: dict, schema: dict) -> None:
        required_fields = schema.get("required", [])
        missing = [f for f in required_fields if f not in data]
        if missing:
            raise LLMValidationError(
                f"LLM response missing required fields: {missing}",
                context={"missing_fields": missing, "received_keys": list(data.keys())},
            )
