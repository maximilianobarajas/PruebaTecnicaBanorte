import json
import structlog

from src.domain.models.analysis import AnalysisResponse, QueryResult
from src.domain.models.conversation import ConversationMessage, MessageRole
from src.domain.ports.llm_port import LLMPort
from src.domain.ports.dataset_query_port import DatasetQueryPort
from src.domain.errors import DatasetToolError, DatasetColumnError, OutOfScopeError
from src.application.conversation.session_manager import SessionMemoryUseCase
from src.infrastructure.llm.prompt_builder import CONVERSATION_SYSTEM_PROMPT, DATASET_TOOLS

logger = structlog.get_logger(__name__)

OUT_OF_SCOPE_PREFIX = "OUT_OF_SCOPE:"
MAX_TOOL_ROUNDS = 3


class ConversationalQueryUseCase:
    def __init__(
        self,
        llm: LLMPort,
        query_engine: DatasetQueryPort,
        session_manager: SessionMemoryUseCase,
    ) -> None:
        self._llm = llm
        self._query_engine = query_engine
        self._session_manager = session_manager

    async def execute(self, session_id: str | None, user_message: str) -> AnalysisResponse:
        if not self._query_engine.is_loaded():
            raise DatasetToolError(
                "Dataset not loaded. Run standardization before using the chat.",
                context={"hint": "POST /api/v1/standardize first"},
            )

        session = await self._session_manager.get_or_create(session_id)
        actual_session_id = session.session_id

        user_msg = ConversationMessage(role=MessageRole.USER, content=user_message)
        session.add_message(user_msg)

        recent = session.get_recent_messages(max_turns=10)
        messages = self._build_messages(recent)

        queries_executed: list[QueryResult] = []
        tool_round = 0

        while tool_round < MAX_TOOL_ROUNDS:
            llm_response = await self._llm.complete_with_tools(messages, DATASET_TOOLS)
            tool_round += 1

            if not llm_response.has_tool_calls:
                final_answer = llm_response.content or ""

                if final_answer.strip().startswith(OUT_OF_SCOPE_PREFIX):
                    reason = final_answer.strip()[len(OUT_OF_SCOPE_PREFIX):].strip()
                    assistant_msg = ConversationMessage(
                        role=MessageRole.ASSISTANT,
                        content=final_answer,
                    )
                    session.add_message(assistant_msg)
                    await self._session_manager.save(session)
                    return AnalysisResponse(
                        session_id=actual_session_id,
                        answer=reason,
                        queries_executed=[],
                        is_out_of_scope=True,
                    )

                assistant_msg = ConversationMessage(
                    role=MessageRole.ASSISTANT,
                    content=final_answer,
                )
                session.add_message(assistant_msg)
                await self._session_manager.save(session)
                return AnalysisResponse(
                    session_id=actual_session_id,
                    answer=final_answer,
                    queries_executed=queries_executed,
                )

            tool_call_dicts = [
                {
                    "id": tc.tool_id,
                    "type": "function",
                    "function": {
                        "name": tc.tool_name,
                        "arguments": json.dumps(tc.arguments),
                    },
                }
                for tc in llm_response.tool_calls
            ]
            messages.append({
                "role": "assistant",
                "content": llm_response.content,
                "tool_calls": tool_call_dicts,
            })

            for tool_call in llm_response.tool_calls:
                tool_result_content = await self._execute_tool_safe(tool_call.tool_name, tool_call.arguments)

                if isinstance(tool_result_content, QueryResult):
                    queries_executed.append(tool_result_content)
                    tool_result_str = json.dumps({
                        "row_count": tool_result_content.row_count,
                        "columns": tool_result_content.columns,
                        "data": tool_result_content.data[:50],
                    })
                else:
                    tool_result_str = tool_result_content

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.tool_id,
                    "content": tool_result_str,
                })

        final_answer = await self._llm.complete(messages)

        assistant_msg = ConversationMessage(
            role=MessageRole.ASSISTANT,
            content=final_answer,
        )
        session.add_message(assistant_msg)
        await self._session_manager.save(session)

        return AnalysisResponse(
            session_id=actual_session_id,
            answer=final_answer,
            queries_executed=queries_executed,
        )

    async def _execute_tool_safe(
        self,
        tool_name: str,
        parameters: dict,
    ) -> QueryResult | str:
        try:
            result = await self._query_engine.execute_tool(tool_name, parameters)
            logger.info(
                "tool_executed",
                tool_name=tool_name,
                row_count=result.row_count,
            )
            return result
        except DatasetColumnError as exc:
            logger.warning("tool_column_error", tool=tool_name, error=exc.message)
            return f"Error: {exc.message}. Available columns: {exc.context.get('available', [])}"
        except DatasetToolError as exc:
            logger.warning("tool_execution_error", tool=tool_name, error=exc.message)
            return f"Error executing {tool_name}: {exc.message}"
        except Exception as exc:
            logger.error("tool_unexpected_error", tool=tool_name, error=str(exc))
            return f"Unexpected error in {tool_name}: {str(exc)}"

    @staticmethod
    def _build_messages(recent_messages: list[ConversationMessage]) -> list[dict]:
        messages = [{"role": "system", "content": CONVERSATION_SYSTEM_PROMPT}]
        for msg in recent_messages:
            if msg.role == MessageRole.TOOL:
                messages.append({
                    "role": "tool",
                    "tool_call_id": msg.tool_call_id or "",
                    "content": msg.content,
                })
            elif msg.tool_calls:
                messages.append({
                    "role": msg.role.value,
                    "content": msg.content,
                    "tool_calls": msg.tool_calls,
                })
            else:
                messages.append({
                    "role": msg.role.value,
                    "content": msg.content,
                })
        return messages
