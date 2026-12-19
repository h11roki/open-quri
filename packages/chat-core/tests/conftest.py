"""chat-core テスト用の共通ヘルパー"""

import json
from collections.abc import AsyncIterator, Sequence

from pydantic_ai.messages import ModelMessage, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel

from quri_chat_core.infrastructure.pydantic_ai_engine import _ANSWER_BASIS_TOOL_NAME


def make_scripted_chat_model(
    *,
    search_tool_name: str,
    answer_type: str,
    used_source_refs: Sequence[str],
    result_text: str,
) -> FunctionModel:
    """検索、回答根拠申告、最終回答の順に返す FunctionModel を作る。"""

    async def stream_fn(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        returned_tools = [
            part.tool_name
            for message in messages
            for part in getattr(message, "parts", [])
            if isinstance(part, ToolReturnPart)
        ]
        function_tool_names = {tool.name for tool in info.function_tools}

        if search_tool_name in function_tool_names and search_tool_name not in returned_tools:
            yield {
                0: DeltaToolCall(
                    name=search_tool_name,
                    json_args=json.dumps({"query": "ニューラルネットワーク"}),
                    tool_call_id=f"call_{search_tool_name}",
                )
            }
            return

        if (
            _ANSWER_BASIS_TOOL_NAME in function_tool_names
            and _ANSWER_BASIS_TOOL_NAME not in returned_tools
        ):
            yield {
                0: DeltaToolCall(
                    name=_ANSWER_BASIS_TOOL_NAME,
                    json_args=json.dumps(
                        {
                            "answer_type": answer_type,
                            "used_source_refs": list(used_source_refs),
                        }
                    ),
                    tool_call_id=f"call_{_ANSWER_BASIS_TOOL_NAME}",
                )
            }
            return

        yield result_text

    return FunctionModel(stream_function=stream_fn)
