"""会話の最初の質問を、モデルに送る前に検索する capability

判断の理由は docs/adr/0005-search-question-first.md。
"""

from typing import Any, override

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import SkipModelRequest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models import ModelRequestContext


class SearchQuestionFirst(AbstractCapability[Any]):
    """最初の質問では、1 回目の要求をモデルに送らず、質問文のまま検索する応答に差し替える"""

    def __init__(self, *, tool_name: str):
        """
        Args:
            tool_name: 検索のツールの名前。検索語を query で受け取るもの
        """
        self._tool_name = tool_name

    @override
    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if len(ctx.messages) == 1:
            raise SkipModelRequest(
                ModelResponse(parts=[ToolCallPart(self._tool_name, {"query": ctx.prompt})])
            )
        return request_context
