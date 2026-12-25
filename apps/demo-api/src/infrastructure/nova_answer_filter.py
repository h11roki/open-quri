"""Amazon Nova の回答から、利用者に見せない文を除く capability

Nova は考えている途中の文を <thinking> タグに入れて本文に書く。
判断の理由は docs/adr/0001-add-bedrock-provider.md。
"""

import dataclasses
from collections.abc import AsyncIterable
from typing import Any, override

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import (
    AgentStreamEvent,
    ModelResponse,
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
)
from pydantic_ai.models import ModelRequestContext

_OPEN_TAG = "<thinking>"
_CLOSE_TAG = "</thinking>"


def _length_of_partial_tag_at_end(text: str) -> int:
    return next(
        (
            length
            for length in range(min(len(_OPEN_TAG) - 1, len(text)), 0, -1)
            if _OPEN_TAG.startswith(text[-length:])
        ),
        0,
    )


class _ThinkingRemover:
    """分かれて届く本文から、<thinking> から </thinking> までと、その直後の空白を除く"""

    def __init__(self) -> None:
        self._pending = ""
        self._just_removed = False

    def feed(self, text: str) -> str:
        self._pending += text
        output: list[str] = []
        while True:
            if self._just_removed:
                self._pending = self._pending.lstrip()
                self._just_removed = not self._pending
            start = self._pending.find(_OPEN_TAG)
            if start == -1:
                output.append(
                    self._take(len(self._pending) - _length_of_partial_tag_at_end(self._pending))
                )
                break
            output.append(self._take(start))
            end = self._pending.find(_CLOSE_TAG)
            if end == -1:
                break
            self._take(end + len(_CLOSE_TAG))
            self._just_removed = True
        return "".join(output)

    def finish(self) -> str:
        """閉じられなかったタグから後ろは、回答かもしれないので消さずに返す"""
        return self._take(len(self._pending))

    def _take(self, length: int) -> str:
        taken, self._pending = self._pending[:length], self._pending[length:]
        return taken


class NovaAnswerFilter(AbstractCapability[Any]):
    """画面へのストリームと確定した回答の両方から、<thinking> を除く

    文のない応答は空のまま返し、pydantic-ai にもう一度生成させる。前置きだけで回答が終わるのを
    防ぐため。
    """

    @override
    async def wrap_run_event_stream(
        self,
        ctx: RunContext[Any],
        *,
        stream: AsyncIterable[AgentStreamEvent],
    ) -> AsyncIterable[AgentStreamEvent]:
        filters: dict[int, _ThinkingRemover] = {}
        async for event in stream:
            match event:
                case PartStartEvent(part=TextPart() as part):
                    thinking = filters[event.index] = _ThinkingRemover()
                    yield dataclasses.replace(
                        event,
                        part=dataclasses.replace(part, content=thinking.feed(part.content)),
                    )
                case PartDeltaEvent(delta=TextPartDelta() as delta):
                    content = filters[event.index].feed(delta.content_delta)
                    yield dataclasses.replace(
                        event, delta=dataclasses.replace(delta, content_delta=content)
                    )
                case PartEndEvent(part=TextPart()):
                    yield PartDeltaEvent(
                        index=event.index,
                        delta=TextPartDelta(content_delta=filters[event.index].finish()),
                    )
                    yield event
                case _:
                    yield event

    @override
    async def after_model_request(
        self,
        ctx: RunContext[Any],
        *,
        request_context: ModelRequestContext,
        response: ModelResponse,
    ) -> ModelResponse:
        parts = []
        for part in response.parts:
            if not isinstance(part, TextPart):
                parts.append(part)
                continue
            thinking = _ThinkingRemover()
            text = thinking.feed(part.content) + thinking.finish()
            if text.strip():
                parts.append(dataclasses.replace(part, content=text))
        return dataclasses.replace(response, parts=parts)
