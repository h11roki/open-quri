"""Amazon Nova の回答から、利用者に見せない文を除く capability

Nova は考えている途中の文を <thinking> タグに入れて本文に書き、ツールを呼ぶ前に書いた回答を、
ツールの結果を受け取ったあとにもう一度書く。判断の理由は docs/adr/0001-add-bedrock-provider.md。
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


def _without_whitespace(text: str) -> str:
    return "".join(text.split())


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


class _RepetitionRemover:
    """分かれて届く本文を、前の応答の文か、それらをつないだ文と先頭から一致する間だけ止め、繰り返しなら除く

    前の応答と違う文字が届いたら、前の応答の全文に続く部分だけか、全文と一致していなければ
    止めていた文をすべて返す。
    """

    def __init__(self, previous_texts: tuple[str, ...]) -> None:
        self._previous = [
            _without_whitespace(text) for text in (*previous_texts, "".join(previous_texts)) if text
        ]
        self._pending = ""
        self._may_repeat = bool(self._previous)

    def feed(self, text: str) -> str:
        if not self._may_repeat:
            return text
        self._pending += text
        received = _without_whitespace(self._pending)
        if any(previous.startswith(received) for previous in self._previous):
            return ""
        self._may_repeat = False
        repeated_length = max(
            (len(previous) for previous in self._previous if received.startswith(previous)),
            default=0,
        )
        return self._pending_after(repeated_length)

    def _pending_after(self, character_count: int) -> str:
        """空白を数えずに character_count 文字を除いた残りを返す"""
        for index, character in enumerate(self._pending):
            if character_count == 0:
                return self._pending[index:]
            if not character.isspace():
                character_count -= 1
        return ""


class _AnswerTextFilter:
    def __init__(self, previous_texts: tuple[str, ...]) -> None:
        self._thinking = _ThinkingRemover()
        self._repetition = _RepetitionRemover(previous_texts)

    def feed(self, text: str) -> str:
        return self._repetition.feed(self._thinking.feed(text))

    def finish(self) -> str:
        return self._repetition.feed(self._thinking.finish())


class NovaAnswerFilter(AbstractCapability[Any]):
    """画面へのストリームと確定した回答の両方から、<thinking> と回答の繰り返しを除く

    確定した回答は、画面に出した文をつないだものにする。両者の長さがずれると、エンジンが
    回答の末尾を二重に出すため。ただし、文のない応答は空のまま返し、pydantic-ai にもう一度
    生成させる。前置きだけで回答が終わるのを防ぐため。
    """

    def __init__(self) -> None:
        self._previous_texts: tuple[str, ...] = ()
        self._shown_text = ""

    @override
    async def for_run(self, ctx: RunContext[Any]) -> "NovaAnswerFilter":
        return NovaAnswerFilter()

    @override
    async def wrap_run_event_stream(
        self,
        ctx: RunContext[Any],
        *,
        stream: AsyncIterable[AgentStreamEvent],
    ) -> AsyncIterable[AgentStreamEvent]:
        filters: dict[int, _AnswerTextFilter] = {}
        async for event in stream:
            match event:
                case PartStartEvent(part=TextPart() as part):
                    text_filter = filters[event.index] = _AnswerTextFilter(self._previous_texts)
                    yield dataclasses.replace(
                        event,
                        part=dataclasses.replace(part, content=text_filter.feed(part.content)),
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
        previous_texts = self._previous_texts
        parts = []
        for part in response.parts:
            if not isinstance(part, TextPart):
                parts.append(part)
                continue
            text_filter = _AnswerTextFilter(previous_texts)
            self._shown_text += text_filter.feed(part.content) + text_filter.finish()
            thinking = _ThinkingRemover()
            text = thinking.feed(part.content) + thinking.finish()
            if text.strip():
                self._previous_texts += (text,)
                parts.append(dataclasses.replace(part, content=text))
        if not response.tool_calls and self._previous_texts != previous_texts:
            parts = [part for part in parts if not isinstance(part, TextPart)]
            parts.append(TextPart(content=self._shown_text))
        return dataclasses.replace(response, parts=parts)
