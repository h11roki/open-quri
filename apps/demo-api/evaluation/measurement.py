"""質問 1 件の測定: 本番と同じ組み立てのチャットと検索を呼び、結果と時間を記録する"""

import json
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import AgentRunError
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings
from quri_chat_core.application.chat_stream_event import (
    StreamCompleted,
    TextDeltaEvent,
    ToolOutputAvailableEvent,
)
from quri_chat_core.domain.value_objects.message_id import MessageId
from quri_chat_core.domain.value_objects.scope import LectureScope
from quri_chat_core.domain.value_objects.sequence_id import SequenceId
from quri_chat_core.domain.value_objects.user_id import UserId
from quri_chat_core.retriever import Retriever

from evaluation.cases import EvalCase
from evaluation.run_store import (
    Answered,
    ChatSearch,
    CompletedDirectSearch,
    DeclaredBasis,
    DirectSearch,
    Failed,
    FailedDirectSearch,
    RetrieverName,
)
from src.application.chat import ChatInput, ChatUseCase
from src.infrastructure.embeddings import Embedder
from src.infrastructure.llm_provider import LlmProvider

_EVALUATION_USER = UserId(value="evaluation")
_SEARCH_TOOL_NAMES = frozenset({"keyword_search", "vector_search"})
_COMPLETED_SEARCH_PREFIXES = (
    "[block_id:",
    "（関連する教材が見つかりませんでした）",
    "（表示できる教材はありませんでした）",
)


class RequestCounter:
    """LLM への要求の回数。ツールを呼ぶたびに往復が増える"""

    def __init__(self) -> None:
        self._count = 0

    def add(self) -> None:
        self._count += 1

    def take(self) -> int:
        """前に取り出してからの回数を返し、0 に戻す"""
        count, self._count = self._count, 0
        return count


class _RequestCountingModel(WrapperModel):
    def __init__(self, wrapped: Model, counter: RequestCounter):
        super().__init__(wrapped)
        self._counter = counter

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        self._counter.add()
        return await super().request(messages, model_settings, model_request_parameters)

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncIterator[StreamedResponse]:
        self._counter.add()
        async with super().request_stream(
            messages, model_settings, model_request_parameters, run_context
        ) as response:
            yield response


class RequestCountingLlmProvider:
    """LlmProvider を包み、チャットのモデルへの要求を数える"""

    def __init__(self, wrapped: LlmProvider, counter: RequestCounter):
        self._wrapped = wrapped
        self._counter = counter

    def create_chat_model(self, model_name: str) -> Model:
        return _RequestCountingModel(self._wrapped.create_chat_model(model_name), self._counter)

    def create_embedder(self) -> Embedder:
        return self._wrapped.create_embedder()

    def create_chat_capabilities(self) -> Sequence[AbstractCapability[Any]]:
        return self._wrapped.create_chat_capabilities()


async def measure_chat(
    case: EvalCase, *, use_case: ChatUseCase, counter: RequestCounter, trace_file: Path
) -> Answered | Failed:
    """質問を 1 回送り、答え終えるまでを測る。

    最後の検索のあとに本文が無ければ、その直前に出た本文を回答とみなす（ADR 0002）。
    検索のツールは失敗を例外ではなく文で返すので、成功の形でない結果をすべて失敗に数える。
    モデルの失敗は利用者にも回答が出ないので、測定を続けて Failed として記録する。
    それ以外の例外は測定の環境の問題なので、そのまま伝える。
    """
    scope = LectureScope(**case.lecture.model_dump()) if case.lecture else None
    chat_input = ChatInput(
        user_sub=_EVALUATION_USER,
        thread_id=None,
        message=case.question,
        resolved_scope=await use_case.resolve_scope(scope),
    )
    counter.take()
    texts: list[str] = []
    first_text_s: float | None = None
    first_answer_text_s: float | None = None
    searched_since_text = False
    failed_search_count = 0
    started = time.perf_counter()
    try:
        async for event in use_case.execute(
            chat_input, assistant_message_id=MessageId(value=uuid4())
        ):
            elapsed_s = time.perf_counter() - started
            match event:
                case TextDeltaEvent(content=content):
                    texts.append(content)
                    if content.strip():
                        first_text_s = first_text_s or elapsed_s
                        if first_answer_text_s is None or searched_since_text:
                            first_answer_text_s = elapsed_s
                        searched_since_text = False
                case ToolOutputAvailableEvent(output=output):
                    searched_since_text = True
                    if not str(output.get("result")).startswith(_COMPLETED_SEARCH_PREFIXES):
                        failed_search_count += 1
                case StreamCompleted(sequence_id=sequence_id):
                    completed_s = elapsed_s
                    trace = _read_trace(trace_file, sequence_id)
    except AgentRunError as e:
        return Failed(
            reason=_describe(e),
            request_count=counter.take(),
            failed_search_count=failed_search_count,
        )

    request_count = counter.take()
    if first_text_s is None or first_answer_text_s is None:
        return Failed(
            reason="回答の本文が無い",
            request_count=request_count,
            failed_search_count=failed_search_count,
        )
    basis = trace["answer_basis"]
    return Answered(
        answer="".join(texts),
        first_text_s=first_text_s,
        first_answer_text_s=first_answer_text_s,
        completed_s=completed_s,
        request_count=request_count,
        input_tokens=trace["usage"]["input_tokens"],
        output_tokens=trace["usage"]["output_tokens"],
        searches=tuple(
            ChatSearch(
                tool_name=call["name"],
                block_ids=tuple(UUID(result["block_id"]) for result in call["results"]),
            )
            for call in trace["tool_calls"]
            if call["name"] in _SEARCH_TOOL_NAMES
        ),
        failed_search_count=failed_search_count,
        text_after_last_search=not searched_since_text,
        basis=DeclaredBasis(
            rejected_id_count=len(basis["rejected"]),
            cited_block_ids=tuple(UUID(citation["block_id"]) for citation in trace["citations"]),
        )
        if basis["declared"]
        else None,
    )


def _read_trace(trace_file: Path, sequence_id: SequenceId) -> dict[str, Any]:
    trace = json.loads(trace_file.read_text(encoding="utf-8").rstrip("\n").split("\n")[-1])
    if trace["sequence_id"] != str(sequence_id.value):
        raise RuntimeError(f"この質問のトレースがありません: {trace_file}")
    return trace


async def measure_retrieval(
    case: EvalCase, retrievers: Mapping[RetrieverName, Retriever]
) -> tuple[DirectSearch, ...]:
    """質問文をそのまま各検索に渡す。LLM の検索語の選び方に左右されない検索の質を見る。

    埋め込みの API の例外は提供元ごとに型が違う。1 回の失敗で、測り終えた回答まで捨てないよう、
    どの例外も失敗として記録し、件数を表に出す。
    """
    lecture = case.lecture
    searches: list[DirectSearch] = []
    for name, retriever in retrievers.items():
        try:
            blocks = await retriever.search(
                case.question,
                course_slug=lecture.course_slug if lecture else None,
                lecture_slug=lecture.lecture_slug if lecture else None,
            )
        except Exception as e:
            searches.append(FailedDirectSearch(retriever=name, reason=_describe(e)))
            continue
        searches.append(
            CompletedDirectSearch(
                retriever=name, block_ids=tuple(block.block_id for block in blocks)
            )
        )
    return tuple(searches)


def _describe(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"
