"""最初の質問を先に検索する capability（SearchQuestionFirst）のテスト

本物のチャットエンジンとベクトル検索のツールに、受け取ったメッセージを控えるモデルを渡す。
"""

import json
from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime
from uuid import uuid4

from pydantic_ai.messages import ModelMessage, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from quri_chat_core.domain.entities.message import Message
from quri_chat_core.domain.value_objects.message_id import MessageId
from quri_chat_core.domain.value_objects.message_role import MessageRole
from quri_chat_core.domain.value_objects.resolved_scope import ResolvedScope
from quri_chat_core.infrastructure.pydantic_ai_engine import PydanticAIChatEngine
from quri_chat_core.retriever import build_retrieval_tool_factory

from src.infrastructure.index_db import IndexConnection
from src.infrastructure.retrieval.question_search import SearchQuestionFirst
from src.infrastructure.retrieval.sqlite_retriever import SqliteVectorRetriever
from tests.conftest import FakeEmbedder

_QUESTION = "パーセプトロンとは？"


async def _requests_to_model(
    index_conn: IndexConnection,
    *,
    model_queries: Sequence[str] = (),
    history: tuple[Message, ...] = (),
    scope: ResolvedScope | None = None,
) -> list[list[ModelMessage]]:
    """model_queries を順に検索してから答えるモデルに質問し、要求ごとのメッセージを返す"""
    requests: list[list[ModelMessage]] = []

    async def stream(
        messages: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        requests.append(list(messages))
        position = len(requests) - 1
        if position < len(model_queries):
            yield {
                0: DeltaToolCall(
                    name="vector_search",
                    json_args=json.dumps({"query": model_queries[position]}),
                    tool_call_id=f"call_{position}",
                )
            }
        else:
            yield "回答です。"

    engine = PydanticAIChatEngine(
        model=FunctionModel(stream_function=stream),
        tool_factories=[
            build_retrieval_tool_factory(
                SqliteVectorRetriever(index_conn, FakeEmbedder()),
                tool_name="vector_search",
                description="Search course materials.",
            )
        ],
        capabilities=[SearchQuestionFirst(tool_name="vector_search")],
    )
    async for _ in engine.stream_response(_QUESTION, history, scope):
        pass
    return requests


def _queries(messages: list[ModelMessage]) -> list[str]:
    return [
        part.args_as_dict()["query"]
        for message in messages
        for part in message.parts
        if isinstance(part, ToolCallPart)
    ]


def _search_results(messages: list[ModelMessage]) -> list[str]:
    return [
        str(part.content)
        for message in messages
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]


async def test_最初の質問は質問文のまま検索した結果をモデルに渡す(
    index_conn: IndexConnection,
) -> None:
    (request,) = await _requests_to_model(index_conn)

    assert _queries(request) == [_QUESTION]
    (result,) = _search_results(request)
    assert "パーセプトロンは最も単純なニューラルネットワークである" in result


async def test_続きの質問は先に検索せずモデルに任せる(index_conn: IndexConnection) -> None:
    history = tuple(
        Message(id=MessageId(value=uuid4()), role=role, content=content, sent_at=datetime.now(UTC))
        for role, content in (
            (MessageRole.USER, "ベイズの定理とは？"),
            (MessageRole.ASSISTANT, "事後確率を計算する定理です。"),
        )
    )

    (request,) = await _requests_to_model(index_conn, history=history)

    assert _queries(request) == []


async def test_先に検索したあとも足りなければモデルが検索できる(
    index_conn: IndexConnection,
) -> None:
    _, request_after_search = await _requests_to_model(index_conn, model_queries=["勾配"])

    assert _queries(request_after_search) == [_QUESTION, "勾配"]
    assert len(_search_results(request_after_search)) == 2


async def test_講義を絞った質問ではその講義の教材だけをモデルに渡す(
    index_conn: IndexConnection,
) -> None:
    scope = ResolvedScope(
        course_slug="stats", course_name="統計学", lecture_slug="prob", lecture_name="確率論"
    )

    (request,) = await _requests_to_model(index_conn, scope=scope)

    (result,) = _search_results(request)
    assert "確率論は不確実性を数学的に扱う学問である" in result
    assert "最も単純なニューラルネットワーク" not in result
