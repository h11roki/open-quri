"""create_openai_model のテスト

実 API の代わりに偽の Responses API を立て、モデルへの要求に渡る設定と、
エンジンが画面へ送るイベントを確かめる。
"""

import dataclasses
from collections.abc import Sequence
from typing import Any
from uuid import UUID

import pytest
from pydantic_ai.models import Model

from quri_chat_core.application.chat_engine_event import (
    ChatEngineEvent,
    ReasoningCompleted,
    ReasoningStarted,
    TextDelta,
    TokenUsage,
    ToolCallStarted,
    ToolInputAvailable,
    ToolOutputAvailable,
)
from quri_chat_core.domain.model_policy import ModelPolicy
from quri_chat_core.domain.retrieval import RetrievedBlock
from quri_chat_core.domain.value_objects.source_document import SourceDocument
from quri_chat_core.infrastructure import agent_factory
from quri_chat_core.infrastructure.agent_factory import create_openai_model
from quri_chat_core.infrastructure.config import OpenAICredentials
from quri_chat_core.infrastructure.pydantic_ai_engine import (
    _ANSWER_BASIS_TOOL_NAME,
    PydanticAIChatEngine,
)
from quri_chat_core.retriever import build_retrieval_tool_factory
from tests.conftest import make_scripted_chat_model
from tests.fake_responses_api import (
    FakeResponsesApi,
    ResponseTurn,
    function_call_item,
    message_item,
    reasoning_item,
)

_BLOCK_ID = UUID("22222222-2222-2222-2222-222222222222")
_ANSWER = "ニューラルネットワークは層を重ねたモデルです。"


class _FixedRetriever:
    async def search(
        self,
        query: str,  # noqa: ARG002 -- Retriever Protocol の引数
        course_slug: str | None = None,  # noqa: ARG002 -- Retriever Protocol の引数
        lecture_slug: str | None = None,  # noqa: ARG002 -- Retriever Protocol の引数
    ) -> list[RetrievedBlock]:
        return [
            RetrievedBlock(
                material_id=UUID("11111111-1111-1111-1111-111111111111"),
                block_id=_BLOCK_ID,
                content="ニューラルネットワークの基礎知識",
                title="第1章",
                retrieval_source="keyword",
                score=0.9,
                course_slug="ml-course",
                lecture_slug="nn-lecture",
                visible=True,
                source_uri="local://materials/lecture-01.txt",
            )
        ]


def _engine(model: Model) -> PydanticAIChatEngine:
    return PydanticAIChatEngine(
        model=model,
        tool_factories=[
            build_retrieval_tool_factory(
                _FixedRetriever(), tool_name="keyword_search", description="Search materials."
            )
        ],
    )


def _search_turns(*, first_reasoning: bool = False) -> list[ResponseTurn]:
    """教材を検索してから、回答と根拠の申告を同時に返す 2 回分の応答。"""
    search = function_call_item(
        "call_search", "keyword_search", {"query": "ニューラルネットワーク"}
    )
    basis = function_call_item(
        "call_basis",
        _ANSWER_BASIS_TOOL_NAME,
        {"answer_type": "grounded", "used_block_ids": [str(_BLOCK_ID)]},
    )
    return [
        [reasoning_item("rs_1"), search] if first_reasoning else [search],
        [message_item("msg_1", _ANSWER), basis],
    ]


async def _run(
    policy: ModelPolicy, api: FakeResponsesApi, monkeypatch: pytest.MonkeyPatch
) -> list[ChatEngineEvent]:
    monkeypatch.setattr(agent_factory, "build_openai_provider", lambda _creds: api.provider())
    model = create_openai_model(policy, OpenAICredentials(api_key="sk-test"))
    return [event async for event in _engine(model).stream_response("NNとは？", ())]


def _comparable(events: Sequence[ChatEngineEvent]) -> list[ChatEngineEvent | str]:
    """モデルごとに変わる呼び出し id と使用量を除いたイベントの並び。"""
    comparable: list[ChatEngineEvent | str] = []
    for event in events:
        if isinstance(event, ToolCallStarted | ToolInputAvailable | ToolOutputAvailable):
            comparable.append(dataclasses.replace(event, tool_call_id=""))
        elif isinstance(event, TokenUsage):
            comparable.append(type(event).__name__)
        else:
            comparable.append(event)
    return comparable


def _function_tool_names(body: dict[str, Any]) -> list[str]:
    return [tool["name"] for tool in body.get("tools", []) if tool["type"] == "function"]


class TestCreateOpenAIModel:
    async def test_ツールと推論を併用できないChat_Completionsではなく_Responses_APIで検索つきの回答を得る(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        api = FakeResponsesApi("gpt-5.6-luna", _search_turns(first_reasoning=True))

        events = await _run(ModelPolicy(answer_agent_model_name="gpt-5.6-luna"), api, monkeypatch)

        assert [request.url.path for request in api.requests] == ["/v1/responses"] * 2
        first = api.request_bodies()[0]
        assert first["model"] == "gpt-5.6-luna"
        assert "keyword_search" in _function_tool_names(first)
        assert "".join(e.content for e in events if isinstance(e, TextDelta)) == _ANSWER
        assert [e.title for e in events if isinstance(e, SourceDocument)] == ["第1章"]

    async def test_モデルが推論すると_推論の開始と完了をツールの呼び出しより前に送る(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        api = FakeResponsesApi("gpt-5.6-luna", _search_turns(first_reasoning=True))

        events = await _run(ModelPolicy(answer_agent_model_name="gpt-5.6-luna"), api, monkeypatch)

        kinds = [type(e) for e in events if not isinstance(e, TextDelta)]
        assert kinds[:3] == [ReasoningStarted, ReasoningCompleted, ToolCallStarted]

    async def test_これまで動いていたモデルでも_回答と出典とツールのイベントは台本どおりのモデルと同じ(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        api = FakeResponsesApi("gpt-5.4", _search_turns())
        scripted = make_scripted_chat_model(
            search_tool_name="keyword_search",
            answer_type="grounded",
            used_block_ids=[_BLOCK_ID],
            result_text=_ANSWER,
        )

        events = await _run(ModelPolicy(answer_agent_model_name="gpt-5.4"), api, monkeypatch)
        expected = [event async for event in _engine(scripted).stream_response("NNとは？", ())]

        assert _comparable(events) == _comparable(expected)

    async def test_thinking無効時は推論の強さを要求に入れずモデルの既定に任せる(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        api = FakeResponsesApi("gpt-5.4", _search_turns())

        await _run(ModelPolicy(answer_agent_model_name="gpt-5.4"), api, monkeypatch)

        assert all("effort" not in body.get("reasoning", {}) for body in api.request_bodies())

    async def test_thinking有効時は推論の強さを要求に入れる(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        api = FakeResponsesApi("gpt-5.6-luna", _search_turns(first_reasoning=True))
        policy = ModelPolicy(
            answer_agent_model_name="gpt-5.6-luna", enable_thinking=True, thinking_effort="low"
        )

        await _run(policy, api, monkeypatch)

        assert all(body["reasoning"]["effort"] == "low" for body in api.request_bodies())
