"""Retriever 公開境界（build_retrieval_tool_factory）のテスト"""

from collections.abc import AsyncIterator
from types import SimpleNamespace
from uuid import UUID

import pytest
from pydantic_ai.messages import ModelMessage, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel

from quri_chat_core.application.chat_engine_event import ToolCallStarted, ToolOutputAvailable
from quri_chat_core.domain.retrieval import RetrievedBlock
from quri_chat_core.domain.value_objects.resolved_scope import ResolvedScope
from quri_chat_core.domain.value_objects.source_document import SourceDocument
from quri_chat_core.infrastructure.agent_factory import DEFAULT_USAGE_LIMITS
from quri_chat_core.infrastructure.agent_run_state import AgentRunState
from quri_chat_core.infrastructure.pydantic_ai_engine import PydanticAIChatEngine
from quri_chat_core.retriever import build_retrieval_tool_factory
from tests.conftest import make_scripted_chat_model


def _make_block(**kwargs: object) -> RetrievedBlock:
    defaults: dict = {
        "material_id": UUID("11111111-1111-1111-1111-111111111111"),
        "block_id": UUID("22222222-2222-2222-2222-222222222222"),
        "content": "ニューラルネットワークの基礎知識",
        "title": "第1章",
        "retrieval_source": "vector",
        "score": 0.9,
        "course_slug": "ml-course",
        "lecture_slug": "nn-lecture",
        "visible": True,
        "source_uri": "local://materials/lecture-01.txt",
    }
    return RetrievedBlock(**(defaults | kwargs))


class _FakeRetriever:
    """検索引数を記録し、固定の結果を返す Retriever 実装"""

    def __init__(
        self,
        blocks: list[RetrievedBlock] | None = None,
        error: Exception | None = None,
    ):
        self.blocks = blocks or []
        self.error = error
        self.calls: list[tuple[str, str | None, str | None]] = []

    async def search(
        self,
        query: str,
        course_slug: str | None = None,
        lecture_slug: str | None = None,
    ) -> list[RetrievedBlock]:
        self.calls.append((query, course_slug, lecture_slug))
        if self.error is not None:
            raise self.error
        return self.blocks


def _make_ctx() -> SimpleNamespace:
    return SimpleNamespace(deps=AgentRunState(), tool_call_id="call_search")


class TestBuildRetrievalToolFactory:
    async def test_検索結果をモデル向け文字列に整形しブロックを蓄積する(self) -> None:
        block = _make_block()
        retriever = _FakeRetriever(blocks=[block])
        factory = build_retrieval_tool_factory(
            retriever, tool_name="vector_search", description="Search course materials."
        )
        tool = factory(None)
        ctx = _make_ctx()

        result = await tool(ctx, "ニューラルネットワークとは")

        assert result == f"[block_id:{block.block_id}]\n[{block.title}]\n{block.content}"
        assert ctx.deps.collected_blocks == [block]

    async def test_検索ゼロ件では見つからない旨を返しブロックを蓄積しない(self) -> None:
        retriever = _FakeRetriever(blocks=[])
        factory = build_retrieval_tool_factory(
            retriever, tool_name="keyword_search", description="Search by keyword."
        )
        tool = factory(None)
        ctx = _make_ctx()

        result = await tool(ctx, "存在しないトピック")

        assert result == "（関連する教材が見つかりませんでした）"
        assert ctx.deps.collected_blocks == []

    async def test_検索例外時はエラーメッセージを返しブロックを蓄積しない(self) -> None:
        retriever = _FakeRetriever(error=RuntimeError("index broken"))
        factory = build_retrieval_tool_factory(
            retriever, tool_name="vector_search", description="Search course materials."
        )
        tool = factory(None)
        ctx = _make_ctx()

        result = await tool(ctx, "クエリ")

        assert result == "（教材検索でエラーが発生しました）"
        assert ctx.deps.collected_blocks == []

    async def test_スコープがツールに固定され検索に引き渡される(self) -> None:
        retriever = _FakeRetriever()
        factory = build_retrieval_tool_factory(
            retriever, tool_name="vector_search", description="Search course materials."
        )
        scope = ResolvedScope(
            course_slug="ml-course",
            course_name="機械学習",
            lecture_slug="nn-lecture",
            lecture_name="ニューラルネットワーク",
        )

        await factory(scope)(_make_ctx(), "クエリA")
        await factory(None)(_make_ctx(), "クエリB")

        assert retriever.calls == [
            ("クエリA", "ml-course", "nn-lecture"),
            ("クエリB", None, None),
        ]

    async def test_ツール名と説明がモデル公開用に設定される(self) -> None:
        tool = build_retrieval_tool_factory(
            _FakeRetriever(),
            tool_name="keyword_search",
            description="Search course materials by keyword.",
        )(None)

        assert tool.__name__ == "keyword_search"
        assert tool.__doc__ == "Search course materials by keyword."


class TestEngineIntegration:
    """エンジンに Retriever 由来のツールを注入したときの結合動作"""

    @pytest.fixture
    def engine_with_retriever(self) -> tuple[PydanticAIChatEngine, _FakeRetriever]:
        block = _make_block()
        retriever = _FakeRetriever(blocks=[block])
        factory = build_retrieval_tool_factory(
            retriever, tool_name="vector_search", description="Search course materials."
        )

        engine = PydanticAIChatEngine(
            model=make_scripted_chat_model(
                search_tool_name="vector_search",
                answer_type="grounded",
                used_block_ids=[block.block_id],
                result_text="教材に基づく回答です",
            ),
            tool_factories=[factory],
            usage_limits=DEFAULT_USAGE_LIMITS,
        )
        return engine, retriever

    async def test_収集したブロックが出典イベントとして_yield_される(
        self, engine_with_retriever: tuple[PydanticAIChatEngine, _FakeRetriever]
    ) -> None:
        engine, retriever = engine_with_retriever

        events = [ev async for ev in engine.stream_response("質問", history=())]

        tool_events = [ev for ev in events if isinstance(ev, ToolCallStarted)]
        assert [ev.tool_name for ev in tool_events] == ["vector_search"]
        source_docs = [ev for ev in events if isinstance(ev, SourceDocument)]
        assert len(source_docs) == 1
        assert source_docs[0].title == "第1章"
        assert retriever.calls, "Retriever.search が呼ばれること"


_VISIBLE_BLOCK = _make_block()
_HIDDEN_BLOCK = _make_block(
    block_id=UUID("33333333-3333-3333-3333-333333333333"),
    title="書き起こし",
    content="講義の書き起こしの本文",
    visible=False,
)
_VISIBLE_TEXT = (
    "[block_id:22222222-2222-2222-2222-222222222222]\n[第1章]\nニューラルネットワークの基礎知識"
)
_HIDDEN_TEXT = (
    "[block_id:33333333-3333-3333-3333-333333333333]\n[書き起こし]\n講義の書き起こしの本文"
)


@pytest.mark.parametrize(
    ("blocks", "model_text", "screen_text"),
    [
        pytest.param(
            [_HIDDEN_BLOCK, _VISIBLE_BLOCK],
            f"{_HIDDEN_TEXT}\n\n{_VISIBLE_TEXT}",
            _VISIBLE_TEXT,
            id="公開の教材だけを画面に出す",
        ),
        pytest.param(
            [_HIDDEN_BLOCK],
            _HIDDEN_TEXT,
            "（表示できる教材はありませんでした）",
            id="公開の教材が無ければそう伝える",
        ),
        pytest.param(
            [],
            "（関連する教材が見つかりませんでした）",
            "（関連する教材が見つかりませんでした）",
            id="0件なら両方に見つからないと伝える",
        ),
    ],
)
async def test_検索の結果は_モデルには全部_画面には公開の教材だけが渡る(
    blocks: list[RetrievedBlock], model_text: str, screen_text: str
) -> None:
    model_texts: list[object] = []

    async def stream(
        messages: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        returned = [part for part in messages[-1].parts if isinstance(part, ToolReturnPart)]
        if returned:
            model_texts.extend(part.content for part in returned)
            yield "回答です。"
        else:
            yield {0: DeltaToolCall(name="vector_search", json_args='{"query": "質問"}')}

    engine = PydanticAIChatEngine(
        model=FunctionModel(stream_function=stream),
        tool_factories=[
            build_retrieval_tool_factory(
                _FakeRetriever(blocks=blocks), tool_name="vector_search", description="Search."
            )
        ],
    )

    events = [event async for event in engine.stream_response("質問", history=())]

    assert model_texts == [model_text]
    outputs = [event.output for event in events if isinstance(event, ToolOutputAvailable)]
    assert outputs == [{"result": screen_text}]
