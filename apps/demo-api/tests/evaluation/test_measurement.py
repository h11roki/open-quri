"""測定のテスト: 本物のチャットエンジンと検索のツールを通す"""

import asyncio
import json
import sqlite3
from collections.abc import AsyncIterator
from pathlib import Path
from uuid import UUID

import pytest
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel

from evaluation.cases import EvalCase, Lecture, Unanswerable
from evaluation.measurement import (
    RequestCounter,
    RequestCountingLlmProvider,
    measure_chat,
    measure_retrieval,
)
from evaluation.run_store import (
    Answered,
    CompletedDirectSearch,
    DeclaredBasis,
    Failed,
    FailedDirectSearch,
)
from src.config import AgentSettings
from src.infrastructure.embeddings import Embedder
from src.infrastructure.retrieval.sqlite_retriever import (
    SqliteKeywordRetriever,
    SqliteVectorRetriever,
)
from src.main import create_app
from tests.conftest import FakeEmbedder
from tests.evaluation.conftest import (
    MODEL_NAME,
    SEARCH_QUERY,
    FakeLlmProvider,
    make_searching_model,
    unanswerable,
)


async def _measure(
    model: Model,
    settings: AgentSettings,
    index_conn: sqlite3.Connection,
    tmp_path: Path,
    case: EvalCase | None = None,
    *,
    embedder: Embedder | None = None,
) -> Answered | Failed:
    counter = RequestCounter()
    trace_file = tmp_path / "traces.jsonl"
    app = create_app(
        settings.model_copy(update={"quri_trace": True, "quri_trace_file": str(trace_file)}),
        index_conn=index_conn,
        llm_provider=RequestCountingLlmProvider(FakeLlmProvider(model, embedder), counter),
    )
    return await measure_chat(
        case or unanswerable("a"),
        use_case=app.state.chat_use_case,
        counter=counter,
        trace_file=trace_file,
    )


async def test_検索と出典と要求の回数とトークンを記録する(
    eval_settings: AgentSettings,
    index_conn: sqlite3.Connection,
    tmp_path: Path,
) -> None:
    case = unanswerable("a")
    retriever = SqliteVectorRetriever(index_conn, FakeEmbedder())
    returned = [await retriever.search(query) for query in (case.question, SEARCH_QUERY)]

    measured = await _measure(make_searching_model(), eval_settings, index_conn, tmp_path, case)

    assert isinstance(measured, Answered)
    assert measured.answer == "回答です。"
    assert measured.request_count == 3
    assert [search.tool_name for search in measured.searches] == ["vector_search"] * 2
    assert [search.block_ids for search in measured.searches] == [
        tuple(found.block_id for found in blocks) for blocks in returned
    ]
    assert measured.basis == DeclaredBasis(
        rejected_id_count=0, cited_block_ids=(returned[1][0].block_id,)
    )
    assert measured.input_tokens > 0
    assert measured.output_tokens > 0
    assert 0 < measured.first_answer_text_s <= measured.completed_s


async def test_検索の前に出た文は画面の最初の文字にだけ数える(
    eval_settings: AgentSettings, index_conn: sqlite3.Connection, tmp_path: Path
) -> None:
    model = make_searching_model(text_before_search="教材を調べます。")

    measured = await _measure(model, eval_settings, index_conn, tmp_path)

    assert isinstance(measured, Answered)
    assert measured.answer == "教材を調べます。回答です。"
    assert measured.text_after_last_search
    assert measured.first_text_s < measured.first_answer_text_s


_PAUSE_IN_TEXT_S = 0.2


def _make_model_silent_after_searches(*texts_with_search: str) -> FunctionModel:
    """渡した文を途中で間を空けて 1 つ出すごとに検索し、最後の検索のあとは空白だけを出して終わるモデル"""

    async def stream_fn(
        messages: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        app_search_count = 1
        position = (
            sum(isinstance(message, ModelResponse) for message in messages) - app_search_count
        )
        if position >= len(texts_with_search):
            yield "\n"
            return
        text = texts_with_search[position]
        yield text[:1]
        await asyncio.sleep(_PAUSE_IN_TEXT_S)
        yield text[1:]
        yield {
            0: DeltaToolCall(
                name="vector_search",
                json_args=json.dumps({"query": f"{SEARCH_QUERY} {position}"}),
                tool_call_id=f"call_{position}",
            )
        }

    return FunctionModel(stream_function=stream_fn, model_name=MODEL_NAME)


async def test_最後の検索のあとに本文が無ければ直前に出た本文の最初の文字で測る(
    eval_settings: AgentSettings, index_conn: sqlite3.Connection, tmp_path: Path
) -> None:
    model = _make_model_silent_after_searches("教材を調べます。", "回答です。")

    measured = await _measure(model, eval_settings, index_conn, tmp_path)

    assert isinstance(measured, Answered)
    assert measured.answer.strip() == "教材を調べます。回答です。"
    assert not measured.text_after_last_search
    assert len(measured.searches) == 3
    assert measured.first_answer_text_s - measured.first_text_s >= _PAUSE_IN_TEXT_S
    assert measured.completed_s - measured.first_answer_text_s >= _PAUSE_IN_TEXT_S


async def test_本文が一度も出なければ失敗として記録する(
    eval_settings: AgentSettings, index_conn: sqlite3.Connection, tmp_path: Path
) -> None:
    measured = await _measure(
        _make_model_silent_after_searches(""), eval_settings, index_conn, tmp_path
    )

    assert isinstance(measured, Failed)
    assert measured.reason == "回答の本文が無い"


@pytest.mark.parametrize(
    ("tool_name", "json_args", "failed_search_count"),
    [
        pytest.param("vector_search", "{}", 1, id="引数が不正で実行されなかった検索は失敗"),
        pytest.param("keyword_search", '{"query": "xyzzy"}', 0, id="0 件の検索は失敗ではない"),
    ],
)
async def test_失敗した検索と0件の検索を区別する(
    eval_settings: AgentSettings,
    index_conn: sqlite3.Connection,
    tmp_path: Path,
    tool_name: str,
    json_args: str,
    failed_search_count: int,
) -> None:
    async def stream_fn(
        messages: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        searched_by_app_only = sum(isinstance(message, ModelResponse) for message in messages) == 1
        if searched_by_app_only:
            yield {0: DeltaToolCall(name=tool_name, json_args=json_args, tool_call_id="call_0")}
        else:
            yield "回答です。"

    measured = await _measure(
        FunctionModel(stream_function=stream_fn, model_name=MODEL_NAME),
        eval_settings,
        index_conn,
        tmp_path,
    )

    assert isinstance(measured, Answered)
    assert measured.searches[1].block_ids == ()
    assert measured.failed_search_count == failed_search_count


async def test_画面に出せる教材が無い検索は失敗に数えない(
    eval_settings: AgentSettings, index_conn: sqlite3.Connection, tmp_path: Path
) -> None:
    async def stream_fn(
        messages: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        searched_by_app_only = sum(isinstance(message, ModelResponse) for message in messages) == 1
        if searched_by_app_only:
            query = json.dumps({"query": "シークレットキーワード"})
            yield {0: DeltaToolCall(name="keyword_search", json_args=query)}
        else:
            yield "回答です。"

    measured = await _measure(
        FunctionModel(stream_function=stream_fn, model_name=MODEL_NAME),
        eval_settings,
        index_conn,
        tmp_path,
    )

    assert isinstance(measured, Answered)
    assert len(measured.searches[1].block_ids) == 1
    assert measured.failed_search_count == 0


async def test_アプリが先にする検索だけが失敗しても失敗に数える(
    eval_settings: AgentSettings, index_conn: sqlite3.Connection, tmp_path: Path
) -> None:
    case = unanswerable("a")

    class QuestionRejectingEmbedder(FakeEmbedder):
        async def embed(self, text: str) -> list[float]:
            if text == case.question:
                raise ConnectionError
            return await super().embed(text)

    measured = await _measure(
        make_searching_model(),
        eval_settings,
        index_conn,
        tmp_path,
        case,
        embedder=QuestionRejectingEmbedder(),
    )

    assert isinstance(measured, Answered)
    searched_by_app, searched_by_model = measured.searches
    assert searched_by_app.block_ids == ()
    assert searched_by_model.block_ids
    assert measured.failed_search_count == 1


async def test_モデルの失敗は理由と要求の回数を残して失敗として記録する(
    eval_settings: AgentSettings, index_conn: sqlite3.Connection, tmp_path: Path
) -> None:
    async def failing_stream(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        raise ModelHTTPError(status_code=429, model_name=MODEL_NAME)
        yield ""

    measured = await _measure(
        FunctionModel(stream_function=failing_stream, model_name=MODEL_NAME),
        eval_settings,
        index_conn,
        tmp_path,
    )

    assert isinstance(measured, Failed)
    assert "429" in measured.reason
    assert measured.request_count == 1


async def test_モデル以外の例外は記録せずに伝える(
    eval_settings: AgentSettings, index_conn: sqlite3.Connection, tmp_path: Path
) -> None:
    async def disconnected(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        raise ConnectionError
        yield ""

    with pytest.raises(ConnectionError):
        await _measure(
            FunctionModel(stream_function=disconnected, model_name=MODEL_NAME),
            eval_settings,
            index_conn,
            tmp_path,
        )


async def test_講義を絞った質問はチャットでも検索だけでもその講義だけを探す(
    eval_settings: AgentSettings,
    index_conn: sqlite3.Connection,
    block_ids: dict[str, str],
    tmp_path: Path,
) -> None:
    case = EvalCase(
        id="a",
        question="パーセプトロンとは",
        lecture=Lecture(course_slug="stats", lecture_slug="prob"),
        expectation=Unanswerable(),
    )

    measured = await _measure(make_searching_model(), eval_settings, index_conn, tmp_path, case)
    (direct,) = await measure_retrieval(
        case, {"vector": SqliteVectorRetriever(index_conn, FakeEmbedder())}
    )

    assert isinstance(measured, Answered)
    prob_only = {UUID(block_ids["prob.txt"])}
    assert [set(search.block_ids) for search in measured.searches] == [prob_only, prob_only]
    assert isinstance(direct, CompletedDirectSearch)
    assert set(direct.block_ids) == prob_only


async def test_検索だけの失敗は理由を残してほかの検索を続ける(
    index_conn: sqlite3.Connection,
) -> None:
    class DisconnectedEmbedder(FakeEmbedder):
        async def embed(self, _text: str) -> list[float]:
            raise ConnectionError("接続できない")

    searches = await measure_retrieval(
        unanswerable("a"),
        {
            "vector": SqliteVectorRetriever(index_conn, DisconnectedEmbedder()),
            "keyword": SqliteKeywordRetriever(index_conn),
        },
    )

    assert searches == (
        FailedDirectSearch(retriever="vector", reason="ConnectionError: 接続できない"),
        CompletedDirectSearch(retriever="keyword", block_ids=()),
    )
