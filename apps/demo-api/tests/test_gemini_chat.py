"""LLM_PROVIDER=gemini でのチャットの通しテスト

create_app が組み立てる本物のチャットエンジン（pydantic-ai の GoogleModel・検索ツール・
GeminiEmbedder）を使い、Gemini API の HTTP だけを差し替える。質問の埋め込みと検索を経て
回答が返ること、無料枠のレート制限（429）に達したときに画面へ届くエラーを確かめる。
"""

import json
import sqlite3
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
from google import genai
from google.genai import types
from httpx import ASGITransport, AsyncClient

from src.config import AgentSettings
from src.infrastructure.embeddings import GEMINI_EMBEDDING_MODEL
from src.infrastructure.index_builder import build_index
from src.infrastructure.index_db import IndexConnection, connect_index
from src.infrastructure.llm_provider import GeminiLlmProvider
from src.main import create_app
from tests.conftest import NN_TEXT, FakeEmbedder, parse_sse_events

_MODEL_NAME = "gemini-test-model"
# フェイク埋め込みは同じ文字の並びで類似度を決める。短い質問では、本物の埋め込みの下限に届かない
_QUESTION = NN_TEXT[:60]
_REQUEST_TOKEN = "550e8400-e29b-41d4-a716-446655440000"
_GENERATE_PATH = f"/v1beta/models/{_MODEL_NAME}:streamGenerateContent"
_EMBED_PATH = f"/v1beta/models/{GEMINI_EMBEDDING_MODEL.name}:batchEmbedContents"


def _stream(*chunks: dict) -> httpx.Response:
    """Gemini の streamGenerateContent（alt=sse）の応答"""
    body = "".join(f"data: {json.dumps(c, ensure_ascii=False)}\r\n\r\n" for c in chunks)
    return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})


def _model_turn(*parts: dict) -> dict:
    return {
        "candidates": [
            {"content": {"role": "model", "parts": list(parts)}, "finishReason": "STOP"}
        ],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5},
    }


_RATE_LIMITED = httpx.Response(
    429,
    json={
        "error": {
            "code": 429,
            "message": "You exceeded your current quota.",
            "status": "RESOURCE_EXHAUSTED",
        }
    },
)


class FakeGeminiApi(httpx.AsyncBaseTransport):
    """Gemini API の代わり。生成は用意した応答を順に返し、埋め込みはフェイク埋め込みで返す"""

    def __init__(self, generate_responses: list[httpx.Response], *, embed_rate_limited=False):
        self._generate_responses = generate_responses
        self._embed_rate_limited = embed_rate_limited
        self._embedder = FakeEmbedder(GEMINI_EMBEDDING_MODEL)
        self.generate_requests: list[dict] = []
        self.embed_requests: list[dict] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path == _GENERATE_PATH:
            self.generate_requests.append(body)
            return self._generate_responses.pop(0)
        if request.url.path == _EMBED_PATH:
            self.embed_requests.extend(body["requests"])
            if self._embed_rate_limited:
                return _RATE_LIMITED
            texts = [r["content"]["parts"][0]["text"] for r in body["requests"]]
            vectors = await self._embedder.embed_batch(texts)
            return httpx.Response(200, json={"embeddings": [{"values": v} for v in vectors]})
        return httpx.Response(404, json={"error": {"code": 404, "message": "not found"}})


@pytest.fixture
async def gemini_index_conn(materials_dir: Path, tmp_path: Path) -> AsyncIterator[IndexConnection]:
    path = tmp_path / "gemini-index.sqlite"
    await build_index(materials_dir, path, FakeEmbedder(GEMINI_EMBEDDING_MODEL))
    conn = connect_index(path)
    yield conn
    conn.close()


async def _post_chat(
    api: FakeGeminiApi,
    index_conn: IndexConnection,
    tmp_path: Path,
    message: str,
    *,
    trace: bool = False,
) -> list[dict]:
    settings = AgentSettings(
        llm_provider="gemini",
        openai_api_key="",
        gemini_api_key="gemini-fake-key",
        answer_agent_model_name=_MODEL_NAME,
        chat_db_path=str(tmp_path / "chat.sqlite"),
        materials_dir=str(tmp_path / "materials"),
        quri_trace=trace,
        quri_trace_file=str(tmp_path / "traces.jsonl"),
    )
    client = genai.Client(
        api_key=settings.gemini_api_key,
        http_options=types.HttpOptions(httpx_async_client=httpx.AsyncClient(transport=api)),
    )
    app = create_app(settings, index_conn=index_conn, llm_provider=GeminiLlmProvider(client))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as c:
        response = await c.post(
            "/v1/chat", json={"message": message, "request_token": _REQUEST_TOKEN}
        )
    assert response.status_code == 200
    return parse_sse_events(response.text)


class TestGeminiChat:
    @pytest.mark.parametrize("trace", [False, True], ids=["トレース無効", "トレース有効"])
    async def test_質問をGeminiで埋め込んで教材を検索し回答が返る(
        self, gemini_index_conn: IndexConnection, tmp_path: Path, trace: bool
    ) -> None:
        api = FakeGeminiApi(
            [
                _stream(
                    _model_turn(
                        {"functionCall": {"name": "vector_search", "args": {"query": "勾配"}}}
                    )
                ),
                _stream(
                    _model_turn({"text": "パーセプトロンは最も単純なニューラルネットワークです。"})
                ),
            ]
        )

        events = await _post_chat(api, gemini_index_conn, tmp_path, _QUESTION, trace=trace)

        text = "".join(e["delta"] for e in events if e.get("type") == "text-delta")
        assert text == "パーセプトロンは最も単純なニューラルネットワークです。"
        assert events[-1] == {"type": "finish", "reason": "stop"}
        # 質問は検索クエリ用として Gemini で埋め込まれる
        assert [(r["content"]["parts"][0]["text"], r["taskType"]) for r in api.embed_requests] == [
            (_QUESTION, "RETRIEVAL_QUERY"),
            ("勾配", "RETRIEVAL_QUERY"),
        ]
        # 先に検索した結果が 1 回目の生成のときに、Gemini が頼んだ検索の結果も 2 回目に渡る
        first_responses, second_responses = (
            [
                part["functionResponse"]
                for content in request["contents"]
                for part in content["parts"]
                if "functionResponse" in part
            ]
            for request in api.generate_requests
        )
        assert [r["name"] for r in first_responses] == ["vector_search"]
        assert "パーセプトロンは最も単純なニューラルネットワークである" in json.dumps(
            first_responses[0]["response"], ensure_ascii=False
        )
        assert [r["name"] for r in second_responses] == ["vector_search"] * 2
        trace_file = tmp_path / "traces.jsonl"
        if trace:
            record = json.loads(trace_file.read_text(encoding="utf-8"))
            assert record["question"] == _QUESTION
            assert record["versions"]["model"] == _MODEL_NAME
            assert record["answer"] == text
            assert record["tool_calls"][0]["name"] == "vector_search"
            assert record["tool_calls"][0]["results"]
            with sqlite3.connect(tmp_path / "chat.sqlite") as conn:
                assert conn.execute(
                    "SELECT 1 FROM sequences s JOIN threads t ON s.thread_id = t.id "
                    "WHERE s.external_id = ? AND t.external_id = ?",
                    (record["sequence_id"], record["thread_id"]),
                ).fetchone() == (1,)
        else:
            assert not trace_file.exists()

    async def test_類似度の低い教材しか無い質問では見つからなかったとモデルに伝える(
        self, gemini_index_conn: IndexConnection, tmp_path: Path
    ) -> None:
        api = FakeGeminiApi([_stream(_model_turn({"text": "教材には見つかりませんでした。"}))])

        events = await _post_chat(api, gemini_index_conn, tmp_path, "パーセプトロンとは？")

        assert events[-1] == {"type": "finish", "reason": "stop"}
        contents = json.dumps(api.generate_requests[0]["contents"], ensure_ascii=False)
        assert "（関連する教材が見つかりませんでした）" in contents
        assert "block_id" not in contents

    async def test_無料枠のレート制限に達すると応答を生成できなかったエラーになる(
        self, gemini_index_conn: IndexConnection, tmp_path: Path
    ) -> None:
        api = FakeGeminiApi([_RATE_LIMITED])

        events = await _post_chat(api, gemini_index_conn, tmp_path, "パーセプトロンとは？")

        # learning-app はこのコードで「AIの応答を生成できませんでした」と表示する
        error = next(e for e in events if e.get("type") == "error")
        assert error["errorCode"] == "generation_failed"
        assert events[-1] == {"type": "finish", "reason": "error"}

    async def test_質問の埋め込みがレート制限に達しても検索失敗をモデルに伝えて回答は返る(
        self, gemini_index_conn: IndexConnection, tmp_path: Path
    ) -> None:
        api = FakeGeminiApi(
            [
                _stream(_model_turn({"text": "教材を検索できませんでした。"})),
            ],
            embed_rate_limited=True,
        )

        events = await _post_chat(api, gemini_index_conn, tmp_path, "パーセプトロンとは？")

        assert events[-1] == {"type": "finish", "reason": "stop"}
        assert "（教材検索でエラーが発生しました）" in json.dumps(
            api.generate_requests[0]["contents"], ensure_ascii=False
        )
