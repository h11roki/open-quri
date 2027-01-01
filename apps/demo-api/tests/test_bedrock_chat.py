"""LLM_PROVIDER=bedrock でのチャットの通しテスト

create_app が組み立てる本物のチャットエンジン(pydantic-ai の BedrockConverseModel、検索ツール、
BedrockEmbedder)を使い、Bedrock の HTTP だけを差し替える。
"""

import json
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from botocore.exceptions import UnauthorizedSSOTokenError
from httpx import ASGITransport, AsyncClient

from src.config import AgentSettings
from src.infrastructure.embeddings import BEDROCK_EMBEDDING_MODEL
from src.infrastructure.index_builder import build_index
from src.infrastructure.index_db import IndexConnection, connect_index
from src.infrastructure.llm_provider import BedrockLlmProvider
from src.main import create_app
from tests.conftest import FakeEmbedder, parse_sse_events
from tests.fake_bedrock_api import FakeBedrockApi, model_turn

_ANSWER = "パーセプトロンは最も単純なニューラルネットワークです。"
_QUESTION = "パーセプトロンとは？"


@pytest.fixture
async def bedrock_index_conn(materials_dir: Path, tmp_path: Path) -> AsyncIterator[IndexConnection]:
    path = tmp_path / "bedrock-index.sqlite"
    await build_index(materials_dir, path, FakeEmbedder(BEDROCK_EMBEDDING_MODEL))
    conn = connect_index(path)
    yield conn
    conn.close()


async def _post_chat(
    api: FakeBedrockApi, index_conn: IndexConnection, tmp_path: Path
) -> list[dict]:
    settings = AgentSettings(
        llm_provider="bedrock",
        answer_agent_model_name="us.amazon.nova-lite-v1:0",
        chat_db_path=str(tmp_path / "chat.sqlite"),
        materials_dir=str(tmp_path / "materials"),
        quri_trace=True,
        quri_trace_file=str(tmp_path / "traces.jsonl"),
    )
    app = create_app(
        settings, index_conn=index_conn, llm_provider=BedrockLlmProvider(api.create_client())
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as c:
        response = await c.post(
            "/v1/chat",
            json={
                "message": _QUESTION,
                "request_token": "550e8400-e29b-41d4-a716-446655440000",
            },
        )
    assert response.status_code == 200
    return parse_sse_events(response.text)


class TestBedrockChat:
    async def test_教材を検索し整形した回答が出典つきで返る(
        self, bedrock_index_conn: IndexConnection, tmp_path: Path
    ) -> None:
        block_id = bedrock_index_conn.execute(
            "SELECT id FROM blocks WHERE content LIKE 'ニューラルネットワークは%'"
        )[0]["id"]
        basis = ("record_answer_basis", {"answer_type": "grounded", "used_block_ids": [block_id]})
        api = FakeBedrockApi(
            [
                model_turn(
                    "<thinking",
                    ">検索の結果を読む</thinking>\n",
                    _ANSWER[:10],
                    _ANSWER[10:],
                    "<thinking>申告する</thinking>",
                    tool=basis,
                ),
            ]
        )

        events = await _post_chat(api, bedrock_index_conn, tmp_path)

        deltas = [e["delta"] for e in events if e.get("type") == "text-delta"]
        assert "".join(deltas) == _ANSWER
        assert len(deltas) == 2
        assert len(api.converse_requests) == 1
        assert [e["title"] for e in events if e.get("type") == "source-document"] == [
            "NN 講義ノート"
        ]
        assert events[-1] == {"type": "finish", "reason": "stop"}
        record = json.loads((tmp_path / "traces.jsonl").read_text(encoding="utf-8"))
        assert record["answer"] == _ANSWER
        assert [body["inputText"] for _, body in api.embed_requests] == [_QUESTION]
        assert {r["inferenceConfig"]["temperature"] for r in api.converse_requests} == {0}
        assert "パーセプトロンは最も単純なニューラルネットワークである" in json.dumps(
            api.converse_requests[0]["messages"], ensure_ascii=False
        )

    async def test_モデルを使う権限がなければ応答を生成できなかったエラーになる(
        self, bedrock_index_conn: IndexConnection, tmp_path: Path
    ) -> None:
        api = FakeBedrockApi(denied_paths=("converse-stream",))

        events = await _post_chat(api, bedrock_index_conn, tmp_path)

        error = next(e for e in events if e.get("type") == "error")
        assert error["errorCode"] == "generation_failed"
        assert events[-1] == {"type": "finish", "reason": "error"}

    async def test_使用中に認証が切れると予期しないエラーになる(
        self, bedrock_index_conn: IndexConnection, tmp_path: Path
    ) -> None:
        api = FakeBedrockApi([UnauthorizedSSOTokenError()])

        events = await _post_chat(api, bedrock_index_conn, tmp_path)

        error = next(e for e in events if e.get("type") == "error")
        assert error["errorCode"] == "internal_error"
        assert events[-1] == {"type": "finish", "reason": "error"}

    async def test_質問の埋め込みに失敗しても検索失敗をモデルに伝えて回答は返る(
        self, bedrock_index_conn: IndexConnection, tmp_path: Path
    ) -> None:
        api = FakeBedrockApi(
            [model_turn("教材を検索できませんでした。")],
            denied_paths=("invoke",),
        )

        events = await _post_chat(api, bedrock_index_conn, tmp_path)

        assert events[-1] == {"type": "finish", "reason": "stop"}
        assert "（教材検索でエラーが発生しました）" in json.dumps(
            api.converse_requests[0]["messages"], ensure_ascii=False
        )
