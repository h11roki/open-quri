"""LLM_PROVIDER=bedrock と EMBEDDING_PROVIDER=gemini でのチャットの通しテスト

配布された索引（Gemini の埋め込み）を使い、Nova が答える組。create_app が組み立てる本物の
チャットエンジンを使い、Bedrock と Gemini の HTTP だけを差し替える。
"""

import json
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from src.config import AgentSettings
from src.infrastructure.embeddings import GEMINI_EMBEDDING_MODEL
from src.infrastructure.index_builder import build_index
from src.infrastructure.index_db import IndexConnection, connect_index
from src.infrastructure.llm_provider import (
    BedrockLlmProvider,
    CombinedLlmProvider,
    GeminiLlmProvider,
)
from src.main import create_app
from tests.conftest import PROB_TEXT, FakeEmbedder, parse_sse_events
from tests.fake_bedrock_api import FakeBedrockApi, model_turn
from tests.fake_gemini_api import FakeGeminiApi

_ANSWER = "事前確率と尤度から計算します。"


@pytest.fixture
async def gemini_index_conn(materials_dir: Path, tmp_path: Path) -> AsyncIterator[IndexConnection]:
    path = tmp_path / "gemini-index.sqlite"
    await build_index(materials_dir, path, FakeEmbedder(GEMINI_EMBEDDING_MODEL))
    conn = connect_index(path)
    yield conn
    conn.close()


async def _post_chat(
    bedrock: FakeBedrockApi,
    gemini: FakeGeminiApi,
    index_conn: IndexConnection,
    tmp_path: Path,
    message: str,
) -> list[dict]:
    app = create_app(
        AgentSettings(
            llm_provider="bedrock",
            embedding_provider="gemini",
            gemini_api_key="gemini-fake-key",
            answer_agent_model_name="us.amazon.nova-lite-v1:0",
            chat_db_path=str(tmp_path / "chat.sqlite"),
            materials_dir=str(tmp_path / "materials"),
        ),
        index_conn=index_conn,
        llm_provider=CombinedLlmProvider(
            chat=BedrockLlmProvider(bedrock.create_client()),
            embedding=GeminiLlmProvider(gemini.create_client()),
        ),
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as c:
        response = await c.post(
            "/v1/chat",
            json={"message": message, "request_token": "550e8400-e29b-41d4-a716-446655440000"},
        )
    return parse_sse_events(response.text)


async def test_質問をGeminiで埋め込んで検索しNovaが整形した回答を出典つきで返す(
    gemini_index_conn: IndexConnection, tmp_path: Path
) -> None:
    (block,) = gemini_index_conn.execute("SELECT id FROM blocks WHERE content LIKE '確率論は%'")
    basis = ("record_answer_basis", {"answer_type": "grounded", "used_block_ids": [block["id"]]})
    bedrock = FakeBedrockApi([model_turn("<thinking>読む</thinking>\n", _ANSWER, tool=basis)])
    gemini = FakeGeminiApi([])

    events = await _post_chat(bedrock, gemini, gemini_index_conn, tmp_path, PROB_TEXT)

    assert "".join(e["delta"] for e in events if e.get("type") == "text-delta") == _ANSWER
    assert [e["title"] for e in events if e.get("type") == "source-document"] == [
        "確率論講義ノート"
    ]
    assert events[-1] == {"type": "finish", "reason": "stop"}
    (embed_request,) = gemini.embed_requests
    assert embed_request["content"]["parts"][0]["text"] == PROB_TEXT
    assert embed_request["taskType"] == "RETRIEVAL_QUERY"
    assert bedrock.embed_requests == []
    (converse_request,) = bedrock.converse_requests
    assert converse_request["inferenceConfig"]["temperature"] == 0
    assert "ベイズの定理" in json.dumps(converse_request["messages"][-1], ensure_ascii=False)


async def test_回答がNovaでも埋め込みがGeminiなら類似度の低い教材をモデルに渡さない(
    gemini_index_conn: IndexConnection, tmp_path: Path
) -> None:
    bedrock = FakeBedrockApi([model_turn("教材には見つかりませんでした。")])

    events = await _post_chat(
        bedrock, FakeGeminiApi([]), gemini_index_conn, tmp_path, "パーセプトロンとは？"
    )

    assert events[-1] == {"type": "finish", "reason": "stop"}
    messages = json.dumps(bedrock.converse_requests[0]["messages"], ensure_ascii=False)
    assert "（関連する教材が見つかりませんでした）" in messages
    assert "block_id" not in messages
