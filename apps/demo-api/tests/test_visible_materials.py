"""公開の教材だけが画面に届き、モデルには検索で返った教材が全部届くことのテスト"""

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from src.config import AgentSettings
from src.infrastructure.catalog_query_service import CatalogQueryService
from src.infrastructure.embeddings import BEDROCK_EMBEDDING_MODEL
from src.infrastructure.index_builder import build_index
from src.infrastructure.index_db import IndexConnection, connect_index
from src.infrastructure.llm_provider import BedrockLlmProvider
from src.main import create_app
from src.presentation.material_files import MaterialFiles
from tests.conftest import HIDDEN_TEXT, FakeEmbedder, parse_sse_events
from tests.fake_bedrock_api import FakeBedrockApi, model_turn

_NO_VISIBLE_MATERIAL = "（表示できる教材はありませんでした）"
_HIDDEN_ONLY_QUERY = "シークレットキーワード"


@dataclass(frozen=True)
class _Screen:
    """チャットを 1 往復したあとのアプリと、画面に届いたイベント"""

    client: AsyncClient
    app: FastAPI
    api: FakeBedrockApi
    chat_body: str
    thread_id: str

    @property
    def search_results(self) -> list[str]:
        return [
            event["output"]["result"]
            for event in parse_sse_events(self.chat_body)
            if event["type"] == "tool-output-available"
        ]


@pytest.fixture
async def index(materials_dir: Path, tmp_path: Path) -> AsyncIterator[IndexConnection]:
    path = tmp_path / "bedrock-index.sqlite"
    await build_index(materials_dir, path, FakeEmbedder(BEDROCK_EMBEDDING_MODEL))
    conn = connect_index(path)
    yield conn
    conn.close()


@pytest.fixture
async def screen(
    index: IndexConnection, materials_dir: Path, tmp_path: Path
) -> AsyncIterator[_Screen]:
    api = FakeBedrockApi(
        [
            model_turn(tool=("keyword_search", {"query": _HIDDEN_ONLY_QUERY})),
            model_turn("回答です。", tool=("record_answer_basis", {"answer_type": "mixed"})),
        ]
    )
    settings = AgentSettings(
        llm_provider="bedrock",
        answer_agent_model_name="us.amazon.nova-lite-v1:0",
        chat_db_path=str(tmp_path / "chat.sqlite"),
        materials_dir=str(materials_dir),
        quri_trace=True,
        quri_trace_file=str(tmp_path / "traces.jsonl"),
    )
    app = create_app(
        settings, index_conn=index, llm_provider=BedrockLlmProvider(api.create_client())
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
        chat = await client.post(
            "/v1/chat", json={"message": "パーセプトロンとは？", "request_token": str(uuid4())}
        )
        thread_id = next(
            event["data"]["threadId"]
            for event in parse_sse_events(chat.text)
            if event["type"] == "data-thread"
        )
        yield _Screen(client, app, api, chat.text, thread_id)


def _material(index: IndexConnection, file_name: str) -> dict[str, str]:
    row = index.execute_one(
        "SELECT m.id, m.title, m.file_name, b.id AS block_id "
        "FROM materials m JOIN blocks b ON b.material_id = m.id WHERE m.file_name = ?",
        (file_name,),
    )
    assert row is not None
    return dict(row)


def _get_paths(app: FastAPI, index: IndexConnection, thread_id: str) -> list[str]:
    """アプリの全部の GET の、あり得るパス。経路を足すと、このテストの対象にも入る"""
    values = {
        "course_slug": [row["slug"] for row in index.execute("SELECT slug FROM courses")],
        "lecture_slug": [row["slug"] for row in index.execute("SELECT slug FROM lectures")],
        "material_id": [row["id"] for row in index.execute("SELECT id FROM materials")],
        "thread_id": [thread_id],
        "session_id": [str(uuid4())],
    }
    paths: list[str] = []
    for template, operations in app.openapi()["paths"].items():
        if "get" not in operations:
            continue
        names = [name for name in values if f"{{{name}}}" in template]
        for combination in product(*(values[name] for name in names)):
            path = template.format(**dict(zip(names, combination, strict=True)))
            paths += [path, f"{path}?visible=true", f"{path}?visible=false"]
    return paths


class TestScreen:
    async def test_どの応答にも公開の教材だけが届く(
        self, screen: _Screen, index: IndexConnection, materials_dir: Path
    ) -> None:
        hidden = _material(index, "draft.txt")
        paths = _get_paths(screen.app, index, screen.thread_id)
        paths += [f"/static/materials/{path.name}" for path in materials_dir.iterdir()]

        bodies = {"/v1/chat": screen.chat_body}
        for path in paths:
            bodies[path] = (await screen.client.get(path)).text

        marks = (HIDDEN_TEXT, *hidden.values())
        assert len(bodies) > len(marks)
        assert [
            (path, mark)
            for path, body in bodies.items()
            for mark in marks
            if mark in body and mark not in path
        ] == []

    async def test_公開の教材は一覧と詳細とファイルが届く(
        self, screen: _Screen, index: IndexConnection
    ) -> None:
        visible = _material(index, "nn.txt")

        for path in (
            "/v1/courses/ml-basics/lectures/nn/materials",
            "/v1/courses/ml-basics/materials",
        ):
            materials = (await screen.client.get(path)).json()
            assert visible["id"] in [material["id"] for material in materials]
            assert all(material["visible"] for material in materials)
        detail = await screen.client.get(f"/v1/materials/{visible['id']}")
        assert detail.json()["title"] == visible["title"]
        file = await screen.client.get("/static/materials/nn.txt")
        assert file.status_code == 200
        assert "パーセプトロン" in file.text

    async def test_公開でない教材は無い教材と同じ404になる(
        self, screen: _Screen, index: IndexConnection
    ) -> None:
        hidden = _material(index, "draft.txt")

        for path in (f"/v1/materials/{hidden['id']}", f"/v1/materials/{uuid4()}"):
            assert (await screen.client.get(path)).status_code == 404
        for name in (hidden["file_name"], "nothing.txt"):
            assert (await screen.client.get(f"/static/materials/{name}")).status_code == 404

    @pytest.mark.parametrize("file_name", ["./nn.txt", "part//nn.txt"])
    async def test_索引の名前の書き方によらず公開の教材のファイルが届く(
        self, materials_dir: Path, tmp_path: Path, file_name: str
    ) -> None:
        (materials_dir / "part").mkdir()
        (materials_dir / "part/nn.txt").write_text("分冊の本文。", encoding="utf-8")
        manifest = materials_dir / "manifest.json"
        manifest.write_text(
            manifest.read_text(encoding="utf-8").replace('"nn.txt"', f'"{file_name}"'),
            encoding="utf-8",
        )
        path = tmp_path / "renamed-index.sqlite"
        await build_index(materials_dir, path, FakeEmbedder(BEDROCK_EMBEDDING_MODEL))
        conn = connect_index(path)
        app = FastAPI()
        app.mount(
            "/",
            MaterialFiles(
                directory=materials_dir,
                catalog=CatalogQueryService(conn, public_base_url="http://localhost"),
            ),
        )

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://localhost"
        ) as client:
            file = await client.get(f"/{file_name}")
        conn.close()

        assert file.status_code == 200
        assert file.text == (materials_dir / file_name).read_text(encoding="utf-8")

    async def test_検索の結果は公開の教材だけになり_無ければそう伝える(
        self, screen: _Screen, index: IndexConnection
    ) -> None:
        mixed, hidden_only = screen.search_results

        assert f"[block_id:{_material(index, 'nn.txt')['block_id']}]" in mixed
        assert hidden_only == _NO_VISIBLE_MATERIAL

    async def test_再取得した会話の検索の結果は_回答したときの画面と同じ(
        self, screen: _Screen
    ) -> None:
        thread = (await screen.client.get(f"/v1/threads/{screen.thread_id}")).json()

        steps = thread["messages"][1]["trace_steps"]
        assert [step["output"]["result"] for step in steps] == screen.search_results


class TestModel:
    async def test_モデルとトレースには検索で返った教材が全部届く(
        self, screen: _Screen, index: IndexConnection, tmp_path: Path
    ) -> None:
        hidden = _material(index, "draft.txt")

        first, second = (
            json.dumps(request["messages"], ensure_ascii=False)
            for request in screen.api.converse_requests
        )
        assert HIDDEN_TEXT in first
        assert second.count(HIDDEN_TEXT) == 2
        assert _NO_VISIBLE_MATERIAL not in second
        trace = json.loads((tmp_path / "traces.jsonl").read_text(encoding="utf-8"))
        assert [
            result["block_id"]
            for call in trace["tool_calls"]
            for result in call["results"]
            if not result["visible"]
        ] == [hidden["block_id"]] * 2
