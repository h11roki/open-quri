"""スレッド API エンドポイントのテスト"""

import pytest
from httpx import AsyncClient


class TestListThreads:
    """GET /v1/threads"""

    async def test_スレッドが空のときは空リストを返す(self, client: AsyncClient) -> None:
        response = await client.get("/v1/threads")
        assert response.status_code == 200
        data = response.json()
        assert data["threads"] == []

    async def test_チャット後はスレッドが返る(self, client: AsyncClient) -> None:
        # チャットでスレッドを作成する
        await client.post(
            "/v1/chat",
            json={"message": "テスト", "request_token": "550e8400-e29b-41d4-a716-446655440000"},
        )
        response = await client.get("/v1/threads")
        assert response.status_code == 200
        data = response.json()
        assert len(data["threads"]) == 1
        thread = data["threads"][0]
        assert "id" in thread
        assert "title" in thread
        assert "message_count" in thread
        assert "last_message_at" in thread

    async def test_limitを指定すると件数が絞られる(self, client: AsyncClient) -> None:
        for i in range(3):
            await client.post(
                "/v1/chat",
                json={
                    "message": f"テスト{i}",
                    "request_token": f"550e8400-e29b-41d4-a716-44665544000{i}",
                },
            )

        response = await client.get("/v1/threads", params={"limit": 2})

        assert response.status_code == 200
        assert len(response.json()["threads"]) == 2

    async def test_limit0は422を返す(self, client: AsyncClient) -> None:
        response = await client.get("/v1/threads", params={"limit": 0})
        assert response.status_code == 422


class TestGetThread:
    """GET /v1/threads/{thread_id}"""

    async def test_存在しないスレッドは404を返す(self, client: AsyncClient) -> None:
        response = await client.get("/v1/threads/00000000-0000-0000-0000-000000000000")
        assert response.status_code == 404

    async def test_チャット後はスレッドの詳細が返る(self, client: AsyncClient) -> None:
        # チャットでスレッドを作成する
        sse_response = await client.post(
            "/v1/chat",
            json={"message": "テスト質問", "request_token": "550e8400-e29b-41d4-a716-446655440000"},
        )
        assert sse_response.status_code == 200

        # SSE から thread_id を取得する
        from tests.conftest import parse_sse_events

        events = parse_sse_events(sse_response.text)
        data_thread_event = next(e for e in events if e.get("type") == "data-thread")
        thread_id = data_thread_event["data"]["threadId"]

        # スレッド詳細を取得する
        response = await client.get(f"/v1/threads/{thread_id}")
        assert response.status_code == 200
        data = response.json()
        assert data["id"] == thread_id
        assert "messages" in data
        assert len(data["messages"]) == 2  # user + assistant
        roles = [m["role"] for m in data["messages"]]
        assert "user" in roles
        assert "assistant" in roles


class TestPatchThread:
    """PATCH /v1/threads/{thread_id}"""

    async def test_存在しないスレッドのPATCHは404を返す(self, client: AsyncClient) -> None:
        response = await client.patch(
            "/v1/threads/00000000-0000-0000-0000-000000000000",
            json={"scope": None},
        )
        assert response.status_code == 404

    async def test_スコープを変更できる(self, client: AsyncClient) -> None:
        # チャットでスレッドを作成する
        sse_response = await client.post(
            "/v1/chat",
            json={
                "message": "スコープテスト",
                "request_token": "550e8400-e29b-41d4-a716-446655440001",
            },
        )
        from tests.conftest import parse_sse_events

        events = parse_sse_events(sse_response.text)
        data_thread_event = next(e for e in events if e.get("type") == "data-thread")
        thread_id = data_thread_event["data"]["threadId"]

        # スコープを設定する
        patch_response = await client.patch(
            f"/v1/threads/{thread_id}",
            json={"scope": {"type": "course", "course_slug": "ml-basics"}},
        )
        assert patch_response.status_code == 204

    async def _create_thread(self, client: AsyncClient, message: str, token: str) -> str:
        from tests.conftest import parse_sse_events

        sse_response = await client.post(
            "/v1/chat",
            json={"message": message, "request_token": token},
        )
        events = parse_sse_events(sse_response.text)
        return str(next(e for e in events if e.get("type") == "data-thread")["data"]["threadId"])

    async def _get_thread(self, client: AsyncClient, thread_id: str) -> dict[str, object]:
        response = await client.get(f"/v1/threads/{thread_id}")
        assert response.status_code == 200
        return dict(response.json())

    async def test_タイトルを変更できる(self, client: AsyncClient) -> None:
        thread_id = await self._create_thread(
            client, "タイトル変更テスト", "550e8400-e29b-41d4-a716-446655440002"
        )

        response = await client.patch(f"/v1/threads/{thread_id}", json={"title": "注意機構のメモ"})

        assert response.status_code == 204
        assert (await self._get_thread(client, thread_id))["title"] == "注意機構のメモ"

    async def test_タイトルだけ送ってもスコープは変わらない(self, client: AsyncClient) -> None:
        thread_id = await self._create_thread(
            client, "部分更新テスト", "550e8400-e29b-41d4-a716-446655440003"
        )
        await client.patch(
            f"/v1/threads/{thread_id}",
            json={"scope": {"type": "course", "course_slug": "ml-basics"}},
        )

        await client.patch(f"/v1/threads/{thread_id}", json={"title": "名前だけ変える"})

        thread = await self._get_thread(client, thread_id)
        assert thread["scope"] == {"type": "course", "course_slug": "ml-basics"}
        assert thread["title"] == "名前だけ変える"

    async def test_タイトルの前後の空白は落として保存する(self, client: AsyncClient) -> None:
        thread_id = await self._create_thread(
            client, "空白テスト", "550e8400-e29b-41d4-a716-446655440004"
        )

        response = await client.patch(f"/v1/threads/{thread_id}", json={"title": "  余白つき  "})

        assert response.status_code == 204
        assert (await self._get_thread(client, thread_id))["title"] == "余白つき"

    async def test_100文字ちょうどのタイトルは保存できる(self, client: AsyncClient) -> None:
        thread_id = await self._create_thread(
            client, "境界値テスト", "550e8400-e29b-41d4-a716-446655440010"
        )

        response = await client.patch(f"/v1/threads/{thread_id}", json={"title": "😀" * 100})

        assert response.status_code == 204
        assert (await self._get_thread(client, thread_id))["title"] == "😀" * 100

    async def test_空白だけのタイトルは422を返す(self, client: AsyncClient) -> None:
        thread_id = await self._create_thread(
            client, "空タイトルテスト", "550e8400-e29b-41d4-a716-446655440005"
        )

        response = await client.patch(f"/v1/threads/{thread_id}", json={"title": "   "})

        assert response.status_code == 422

    async def test_100文字を超えるタイトルは422を返す(self, client: AsyncClient) -> None:
        thread_id = await self._create_thread(
            client, "長さテスト", "550e8400-e29b-41d4-a716-446655440006"
        )

        response = await client.patch(f"/v1/threads/{thread_id}", json={"title": "あ" * 101})

        assert response.status_code == 422
        assert isinstance(response.json()["detail"], str)

    async def test_型が不正なタイトルの422も文字列detailを返す(self, client: AsyncClient) -> None:
        thread_id = await self._create_thread(
            client, "型エラーテスト", "550e8400-e29b-41d4-a716-446655440011"
        )

        response = await client.patch(f"/v1/threads/{thread_id}", json={"title": 123})

        assert response.status_code == 422
        assert isinstance(response.json()["detail"], str)

    async def test_タイトルのnullは422を返す(self, client: AsyncClient) -> None:
        thread_id = await self._create_thread(
            client, "nullタイトルテスト", "550e8400-e29b-41d4-a716-446655440008"
        )

        response = await client.patch(f"/v1/threads/{thread_id}", json={"title": None})

        assert response.status_code == 422

    async def test_更新項目が空なら422を返す(self, client: AsyncClient) -> None:
        thread_id = await self._create_thread(
            client, "空更新テスト", "550e8400-e29b-41d4-a716-446655440009"
        )

        response = await client.patch(f"/v1/threads/{thread_id}", json={})

        assert response.status_code == 422

    async def test_未定義の更新項目は422を返す(self, client: AsyncClient) -> None:
        thread_id = await self._create_thread(
            client, "未定義項目テスト", "550e8400-e29b-41d4-a716-446655440010"
        )

        response = await client.patch(f"/v1/threads/{thread_id}", json={"unknown": "value"})

        assert response.status_code == 422

    async def test_スコープとタイトルを一度に変更できる(self, client: AsyncClient) -> None:
        thread_id = await self._create_thread(
            client, "複数項目更新テスト", "550e8400-e29b-41d4-a716-446655440011"
        )

        response = await client.patch(
            f"/v1/threads/{thread_id}",
            json={
                "scope": {"type": "course", "course_slug": "ml-basics"},
                "title": "まとめて変更",
            },
        )

        assert response.status_code == 204
        thread = await self._get_thread(client, thread_id)
        assert thread["scope"] == {"type": "course", "course_slug": "ml-basics"}
        assert thread["title"] == "まとめて変更"

    async def test_scopeにnullを送るとスコープが解除される(self, client: AsyncClient) -> None:
        thread_id = await self._create_thread(
            client, "スコープ解除テスト", "550e8400-e29b-41d4-a716-446655440007"
        )
        await client.patch(
            f"/v1/threads/{thread_id}",
            json={"scope": {"type": "course", "course_slug": "ml-basics"}},
        )

        response = await client.patch(f"/v1/threads/{thread_id}", json={"scope": None})

        assert response.status_code == 204
        assert (await self._get_thread(client, thread_id))["scope"] is None


async def test_論文参照を送信してスレッド詳細から読み戻せる(client: AsyncClient) -> None:
    reference = {"type": "paper", "paper_id": "550e8400-e29b-41d4-a716-446655440021"}
    response = await client.post(
        "/v1/chat",
        json={
            "message": "論文についての質問",
            "request_token": "550e8400-e29b-41d4-a716-446655440001",
            "references": [reference],
        },
    )
    assert response.status_code == 200
    threads = (await client.get("/v1/threads")).json()["threads"]
    detail = await client.get(f"/v1/threads/{threads[0]['id']}")
    assert detail.status_code == 200
    user_message = next(
        message for message in detail.json()["messages"] if message["role"] == "user"
    )
    assert user_message["references"] == [reference]


@pytest.mark.parametrize(
    "reference",
    [
        {"type": "paper", "paper_id": "not-a-uuid"},
        {"type": "paper", "paper_key": "arxiv:2401.00001", "catalog_revision": "legacy"},
        {
            "type": "paper",
            "paper_id": "550e8400-e29b-41d4-a716-446655440021",
            "paper_key": "legacy",
        },
    ],
)
async def test_不正な論文参照は422を返す(client: AsyncClient, reference: dict[str, str]) -> None:
    response = await client.post(
        "/v1/chat",
        json={
            "message": "質問",
            "request_token": "550e8400-e29b-41d4-a716-446655440001",
            "references": [reference],
        },
    )
    assert response.status_code == 422
