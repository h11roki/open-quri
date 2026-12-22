"""Gemini と Bedrock の埋め込みのテスト

SDK はそのまま使い、HTTP だけを差し替えて、API に送る内容と返ってきた埋め込みの扱いを確かめる。
"""

import json

import httpx
from google import genai
from google.genai import types

from src.infrastructure.embeddings import (
    BEDROCK_EMBEDDING_MODEL,
    GEMINI_EMBEDDING_MODEL,
    BedrockEmbedder,
    GeminiEmbedder,
)
from tests.conftest import FakeEmbedder
from tests.fake_bedrock_api import FakeBedrockApi

_BATCH_EMBED_PATH = f"/v1beta/models/{GEMINI_EMBEDDING_MODEL.name}:batchEmbedContents"


class RecordingTransport(httpx.AsyncBaseTransport):
    """batchEmbedContents へのリクエストを記録し、入力と同じ数の埋め込みを返す"""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.path != _BATCH_EMBED_PATH:
            return httpx.Response(404, json={"error": {"code": 404, "message": "not found"}})
        self.requests.append(request)
        requests = json.loads(request.content)["requests"]
        embeddings = [{"values": [float(i), 0.5]} for i, _ in enumerate(requests)]
        return httpx.Response(200, json={"embeddings": embeddings})


def _client(transport: httpx.AsyncBaseTransport) -> genai.Client:
    return genai.Client(
        api_key="fake-gemini-key",
        http_options=types.HttpOptions(
            httpx_async_client=httpx.AsyncClient(transport=transport),
        ),
    )


def _sent_requests(transport: RecordingTransport) -> list[dict]:
    return [r for request in transport.requests for r in json.loads(request.content)["requests"]]


class TestGeminiEmbedder:
    async def test_質問は検索クエリ用として埋め込みモデルと次元数を指定して埋め込む(self) -> None:
        transport = RecordingTransport()
        embedder = GeminiEmbedder(_client(transport))

        vector = await embedder.embed("パーセプトロンとは")

        assert vector == [0.0, 0.5]
        (sent,) = _sent_requests(transport)
        assert sent["model"] == f"models/{GEMINI_EMBEDDING_MODEL.name}"
        assert sent["taskType"] == "RETRIEVAL_QUERY"
        assert sent["outputDimensionality"] == GEMINI_EMBEDDING_MODEL.dimensions

    async def test_教材のチャンクは検索対象の文書として入力順に埋め込む(self) -> None:
        transport = RecordingTransport()
        embedder = GeminiEmbedder(_client(transport))

        vectors = await embedder.embed_batch(["一つ目", "二つ目", "三つ目"])

        assert vectors == [[0.0, 0.5], [1.0, 0.5], [2.0, 0.5]]
        sent = _sent_requests(transport)
        assert [r["content"]["parts"][0]["text"] for r in sent] == ["一つ目", "二つ目", "三つ目"]
        assert {r["taskType"] for r in sent} == {"RETRIEVAL_DOCUMENT"}
        assert {r["outputDimensionality"] for r in sent} == {GEMINI_EMBEDDING_MODEL.dimensions}

    def test_埋め込みの種類はGeminiの埋め込みモデルである(self) -> None:
        embedder = GeminiEmbedder(_client(RecordingTransport()))

        assert embedder.model == GEMINI_EMBEDDING_MODEL
        assert GEMINI_EMBEDDING_MODEL.name == "gemini-embedding-001"


class TestBedrockEmbedder:
    async def test_質問は埋め込みモデルと次元数を指定して埋め込む(self) -> None:
        api = FakeBedrockApi()

        vector = await BedrockEmbedder(api.create_client()).embed("パーセプトロンとは")

        assert vector == await FakeEmbedder(BEDROCK_EMBEDDING_MODEL).embed("パーセプトロンとは")
        assert api.embed_requests == [
            (
                BEDROCK_EMBEDDING_MODEL.name,
                {"inputText": "パーセプトロンとは", "dimensions": 1024, "normalize": True},
            )
        ]

    async def test_教材のチャンクは1件ずつ送り入力順に返す(self) -> None:
        api = FakeBedrockApi()
        texts = ["一つ目のチャンク", "二つ目のチャンク", "三つ目のチャンク"]

        vectors = await BedrockEmbedder(api.create_client()).embed_batch(texts)

        assert vectors == await FakeEmbedder(BEDROCK_EMBEDDING_MODEL).embed_batch(texts)
        assert sorted(body["inputText"] for _, body in api.embed_requests) == sorted(texts)

    def test_埋め込みの種類はTitanの1024次元である(self) -> None:
        embedder = BedrockEmbedder(FakeBedrockApi().create_client())

        assert embedder.model == BEDROCK_EMBEDDING_MODEL
        assert BEDROCK_EMBEDDING_MODEL.name == "amazon.titan-embed-text-v2:0"
        assert BEDROCK_EMBEDDING_MODEL.dimensions == 1024
