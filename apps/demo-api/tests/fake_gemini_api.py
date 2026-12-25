"""Gemini API の HTTP だけを差し替えるテスト部品"""

import json

import httpx
from google import genai
from google.genai import types

from src.infrastructure.embeddings import GEMINI_EMBEDDING_MODEL
from tests.conftest import FakeEmbedder

MODEL_NAME = "gemini-test-model"
_GENERATE_PATH = f"/v1beta/models/{MODEL_NAME}:streamGenerateContent"
_EMBED_PATH = f"/v1beta/models/{GEMINI_EMBEDDING_MODEL.name}:batchEmbedContents"

RATE_LIMITED = httpx.Response(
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

    def create_client(self) -> genai.Client:
        return genai.Client(
            api_key="gemini-fake-key",
            http_options=types.HttpOptions(httpx_async_client=httpx.AsyncClient(transport=self)),
        )

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path == _GENERATE_PATH:
            self.generate_requests.append(body)
            return self._generate_responses.pop(0)
        if request.url.path == _EMBED_PATH:
            self.embed_requests.extend(body["requests"])
            if self._embed_rate_limited:
                return RATE_LIMITED
            texts = [r["content"]["parts"][0]["text"] for r in body["requests"]]
            vectors = await self._embedder.embed_batch(texts)
            return httpx.Response(200, json={"embeddings": [{"values": v} for v in vectors]})
        return httpx.Response(404, json={"error": {"code": 404, "message": "not found"}})
