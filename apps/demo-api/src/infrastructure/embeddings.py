"""クエリ・索引用の埋め込み生成

OpenAIEmbedder は matsuolab/quri の `infra/s3_vectors/helpers.py` の embed_text と同じモデル・
呼び出しをローカル用に切り出したもの。GeminiEmbedder は、Gemini API の無料枠だけで
demo-api を動かすためのもの。BedrockEmbedder は、AWS のアカウントだけで動かすためのもの。
どれもクエリ埋め込みは利用者自身の認証情報で生成する。
"""

from typing import Literal, Protocol

from botocore.client import BaseClient
from google import genai
from google.genai import types
from openai import AsyncOpenAI
from pydantic_ai.embeddings import EmbeddingSettings
from pydantic_ai.embeddings.bedrock import BedrockEmbeddingModel
from pydantic_ai.embeddings.result import EmbedInputType
from pydantic_ai.providers.bedrock import BedrockProvider

from src.infrastructure.index_db import EmbeddingModel

OPENAI_EMBEDDING_MODEL = EmbeddingModel(name="text-embedding-3-large", dimensions=3072)
# 総当たりのコサイン類似度を Python で計算するため、既定の 3072 次元より小さい 768 次元にする
GEMINI_EMBEDDING_MODEL = EmbeddingModel(name="gemini-embedding-001", dimensions=768)
BEDROCK_EMBEDDING_MODEL = EmbeddingModel(name="amazon.titan-embed-text-v2:0", dimensions=1024)

# 類似度の分布はモデルごとに違うので、値を使い回せない。測っていないモデルは載せない（ADR 0011）
MIN_SIMILARITY = {GEMINI_EMBEDDING_MODEL: 0.68}


class Embedder(Protocol):
    """テキストを埋め込みベクトルに変換するコンポーネントの Protocol"""

    @property
    def model(self) -> EmbeddingModel:
        """生成する埋め込みの種類（索引に記録し、検索時に索引と照合する）"""
        ...

    async def embed(self, text: str) -> list[float]:
        """1 テキストを埋め込みベクトルに変換する"""
        ...

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """複数テキストをまとめて埋め込みベクトルに変換する（索引ビルド用）"""
        ...


class OpenAIEmbedder:
    """OpenAI Embeddings API による Embedder 実装"""

    model = OPENAI_EMBEDDING_MODEL

    def __init__(self, client: AsyncOpenAI):
        self._client = client

    async def embed(self, text: str) -> list[float]:
        resp = await self._client.embeddings.create(input=text, model=self.model.name)
        return resp.data[0].embedding

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        resp = await self._client.embeddings.create(input=texts, model=self.model.name)
        # API は入力順を保証するが、index でソートして明示的に揃える
        return [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]


class GeminiEmbedder:
    """Gemini API（google-genai）による Embedder 実装

    Gemini の埋め込みは用途（task type）で表現が変わるため、質問は検索クエリ用、
    教材のチャンクは検索対象の文書用として埋め込む。
    """

    model = GEMINI_EMBEDDING_MODEL

    def __init__(self, client: genai.Client):
        self._client = client

    async def embed(self, text: str) -> list[float]:
        (vector,) = await self._embed([text], task_type="RETRIEVAL_QUERY")
        return vector

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return await self._embed(texts, task_type="RETRIEVAL_DOCUMENT")

    async def _embed(
        self, texts: list[str], *, task_type: Literal["RETRIEVAL_QUERY", "RETRIEVAL_DOCUMENT"]
    ) -> list[list[float]]:
        resp = await self._client.aio.models.embed_content(
            model=self.model.name,
            contents=texts,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=self.model.dimensions,
            ),
        )
        if resp.embeddings is None:
            raise ValueError("Gemini API の応答に埋め込みが含まれていません")
        return [list(e.values or []) for e in resp.embeddings]


class BedrockEmbedder:
    """Amazon Bedrock の Titan Text Embeddings による Embedder 実装"""

    model = BEDROCK_EMBEDDING_MODEL

    def __init__(self, client: BaseClient):
        self._embedding_model = BedrockEmbeddingModel(
            self.model.name,
            provider=BedrockProvider(bedrock_client=client),
            settings=EmbeddingSettings(dimensions=self.model.dimensions),
        )

    async def embed(self, text: str) -> list[float]:
        (vector,) = await self._embed([text], input_type="query")
        return vector

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return await self._embed(texts, input_type="document")

    async def _embed(self, texts: list[str], *, input_type: EmbedInputType) -> list[list[float]]:
        result = await self._embedding_model.embed(texts, input_type=input_type)
        return [list(vector) for vector in result.embeddings]
