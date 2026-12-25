"""チャット応答のモデルと、質問と索引の埋め込みの組み立て

チャット応答は LLM_PROVIDER、埋め込みは EMBEDDING_PROVIDER（無ければ LLM_PROVIDER）の提供元で作る。
提供元が 1 つなら、その認証（API キーか AWS の認証情報）だけで動く。Gemini は、講座の演習で受講生が
Google AI Studio の無料枠のキーだけで demo-api を動かせるようにするためのもの。
"""

from collections.abc import Sequence
from typing import Any, Protocol

from botocore.client import BaseClient
from google import genai
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.models import Model
from pydantic_ai.models.bedrock import BedrockConverseModel, BedrockModelSettings
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.bedrock import BedrockProvider
from pydantic_ai.providers.google import GoogleProvider
from quri_chat_core.domain.model_policy import ModelPolicy
from quri_chat_core.infrastructure.agent_factory import create_openai_model
from quri_chat_core.infrastructure.config import OpenAICredentials, build_async_openai_client

from src.config import AgentSettings, LlmProviderName
from src.infrastructure.bedrock_client import create_bedrock_client
from src.infrastructure.embeddings import (
    BedrockEmbedder,
    Embedder,
    GeminiEmbedder,
    OpenAIEmbedder,
)
from src.infrastructure.nova_answer_filter import NovaAnswerFilter


class LlmProvider(Protocol):
    """チャット応答のモデルと、質問と索引の埋め込みを作る"""

    def create_chat_model(self, model_name: str) -> Model:
        """ANSWER_AGENT_MODEL_NAME のモデルを作る"""
        ...

    def create_embedder(self) -> Embedder:
        """検索と索引づくりに使う埋め込みを作る"""
        ...

    def create_chat_capabilities(self) -> Sequence[AbstractCapability[Any]]:
        """create_chat_model のモデルの回答に必要な、チャットエンジンの capability を作る"""
        ...


class OpenAILlmProvider:
    """OpenAI API で応答と埋め込みを作る"""

    def __init__(self, api_key: str):
        self._creds = OpenAICredentials(api_key=api_key)

    def create_chat_model(self, model_name: str) -> Model:
        return create_openai_model(ModelPolicy(answer_agent_model_name=model_name), self._creds)

    def create_embedder(self) -> Embedder:
        return OpenAIEmbedder(client=build_async_openai_client(self._creds))

    def create_chat_capabilities(self) -> Sequence[AbstractCapability[Any]]:
        return []


class GeminiLlmProvider:
    """Gemini API（Google AI Studio のキー）で応答と埋め込みを作る"""

    def __init__(self, client: genai.Client):
        self._client = client

    def create_chat_model(self, model_name: str) -> Model:
        return GoogleModel(model_name, provider=GoogleProvider(client=self._client))

    def create_embedder(self) -> Embedder:
        return GeminiEmbedder(self._client)

    def create_chat_capabilities(self) -> Sequence[AbstractCapability[Any]]:
        return []


class BedrockLlmProvider:
    """Amazon Bedrock（Nova と Titan）で応答と埋め込みを作る"""

    def __init__(self, client: BaseClient):
        self._client = client

    def create_chat_model(self, model_name: str) -> Model:
        return BedrockConverseModel(
            model_name,
            provider=BedrockProvider(bedrock_client=self._client),
            settings=BedrockModelSettings(temperature=0),
        )

    def create_embedder(self) -> Embedder:
        return BedrockEmbedder(self._client)

    def create_chat_capabilities(self) -> Sequence[AbstractCapability[Any]]:
        return [NovaAnswerFilter()]


class CombinedLlmProvider:
    """チャット応答と埋め込みを、別々の提供元に任せる"""

    def __init__(self, *, chat: LlmProvider, embedding: LlmProvider):
        self._chat = chat
        self._embedding = embedding

    def create_chat_model(self, model_name: str) -> Model:
        return self._chat.create_chat_model(model_name)

    def create_embedder(self) -> Embedder:
        return self._embedding.create_embedder()

    def create_chat_capabilities(self) -> Sequence[AbstractCapability[Any]]:
        return self._chat.create_chat_capabilities()


def create_llm_provider(settings: AgentSettings) -> LlmProvider:
    """LLM_PROVIDER と EMBEDDING_PROVIDER に応じた LlmProvider を作る。

    Raises:
        RuntimeError: どちらかの提供元の API キーが未設定か、AWS の認証情報を取得できない場合
    """
    chat = _create_provider(settings.llm_provider, settings)
    if settings.effective_embedding_provider == settings.llm_provider:
        return chat
    return CombinedLlmProvider(
        chat=chat, embedding=_create_provider(settings.effective_embedding_provider, settings)
    )


def create_embedder(settings: AgentSettings) -> Embedder:
    """埋め込みだけを作る。チャット応答の提供元の認証は要らない。

    Raises:
        RuntimeError: 埋め込みの提供元の API キーが未設定か、AWS の認証情報を取得できない場合
    """
    return _create_provider(settings.effective_embedding_provider, settings).create_embedder()


def _create_provider(name: LlmProviderName, settings: AgentSettings) -> LlmProvider:
    match name:
        case "openai":
            return OpenAILlmProvider(settings.require_api_key("openai"))
        case "gemini":
            return GeminiLlmProvider(genai.Client(api_key=settings.require_api_key("gemini")))
        case "bedrock":
            return BedrockLlmProvider(
                create_bedrock_client(profile=settings.aws_profile, region=settings.aws_region)
            )
