"""LLM_PROVIDER と EMBEDDING_PROVIDER に応じた、チャットモデルと埋め込みの組み立てのテスト"""

from itertools import product
from typing import get_args

import pytest
from pydantic_ai.models.bedrock import BedrockConverseModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.openai import OpenAIResponsesModel

from src.config import AgentSettings, LlmProviderName
from src.infrastructure.embeddings import BedrockEmbedder, GeminiEmbedder, OpenAIEmbedder
from src.infrastructure.llm_provider import create_embedder, create_llm_provider
from src.infrastructure.nova_answer_filter import NovaAnswerFilter

_CHAT_MODEL_TYPES = {
    "openai": OpenAIResponsesModel,
    "gemini": GoogleModel,
    "bedrock": BedrockConverseModel,
}
_CHAT_CAPABILITY_TYPES = {"openai": [], "gemini": [], "bedrock": [NovaAnswerFilter]}
_EMBEDDER_TYPES = {
    "openai": OpenAIEmbedder,
    "gemini": GeminiEmbedder,
    "bedrock": BedrockEmbedder,
}


class TestCreateLlmProvider:
    def test_OpenAIではOpenAIのチャットモデルと埋め込みを使う(self) -> None:
        provider = create_llm_provider(
            AgentSettings(llm_provider="openai", embedding_provider=None, openai_api_key="sk-fake")
        )

        model = provider.create_chat_model("gpt-5.4")

        assert isinstance(model, OpenAIResponsesModel)
        assert model.model_name == "gpt-5.4"
        assert isinstance(provider.create_embedder(), OpenAIEmbedder)
        assert provider.create_chat_capabilities() == []

    def test_GeminiではGeminiのチャットモデルと埋め込みを使う(self) -> None:
        provider = create_llm_provider(
            AgentSettings(
                llm_provider="gemini", embedding_provider=None, gemini_api_key="gemini-fake"
            )
        )

        model = provider.create_chat_model("gemini-3.5-flash-lite")

        assert isinstance(model, GoogleModel)
        assert model.model_name == "gemini-3.5-flash-lite"
        assert isinstance(provider.create_embedder(), GeminiEmbedder)
        assert provider.create_chat_capabilities() == []

    @pytest.mark.usefixtures("isolated_aws")
    def test_BedrockではBedrockのチャットモデルと埋め込みとNovaの回答の整形を使う(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "fake")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "fake")
        provider = create_llm_provider(
            AgentSettings(llm_provider="bedrock", embedding_provider=None)
        )

        model = provider.create_chat_model("us.amazon.nova-lite-v1:0")

        assert isinstance(model, BedrockConverseModel)
        assert model.model_name == "us.amazon.nova-lite-v1:0"
        assert isinstance(provider.create_embedder(), BedrockEmbedder)
        (capability,) = provider.create_chat_capabilities()
        assert isinstance(capability, NovaAnswerFilter)

    @pytest.mark.usefixtures("isolated_aws")
    @pytest.mark.parametrize(
        ("chat", "embedding"), list(product(get_args(LlmProviderName), repeat=2))
    )
    def test_回答はLLM_PROVIDER_埋め込みはEMBEDDING_PROVIDERの提供元で作る(
        self,
        chat: LlmProviderName,
        embedding: LlmProviderName,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "fake")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "fake")
        provider = create_llm_provider(
            AgentSettings(
                llm_provider=chat,
                embedding_provider=embedding,
                openai_api_key="sk-fake",
                gemini_api_key="gemini-fake",
            )
        )

        assert isinstance(provider.create_chat_model("model"), _CHAT_MODEL_TYPES[chat])
        capability_types = [type(one) for one in provider.create_chat_capabilities()]
        assert capability_types == _CHAT_CAPABILITY_TYPES[chat]
        assert isinstance(provider.create_embedder(), _EMBEDDER_TYPES[embedding])


class TestCreateEmbedder:
    @pytest.mark.usefixtures("isolated_aws")
    def test_回答の提供元の認証がなくても埋め込みを作れる(self) -> None:
        embedder = create_embedder(
            AgentSettings(
                llm_provider="bedrock", embedding_provider="gemini", gemini_api_key="gemini-fake"
            )
        )

        assert isinstance(embedder, GeminiEmbedder)

    def test_EMBEDDING_PROVIDERがなければLLM_PROVIDERの埋め込みを作る(self) -> None:
        embedder = create_embedder(
            AgentSettings(
                llm_provider="gemini", embedding_provider=None, gemini_api_key="gemini-fake"
            )
        )

        assert isinstance(embedder, GeminiEmbedder)
