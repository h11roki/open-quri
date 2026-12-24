"""AgentSettings - アプリケーション設定"""

from typing import Literal

from pydantic_settings import BaseSettings

ApiKeyProviderName = Literal["openai", "gemini"]
# チャット応答か、質問と索引の埋め込みに使う API の提供元
LlmProviderName = Literal[ApiKeyProviderName, "bedrock"]


class AgentSettings(BaseSettings):
    """アプリケーション設定"""

    llm_provider: LlmProviderName = "openai"
    embedding_provider: LlmProviderName | None = None
    openai_api_key: str = ""
    gemini_api_key: str = ""
    aws_profile: str = ""
    aws_region: str = "us-east-1"
    answer_agent_model_name: str = ""
    index_db_path: str = "data/index.sqlite"
    chat_db_path: str = "data/chat.sqlite"
    materials_dir: str = "data/materials"
    public_base_url: str = "http://localhost:8001"
    cors_origins: str = "http://localhost:5173"
    # 1 にすると、質問ごとに回答までの流れをターミナルと quri_trace_file（JSONL）に書き出す
    quri_trace: bool = False
    quri_trace_file: str = "data/traces.jsonl"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}

    @property
    def effective_embedding_provider(self) -> LlmProviderName:
        """質問と索引の埋め込みの提供元。EMBEDDING_PROVIDER が無ければ LLM_PROVIDER と同じ"""
        return self.embedding_provider or self.llm_provider

    def require_api_key(self, provider: ApiKeyProviderName) -> str:
        """provider の API キーを返す。

        Raises:
            RuntimeError: そのキーが未設定の場合（設定方法を案内する）
        """
        match provider:
            case "openai":
                api_key, env_name, placeholder = self.openai_api_key, "OPENAI_API_KEY", "openai"
            case "gemini":
                api_key, env_name, placeholder = self.gemini_api_key, "GEMINI_API_KEY", "gemini"
        if not api_key:
            setting_name = "LLM_PROVIDER" if provider == self.llm_provider else "EMBEDDING_PROVIDER"
            raise RuntimeError(
                f"{env_name} が設定されていません（{setting_name}={provider}）。\n"
                ".env ファイルに以下を設定してください:\n"
                f"  {env_name}=<your-{placeholder}-api-key>"
            )
        return api_key
