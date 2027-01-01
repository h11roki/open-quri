"""AnswerAgent 用モデル生成ファクトリ"""

from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings
from pydantic_ai.usage import UsageLimits

from quri_chat_core.domain.model_policy import ModelPolicy
from quri_chat_core.infrastructure.config import OpenAICredentials, build_openai_provider

DEFAULT_USAGE_LIMITS = UsageLimits(
    request_limit=10,
    # 検索 tool 最大5回を許可する。回答根拠の申告は出力ツールなので、この回数に入らない。
    tool_calls_limit=5,
    total_tokens_limit=250_000,
    per_request_input_tokens_limit=50_000,
)


def create_openai_model(
    policy: ModelPolicy,
    creds: OpenAICredentials,
) -> OpenAIResponsesModel:
    """ModelPolicy から OpenAIResponsesModel を生成する。

    Responses API を使うのは、Chat Completions API では gpt-5.6-luna などのモデルが
    ツールと推論を併用できず、ツールを渡すと 400 で断られるため。matsuolab/quri の
    create_openai_model と同じ理由で同じ API を使う。
    """
    model_settings = None
    if policy.enable_thinking and policy.thinking_effort is not None:
        model_settings = OpenAIResponsesModelSettings(
            openai_reasoning_effort=policy.thinking_effort
        )

    return OpenAIResponsesModel(
        policy.answer_agent_model_name,
        provider=build_openai_provider(creds),
        settings=model_settings,
    )
