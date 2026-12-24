"""起動時設定検証のテスト"""

import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import ValidationError
from quri_chat_core.domain.value_objects.sequence_id import SequenceId
from quri_chat_core.domain.value_objects.thread_id import ThreadId
from quri_chat_core.infrastructure.trace_record import TraceRecord

from src.config import AgentSettings
from src.infrastructure.embeddings import (
    BEDROCK_EMBEDDING_MODEL,
    GEMINI_EMBEDDING_MODEL,
    OPENAI_EMBEDDING_MODEL,
)
from src.infrastructure.index_builder import build_index
from src.infrastructure.index_db import (
    EmbeddingModel,
    IndexConnection,
    IndexEmbeddingModelMismatchError,
    IndexNotFoundError,
    connect_index,
)
from src.main import build_trace_log, create_app, validate_settings
from tests.conftest import FakeEmbedder


async def _connect_index_built_with(
    model: EmbeddingModel, materials_dir: Path, tmp_path: Path
) -> IndexConnection:
    """model で埋め込んだことにした索引を作って接続する"""
    path = tmp_path / f"{model.name}.sqlite"
    await build_index(materials_dir, path, FakeEmbedder(model))
    return connect_index(path)


@pytest.fixture
def connections() -> Iterator[list[IndexConnection]]:
    opened: list[IndexConnection] = []
    yield opened
    for conn in opened:
        conn.close()


class TestValidateSettings:
    """validate_settings 関数の単体テスト"""

    def test_OPENAI_API_KEY未設定ではRuntimeErrorが発生する(self) -> None:
        settings = AgentSettings(
            openai_api_key="",
            answer_agent_model_name="gpt-4o",
        )
        with pytest.raises(RuntimeError) as exc_info:
            validate_settings(settings)
        assert "OPENAI_API_KEY" in str(exc_info.value)
        assert ".env" in str(exc_info.value)

    def test_ANSWER_AGENT_MODEL_NAME未設定ではRuntimeErrorが発生する(self) -> None:
        settings = AgentSettings(
            openai_api_key="sk-valid-key",
            answer_agent_model_name="",
        )
        with pytest.raises(RuntimeError) as exc_info:
            validate_settings(settings)
        assert "ANSWER_AGENT_MODEL_NAME" in str(exc_info.value)
        assert ".env" in str(exc_info.value)

    def test_両方設定されていれば例外なし(self) -> None:
        settings = AgentSettings(
            openai_api_key="sk-valid-key",
            answer_agent_model_name="gpt-4o",
        )
        validate_settings(settings)  # 例外なし

    def test_LLM_PROVIDERを指定しなければOpenAIを使う(self, monkeypatch) -> None:
        monkeypatch.delenv("LLM_PROVIDER", raising=False)
        assert AgentSettings(_env_file=None).llm_provider == "openai"

    def test_GeminiではGEMINI_API_KEYだけあれば例外なし(self) -> None:
        settings = AgentSettings(
            llm_provider="gemini",
            openai_api_key="",
            gemini_api_key="gemini-valid-key",
            answer_agent_model_name="gemini-3.5-flash-lite",
        )
        validate_settings(settings)  # 例外なし

    def test_GeminiでGEMINI_API_KEY未設定ではRuntimeErrorが発生する(self) -> None:
        settings = AgentSettings(
            llm_provider="gemini",
            openai_api_key="sk-valid-key",
            gemini_api_key="",
            answer_agent_model_name="gemini-3.5-flash-lite",
        )
        with pytest.raises(RuntimeError) as exc_info:
            validate_settings(settings)
        assert "GEMINI_API_KEY" in str(exc_info.value)
        assert "LLM_PROVIDER=gemini" in str(exc_info.value)

    def test_GeminiでANSWER_AGENT_MODEL_NAME未設定ならGeminiのモデル名を例に示す(self) -> None:
        settings = AgentSettings(
            llm_provider="gemini",
            gemini_api_key="gemini-valid-key",
            answer_agent_model_name="",
        )
        with pytest.raises(RuntimeError) as exc_info:
            validate_settings(settings)
        assert "ANSWER_AGENT_MODEL_NAME=<model-name>  # 例: gemini-" in str(exc_info.value)

    def test_BedrockではAPIキーがなくても例外なし(self) -> None:
        settings = AgentSettings(
            llm_provider="bedrock",
            embedding_provider=None,
            openai_api_key="",
            gemini_api_key="",
            answer_agent_model_name="us.amazon.nova-lite-v1:0",
        )
        validate_settings(settings)  # 例外なし

    def test_BedrockでANSWER_AGENT_MODEL_NAME未設定ならNovaのモデル名を例に示す(self) -> None:
        settings = AgentSettings(llm_provider="bedrock", answer_agent_model_name="")
        with pytest.raises(RuntimeError) as exc_info:
            validate_settings(settings)
        assert "ANSWER_AGENT_MODEL_NAME=<model-name>  # 例: us.amazon.nova-lite" in str(
            exc_info.value
        )

    def test_埋め込みだけGeminiならGEMINI_API_KEYを求める設定の名前を示す(self) -> None:
        settings = AgentSettings(
            llm_provider="bedrock",
            embedding_provider="gemini",
            gemini_api_key="",
            answer_agent_model_name="us.amazon.nova-lite-v1:0",
        )
        with pytest.raises(RuntimeError) as exc_info:
            validate_settings(settings)
        assert "GEMINI_API_KEY" in str(exc_info.value)
        assert "（EMBEDDING_PROVIDER=gemini）" in str(exc_info.value)

    def test_回答と埋め込みで提供元が違えば両方のAPIキーを求める(self) -> None:
        settings = AgentSettings(
            llm_provider="openai",
            embedding_provider="gemini",
            openai_api_key="",
            gemini_api_key="gemini-valid-key",
            answer_agent_model_name="gpt-5.4",
        )
        with pytest.raises(RuntimeError, match="OPENAI_API_KEY.*LLM_PROVIDER=openai"):
            validate_settings(settings)

    def test_対応していないEMBEDDING_PROVIDERは設定の読み込みで拒否される(self) -> None:
        with pytest.raises(ValidationError, match="'openai', 'gemini' or 'bedrock'"):
            AgentSettings(embedding_provider="titan")  # type: ignore[arg-type]

    def test_対応していないLLM_PROVIDERは設定の読み込みで拒否される(self) -> None:
        with pytest.raises(ValidationError, match="llm_provider"):
            AgentSettings(llm_provider="anthropic")  # type: ignore[arg-type]


class TestEffectiveEmbeddingProvider:
    """埋め込みの提供元の決まり方"""

    def test_EMBEDDING_PROVIDERがあればその提供元を使う(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("LLM_PROVIDER", "bedrock")
        monkeypatch.setenv("EMBEDDING_PROVIDER", "gemini")

        assert AgentSettings(_env_file=None).effective_embedding_provider == "gemini"

    def test_書かなければLLM_PROVIDERを差し替えた写しでも同じ提供元になる(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """評価の道具は、設定の写しで llm_provider だけを差し替えて採点のモデルを作る"""
        monkeypatch.delenv("EMBEDDING_PROVIDER", raising=False)
        settings = AgentSettings(_env_file=None, llm_provider="gemini")

        copied = settings.model_copy(update={"llm_provider": "bedrock"})

        assert settings.effective_embedding_provider == "gemini"
        assert copied.effective_embedding_provider == "bedrock"


class TestCreateAppStartupValidation:
    """create_app の起動時設定検証テスト"""

    def test_OPENAI_API_KEY未設定では起動に失敗する(self, tmp_path) -> None:
        settings = AgentSettings(
            openai_api_key="",
            answer_agent_model_name="gpt-4o",
            index_db_path=str(tmp_path / "index.sqlite"),
            chat_db_path=str(tmp_path / "chat.sqlite"),
        )
        with pytest.raises(RuntimeError) as exc_info:
            create_app(settings)
        assert "OPENAI_API_KEY" in str(exc_info.value)

    def test_MODEL_NAME未設定では起動に失敗する(self, tmp_path) -> None:
        settings = AgentSettings(
            openai_api_key="sk-valid",
            answer_agent_model_name="",
            index_db_path=str(tmp_path / "index.sqlite"),
            chat_db_path=str(tmp_path / "chat.sqlite"),
        )
        with pytest.raises(RuntimeError) as exc_info:
            create_app(settings)
        assert "ANSWER_AGENT_MODEL_NAME" in str(exc_info.value)

    def test_INDEX_SQLITEが存在しない場合はIndexNotFoundErrorが伝播する(self, tmp_path) -> None:
        settings = AgentSettings(
            openai_api_key="sk-valid",
            answer_agent_model_name="gpt-4o",
            index_db_path=str(tmp_path / "nonexistent.sqlite"),
            chat_db_path=str(tmp_path / "chat.sqlite"),
        )
        with pytest.raises(IndexNotFoundError):
            create_app(settings)

    def test_フェイクエンジンとindex_connを注入すると起動できる(
        self,
        agent_settings: AgentSettings,
        index_conn: IndexConnection,
    ) -> None:
        """fake engine + index_conn があれば OPENAI_API_KEY があれば起動できる。"""
        from tests.conftest import FakeChatEngine

        app = create_app(agent_settings, chat_engine=FakeChatEngine(), index_conn=index_conn)
        assert app is not None


class TestBuildTraceLog:
    """QURI_TRACE / QURI_TRACE_FILE によるトレースの書き出しの切り替え"""

    def test_QURI_TRACE未設定ならトレースを書き出さない(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("QURI_TRACE", raising=False)

        assert build_trace_log(AgentSettings(_env_file=None)) is None

    def test_QURI_TRACE_1ならQURI_TRACE_FILEに書き出す(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        trace_file = tmp_path / "traces.jsonl"
        monkeypatch.setenv("QURI_TRACE", "1")
        monkeypatch.setenv("QURI_TRACE_FILE", str(trace_file))
        record = TraceRecord(
            question="質問",
            model="gpt-5.4",
            system_prompt="指示",
            started_at=datetime(2026, 12, 14, tzinfo=UTC),
            elapsed_s=1.0,
            tool_calls=(),
            answer_basis=None,
            citations=(),
            answer="回答",
            input_tokens=1,
            output_tokens=1,
        )

        trace_log = build_trace_log(AgentSettings(_env_file=None))
        assert trace_log is not None
        trace_log.begin()
        trace_log.receive(record)
        trace_log.complete(thread_id=ThreadId(value=uuid4()), sequence_id=SequenceId(value=uuid4()))

        assert json.loads(trace_file.read_text(encoding="utf-8"))["question"] == "質問"

    def test_QURI_TRACE_FILEの既定はdata_traces_jsonl(self) -> None:
        assert AgentSettings(_env_file=None).quri_trace_file == "data/traces.jsonl"


class TestCreateAppEmbeddingModelCheck:
    """索引と検索の埋め込みモデルの照合（チャットエンジンを組み立てるとき）"""

    async def test_Geminiの埋め込みで作った索引ならGEMINI_API_KEYだけで起動できる(
        self, materials_dir: Path, tmp_path: Path, connections: list[IndexConnection]
    ) -> None:
        conn = await _connect_index_built_with(GEMINI_EMBEDDING_MODEL, materials_dir, tmp_path)
        connections.append(conn)
        settings = AgentSettings(
            llm_provider="gemini",
            openai_api_key="",
            gemini_api_key="gemini-fake-key",
            answer_agent_model_name="gemini-3.5-flash-lite",
            chat_db_path=str(tmp_path / "chat.sqlite"),
        )

        app = create_app(settings, index_conn=conn)

        assert app is not None

    async def test_OpenAIの埋め込みで作った索引はOpenAIのキーで従来どおり起動できる(
        self, materials_dir: Path, tmp_path: Path, connections: list[IndexConnection]
    ) -> None:
        conn = await _connect_index_built_with(OPENAI_EMBEDDING_MODEL, materials_dir, tmp_path)
        connections.append(conn)
        settings = AgentSettings(
            openai_api_key="sk-fake-key",
            answer_agent_model_name="gpt-5.4",
            chat_db_path=str(tmp_path / "chat.sqlite"),
        )

        app = create_app(settings, index_conn=conn)

        assert app is not None

    @pytest.mark.usefixtures("isolated_aws")
    async def test_AWSの認証情報がなければBedrockでは起動に失敗しログインの方法を示す(
        self, materials_dir: Path, tmp_path: Path, connections: list[IndexConnection]
    ) -> None:
        conn = await _connect_index_built_with(BEDROCK_EMBEDDING_MODEL, materials_dir, tmp_path)
        connections.append(conn)
        settings = AgentSettings(
            llm_provider="bedrock",
            answer_agent_model_name="us.amazon.nova-lite-v1:0",
            chat_db_path=str(tmp_path / "chat.sqlite"),
        )

        with pytest.raises(RuntimeError, match="aws sso login"):
            create_app(settings, index_conn=conn)

    async def test_OpenAIの埋め込みで作った索引をGeminiで検索しようとすると起動に失敗する(
        self, materials_dir: Path, tmp_path: Path, connections: list[IndexConnection]
    ) -> None:
        conn = await _connect_index_built_with(OPENAI_EMBEDDING_MODEL, materials_dir, tmp_path)
        connections.append(conn)
        settings = AgentSettings(
            llm_provider="gemini",
            gemini_api_key="gemini-fake-key",
            answer_agent_model_name="gemini-3.5-flash-lite",
            chat_db_path=str(tmp_path / "chat.sqlite"),
        )

        with pytest.raises(IndexEmbeddingModelMismatchError) as exc_info:
            create_app(settings, index_conn=conn)

        assert exc_info.value.found == OPENAI_EMBEDDING_MODEL
        assert exc_info.value.expected == GEMINI_EMBEDDING_MODEL

    @pytest.mark.usefixtures("isolated_aws")
    async def test_Geminiの埋め込みで作った索引でもEMBEDDING_PROVIDERを指定すればBedrockで起動できる(
        self,
        materials_dir: Path,
        tmp_path: Path,
        connections: list[IndexConnection],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "fake")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "fake")
        conn = await _connect_index_built_with(GEMINI_EMBEDDING_MODEL, materials_dir, tmp_path)
        connections.append(conn)
        settings = AgentSettings(
            llm_provider="bedrock",
            embedding_provider=None,
            gemini_api_key="gemini-fake-key",
            answer_agent_model_name="us.amazon.nova-lite-v1:0",
            chat_db_path=str(tmp_path / "chat.sqlite"),
        )

        with pytest.raises(IndexEmbeddingModelMismatchError):
            create_app(settings, index_conn=conn)
        app = create_app(
            settings.model_copy(update={"embedding_provider": "gemini"}), index_conn=conn
        )

        assert app is not None
