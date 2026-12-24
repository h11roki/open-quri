"""埋め込みの作り直し CLI（scripts/reembed_index.py）のテスト"""

from pathlib import Path
from typing import override

import pytest
from pydantic_ai.exceptions import ModelHTTPError

from scripts import reembed_index as script
from tests.conftest import FakeEmbedder


class _FailingEmbedder(FakeEmbedder):
    def __init__(self, error: Exception):
        super().__init__()
        self._error = error

    @override
    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        raise self._error


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """開発者の .env や環境変数のキーを読まないようにする"""
    monkeypatch.chdir(tmp_path)
    for name in ("LLM_PROVIDER", "EMBEDDING_PROVIDER", "OPENAI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def _use_embedder(monkeypatch: pytest.MonkeyPatch, embedder: FakeEmbedder) -> None:
    monkeypatch.setattr(script, "create_embedder", lambda _: embedder)


class TestReembedIndexScript:
    def test_新しい索引を作り件数と埋め込みモデルを出す(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        index_path: Path,
        tmp_path: Path,
    ) -> None:
        _use_embedder(monkeypatch, FakeEmbedder())
        output = tmp_path / "new.sqlite"

        exit_code = script.main(["--source", str(index_path), "--output", str(output)])

        assert exit_code == 0
        assert output.exists()
        assert "fake-trigram" in capsys.readouterr().out

    def test_APIキーが未設定なら設定方法を示して失敗する(
        self, capsys: pytest.CaptureFixture[str], index_path: Path, tmp_path: Path
    ) -> None:
        output = tmp_path / "new.sqlite"

        exit_code = script.main(["--source", str(index_path), "--output", str(output)])

        assert exit_code == 1
        assert "OPENAI_API_KEY" in capsys.readouterr().err
        assert not output.exists()

    @pytest.mark.usefixtures("isolated_aws")
    def test_埋め込みの提供元の認証だけを求める(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        index_path: Path,
        tmp_path: Path,
    ) -> None:
        monkeypatch.setenv("LLM_PROVIDER", "bedrock")
        monkeypatch.setenv("EMBEDDING_PROVIDER", "gemini")

        exit_code = script.main(
            ["--source", str(index_path), "--output", str(tmp_path / "new.sqlite")]
        )

        err = capsys.readouterr().err
        assert exit_code == 1
        assert "GEMINI_API_KEY" in err
        assert "aws sso login" not in err

    def test_元の索引がなければ案内を出して失敗する(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
    ) -> None:
        _use_embedder(monkeypatch, FakeEmbedder())
        source = tmp_path / "missing.sqlite"

        exit_code = script.main(["--source", str(source), "--output", str(tmp_path / "new.sqlite")])

        assert exit_code == 1
        assert "missing.sqlite" in capsys.readouterr().err

    def test_出力が既にあれば案内を出して失敗する(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], index_path: Path
    ) -> None:
        _use_embedder(monkeypatch, FakeEmbedder())

        exit_code = script.main(["--source", str(index_path), "--output", str(index_path)])

        assert exit_code == 1
        assert "既にあります" in capsys.readouterr().err

    @pytest.mark.parametrize(
        "error",
        [ConnectionError("切れた"), ModelHTTPError(status_code=429, model_name="embedding")],
        ids=["接続", "pydantic-ai の API エラー"],
    )
    def test_埋め込みの途中で失敗したら続きから始められることを示す(
        self,
        error: Exception,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        index_path: Path,
        tmp_path: Path,
    ) -> None:
        _use_embedder(monkeypatch, _FailingEmbedder(error))

        with pytest.raises(type(error)):
            script.main(["--source", str(index_path), "--output", str(tmp_path / "new.sqlite")])

        assert "続きから" in capsys.readouterr().err
