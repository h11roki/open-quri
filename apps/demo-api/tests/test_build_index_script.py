"""索引ビルド CLI（scripts/build_index.py）のテスト"""

from pathlib import Path

import pytest

from scripts.build_index import main


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """開発者の .env や環境変数のキーを読まないようにする"""
    monkeypatch.chdir(tmp_path)
    for name in ("LLM_PROVIDER", "EMBEDDING_PROVIDER", "OPENAI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)


class TestBuildIndexScript:
    def test_GeminiでGEMINI_API_KEYが未設定なら設定方法を示して失敗する(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        materials_dir: Path,
        tmp_path: Path,
    ) -> None:
        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-not-used")
        output = tmp_path / "index.sqlite"

        exit_code = main(["--materials-dir", str(materials_dir), "--output", str(output)])

        assert exit_code == 1
        assert "GEMINI_API_KEY" in capsys.readouterr().err
        assert not output.exists()

    @pytest.mark.usefixtures("isolated_aws")
    def test_埋め込みの提供元の認証だけを求める(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        materials_dir: Path,
        tmp_path: Path,
    ) -> None:
        monkeypatch.setenv("LLM_PROVIDER", "bedrock")
        monkeypatch.setenv("EMBEDDING_PROVIDER", "gemini")
        output = tmp_path / "index.sqlite"

        exit_code = main(["--materials-dir", str(materials_dir), "--output", str(output)])

        err = capsys.readouterr().err
        assert exit_code == 1
        assert "GEMINI_API_KEY" in err
        assert "aws sso login" not in err
        assert "EMBEDDING_PROVIDER（無ければ LLM_PROVIDER）の認証が必要です" in err

    def test_LLM_PROVIDERを指定しなければOPENAI_API_KEYを求める(
        self, capsys: pytest.CaptureFixture[str], materials_dir: Path, tmp_path: Path
    ) -> None:
        exit_code = main(
            ["--materials-dir", str(materials_dir), "--output", str(tmp_path / "index.sqlite")]
        )

        assert exit_code == 1
        assert "OPENAI_API_KEY" in capsys.readouterr().err

    @pytest.mark.usefixtures("isolated_aws")
    def test_BedrockでAWSの認証情報がなければログインの方法を示して失敗する(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        materials_dir: Path,
        tmp_path: Path,
    ) -> None:
        monkeypatch.setenv("LLM_PROVIDER", "bedrock")
        output = tmp_path / "index.sqlite"

        exit_code = main(["--materials-dir", str(materials_dir), "--output", str(output)])

        assert exit_code == 1
        assert "aws sso login" in capsys.readouterr().err
        assert not output.exists()
