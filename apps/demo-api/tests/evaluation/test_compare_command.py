"""compare コマンドの通しテスト: run で保存した結果どうしを比べる"""

from pathlib import Path

import pytest

from evaluation.__main__ import main
from src.config import AgentSettings
from tests.evaluation.conftest import FakeLlmProvider, make_searching_model


def _run(cases_path: Path, run_dir: Path, settings: AgentSettings) -> str:
    exit_code = main(
        ["run", "--cases", str(cases_path), "--output-dir", str(run_dir)],
        settings=settings,
        llm_provider=FakeLlmProvider(make_searching_model()),
    )
    assert exit_code == 0
    return str(run_dir)


def test_同じ答えの実行どうしは検索と出典とトークンと費用の差が0になる(
    cases_path: Path,
    eval_settings: AgentSettings,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = _run(cases_path, tmp_path / "before", eval_settings)
    after = _run(cases_path, tmp_path / "after", eval_settings)
    capsys.readouterr()
    monkeypatch.setenv("LLM_PROVIDER", "設定を読まないことを確かめる誤った値")

    exit_code = main(["compare", "--before", before, "--after", after])

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "| 検索の回数 | 2.0 | 2.0 | +0.0 | +0.0 〜 +0.0 | 2 |" in output
    zero = "+0.0 ポイント"
    assert f"| 出典の再現率 | 0.0% | 0.0% | {zero} | - | 1 |" in output
    assert "| 入力トークン | 150.0 | 150.0 | +0.0 | +0.0 〜 +0.0 | 2 |" in output
    assert "| 1 質問あたりの費用 | $0.00001188 | $0.00001188 | +$0.00000000 |" in output
    assert "| 失敗した質問 | 0 件 | 0 件 |" in output


def test_読めない実行を渡すと案内を出して終了コード1を返す(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = str(tmp_path / "missing")

    assert main(["compare", "--before", missing, "--after", missing]) == 1
    assert "読めません" in capsys.readouterr().err
