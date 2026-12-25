"""run コマンドの通しテスト: 本物の create_app とチャットエンジンを、API を呼ばずに測る"""

from pathlib import Path

import pytest
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.settings import ModelSettings

from evaluation.__main__ import main
from evaluation.run_store import load_run
from src.config import AgentSettings
from tests.conftest import FakeEmbedder
from tests.evaluation.conftest import SEARCH_QUERY, FakeLlmProvider, make_searching_model


class ChatSearchFailingEmbedder(FakeEmbedder):
    """モデルが選んだ検索語のときだけ失敗する。質問文をそのまま渡す検索は成功する"""

    async def embed(self, text: str) -> list[float]:
        if text == SEARCH_QUERY:
            raise ConnectionError
        return await super().embed(text)


def test_評価セットを渡すと全指標の表が出て結果が保存される(
    cases_path: Path,
    eval_settings: AgentSettings,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_dir = tmp_path / "run"

    exit_code = main(
        ["run", "--cases", str(cases_path), "--output-dir", str(run_dir)],
        settings=eval_settings,
        llm_provider=FakeLlmProvider(make_searching_model()),
    )

    output = capsys.readouterr().out
    assert exit_code == 0
    for label in (
        "根拠の再現率",
        "検索だけの再現率@5(keyword)",
        "検索だけの再現率@5(vector)",
        "検索だけの MRR(vector)",
        "検索の回数",
        "重複の割合",
        "出典の適合率",
        "出典の再現率",
        "申告なしの割合",
        "外された ID の数",
        "答えが無い質問に付いた出典の数",
        "内部の文字が出た回答の割合",
        "画面の最初の文字まで",
        "回答の最初の文字まで",
        "完了まで",
        "LLM への要求の回数",
        "入力トークン",
        "出力トークン",
        "1 質問あたりの費用",
        "失敗した質問",
        "失敗した検索",
    ):
        assert label in output
    assert "--- trace ---" not in output
    run = load_run(run_dir)
    assert [result.case_id for result in run.results] == ["perceptron", "quantum"]
    assert [result.chat.request_count for result in run.results] == [3, 3]


def test_検索が失敗した実行は件数を表に出して終了コード1を返す(
    cases_path: Path,
    eval_settings: AgentSettings,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main(
        ["run", "--cases", str(cases_path), "--output-dir", str(tmp_path / "run")],
        settings=eval_settings,
        llm_provider=FakeLlmProvider(make_searching_model(), ChatSearchFailingEmbedder()),
    )

    assert exit_code == 1
    assert "| 失敗した検索 | 2 件 |" in capsys.readouterr().out


def test_評価セットの形が違うと行番号を示して終了コード1を返す(
    eval_settings: AgentSettings, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    broken = tmp_path / "broken.jsonl"
    broken.write_text('{"id": "a"}\n', encoding="utf-8")

    exit_code = main(
        ["run", "--cases", str(broken), "--output-dir", str(tmp_path / "run")],
        settings=eval_settings,
        llm_provider=FakeLlmProvider(make_searching_model()),
    )

    assert exit_code == 1
    assert "broken.jsonl:1" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


def test_設定が読めなければ案内を出して終了コード1を返す(
    cases_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "unknown")

    assert main(["run", "--cases", str(cases_path)]) == 1
    assert "llm_provider" in capsys.readouterr().err


def test_未コミットの変更があれば測る前に知らせる(
    cases_path: Path,
    eval_settings: AgentSettings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("evaluation.__main__._git", lambda *_args: "changed")

    main(
        ["run", "--cases", str(cases_path), "--output-dir", str(tmp_path / "run")],
        settings=eval_settings,
        llm_provider=FakeLlmProvider(make_searching_model()),
    )

    warning, first_progress = capsys.readouterr().err.split("\n")[:2]
    assert "未コミットの変更" in warning
    assert first_progress.startswith("1/2")


@pytest.mark.parametrize(
    ("model_settings", "expected"), [(ModelSettings(temperature=0), 0.0), (None, "指定なし")]
)
def test_回答のモデルに渡す温度を実行の条件に残す(
    model_settings: ModelSettings | None,
    expected: float | str,
    cases_path: Path,
    eval_settings: AgentSettings,
    tmp_path: Path,
) -> None:
    model = FunctionModel(
        stream_function=make_searching_model().stream_function,
        model_name=eval_settings.answer_agent_model_name,
        settings=model_settings,
    )

    main(
        ["run", "--cases", str(cases_path), "--output-dir", str(tmp_path / "run")],
        settings=eval_settings,
        llm_provider=FakeLlmProvider(model),
    )

    assert load_run(tmp_path / "run").manifest.temperature == expected
