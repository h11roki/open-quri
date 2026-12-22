"""judge、agreement、run --judge コマンドの通しテスト"""

from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic_ai.models.function import FunctionModel

from evaluation.__main__ import main
from evaluation.agreement import Label
from evaluation.run_store import Grade, load_run
from src.config import AgentSettings
from tests.evaluation.conftest import (
    JUDGE_MODEL_NAME,
    FakeLlmProvider,
    judging_model,
    make_searching_model,
    raise_http_error,
)

JUDGE_ARGS = ["--judge", f"bedrock:{JUDGE_MODEL_NAME}"]


def _judge_provider(grade_of: Callable[[str], Grade] = lambda _: Grade.PASS) -> FakeLlmProvider:
    return FakeLlmProvider(judging_model(grade_of))


@pytest.fixture
def run_dir(cases_path: Path, eval_settings: AgentSettings, tmp_path: Path) -> Path:
    path = tmp_path / "run"
    exit_code = main(
        ["run", "--cases", str(cases_path), "--output-dir", str(path)],
        settings=eval_settings,
        llm_provider=FakeLlmProvider(make_searching_model()),
    )
    assert exit_code == 0
    return path


def test_runにjudgeを付けると測ったあとに採点して表に出す(
    cases_path: Path,
    eval_settings: AgentSettings,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main(
        ["run", "--cases", str(cases_path), "--output-dir", str(tmp_path / "run"), *JUDGE_ARGS],
        settings=eval_settings,
        llm_provider=FakeLlmProvider(make_searching_model()),
        judge_llm_provider=_judge_provider(),
    )

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "| 正答率 | 100.0% |" in output
    assert "| 根拠への忠実さ | 100.0% |" in output
    assert f"採点: bedrock:{JUDGE_MODEL_NAME}" in output


def test_judgeは検索で得た全文を渡して保存した回答を採点し直す(
    run_dir: Path, eval_settings: AgentSettings, capsys: pytest.CaptureFixture[str]
) -> None:
    capsys.readouterr()

    exit_code = main(
        ["judge", str(run_dir), *JUDGE_ARGS],
        settings=eval_settings,
        judge_llm_provider=_judge_provider(
            lambda prompt: Grade.PASS if "講義ノート]" in prompt else Grade.FAIL
        ),
    )

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "| 正答率 | 0.0% |" in output
    assert "| 根拠への忠実さ | 100.0% |" in output


def test_一部だけ採点できなければ件数を出して終了コード1を返す(
    run_dir: Path, eval_settings: AgentSettings, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = main(
        ["judge", str(run_dir), *JUDGE_ARGS],
        settings=eval_settings,
        judge_llm_provider=_judge_provider(_fail_on_key_points),
    )

    assert exit_code == 1
    assert "| 採点できなかった回答 | 1 件 |" in capsys.readouterr().out


def _fail_on_key_points(prompt: str) -> Grade:
    if "<要点>" in prompt:
        raise ConnectionError
    return Grade.PASS


def test_1件も採点できなければ前の採点を残して理由を出す(
    run_dir: Path, eval_settings: AgentSettings, capsys: pytest.CaptureFixture[str]
) -> None:
    main(
        ["judge", str(run_dir), *JUDGE_ARGS],
        settings=eval_settings,
        judge_llm_provider=_judge_provider(),
    )
    before = load_run(run_dir).judgement

    exit_code = main(
        ["judge", str(run_dir), *JUDGE_ARGS],
        settings=eval_settings,
        judge_llm_provider=FakeLlmProvider(
            FunctionModel(raise_http_error, model_name=JUDGE_MODEL_NAME)
        ),
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "429" in captured.err
    assert str(run_dir) in captured.err
    assert "採点: なし" in captured.out.split("保存先")[-2]
    assert load_run(run_dir).judgement == before


def test_1件も採点できなくても測った結果の表は出す(
    cases_path: Path,
    eval_settings: AgentSettings,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main(
        ["run", "--cases", str(cases_path), "--output-dir", str(tmp_path / "run"), *JUDGE_ARGS],
        settings=eval_settings,
        llm_provider=FakeLlmProvider(make_searching_model()),
        judge_llm_provider=FakeLlmProvider(
            FunctionModel(raise_http_error, model_name=JUDGE_MODEL_NAME)
        ),
    )

    output = capsys.readouterr().out
    assert exit_code == 1
    assert "採点: なし" in output
    assert "| 失敗した質問 | 0 件 |" in output


def test_1件も採点できない実行があれば残りの採点をやめ全部の表を出す(
    run_dir: Path,
    cases_path: Path,
    eval_settings: AgentSettings,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    others = [tmp_path / "second", tmp_path / "third"]
    for other in others:
        main(
            ["run", "--cases", str(cases_path), "--output-dir", str(other)],
            settings=eval_settings,
            llm_provider=FakeLlmProvider(make_searching_model()),
        )
    (others[0] / "judgement.json").write_text("{", encoding="utf-8")
    capsys.readouterr()
    prompts: list[str] = []

    def fail_after_first_run(prompt: str) -> Grade:
        prompts.append(prompt)
        if len(prompts) > 4:
            raise ConnectionError
        return Grade.PASS

    exit_code = main(
        ["judge", str(run_dir), *map(str, others), *JUDGE_ARGS],
        settings=eval_settings,
        judge_llm_provider=_judge_provider(fail_after_first_run),
    )

    output = capsys.readouterr().out
    assert exit_code == 1
    assert len(prompts) == 8
    assert output.count("| 正答率 | 100.0% |") == 1
    assert output.count("採点: なし") == 2


def test_壊れた採点は採点し直せる(run_dir: Path, eval_settings: AgentSettings) -> None:
    (run_dir / "judgement.json").write_text("{", encoding="utf-8")

    exit_code = main(
        ["judge", str(run_dir), *JUDGE_ARGS],
        settings=eval_settings,
        judge_llm_provider=_judge_provider(),
    )

    assert exit_code == 0
    assert load_run(run_dir).judgement is not None


def test_測ったときと違う索引では採点しない(
    run_dir: Path,
    eval_settings: AgentSettings,
    index_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with index_path.open("ab") as file:
        file.write(b"\0")

    exit_code = main(
        ["judge", str(run_dir), *JUDGE_ARGS],
        settings=eval_settings,
        judge_llm_provider=_judge_provider(),
    )

    assert exit_code == 1
    assert "違う索引" in capsys.readouterr().err
    assert load_run(run_dir).judgement is None


@pytest.mark.parametrize("judge", ["nova-lite", "unknown:model", "bedrock:"])
def test_採点器の書き方が違えば案内を出して止まる(
    judge: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        main(["judge", "run", "--judge", judge])

    assert "提供元:モデル" in capsys.readouterr().err


def test_採点の設定が足りなければ測る前に止まる(
    cases_path: Path,
    eval_settings: AgentSettings,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main(
        ["run", "--cases", str(cases_path), "--output-dir", str(tmp_path / "run")]
        + ["--judge", "gemini:gemini-flash"],
        settings=eval_settings.model_copy(update={"gemini_api_key": ""}),
        llm_provider=FakeLlmProvider(make_searching_model()),
    )

    assert exit_code == 1
    assert "GEMINI_API_KEY" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


def test_agreementは人との一致と使えるかを表に出す(
    run_dir: Path,
    eval_settings: AgentSettings,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    main(
        ["judge", str(run_dir), *JUDGE_ARGS],
        settings=eval_settings,
        judge_llm_provider=_judge_provider(
            lambda prompt: Grade.FAIL if "<要点>" in prompt else Grade.PASS
        ),
    )
    started_at = load_run(run_dir).manifest.started_at
    labels = tmp_path / "labels.jsonl"
    labels.write_text(
        "".join(
            Label(
                run_started_at=started_at,
                case_id=case_id,
                correctness=correctness,
                faithfulness=Grade.PASS,
            ).model_dump_json()
            + "\n"
            for case_id, correctness in (("perceptron", Grade.FAIL), ("quantum", Grade.PASS))
        ),
        encoding="utf-8",
    )
    capsys.readouterr()

    exit_code = main(["agreement", "--run", str(run_dir), "--labels", str(labels)])

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "| 正答 | 全体 | 2 | 1 | 100.0% | 1.00 | 0 | 使える |" in output
    assert "| 正答 | us.amazon.nova-lite-v1:0 | 2 | 1 | 100.0% | 1.00 | 0 | - |" in output
    assert "| 忠実さ | 全体 | 2 | 0 | - | - | 0 | 使えない |" in output


def test_agreementで読めないラベルは案内を出して終了コード1を返す(
    run_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = str(tmp_path / "missing.jsonl")

    assert main(["agreement", "--run", str(run_dir), "--labels", missing]) == 1
    assert "ラベルを読めません" in capsys.readouterr().err
