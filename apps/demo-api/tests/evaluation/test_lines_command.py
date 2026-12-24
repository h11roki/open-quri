"""合格ラインと一致の記録を使うコマンドの通しテスト"""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from evaluation.__main__ import main
from evaluation.run_store import Grade, Judge, append_result, create_run, save_judgement
from tests.evaluation.conftest import (
    JUDGE,
    answerable,
    answered,
    judgement,
    manifest,
    result,
    unanswerable,
)

CASES = (
    *(answerable(f"a{index}", {1}) for index in range(20)),
    *(unanswerable(f"n{index}") for index in range(20)),
)
STARTED_AT = datetime(2026, 12, 22, tzinfo=UTC)
LINES = Path(__file__).parents[2] / "evaluation" / "acceptance_lines.json"


def _save_runs(
    parent: Path, first: int, *, wrong_count: int = 0, judge: Judge = JUDGE
) -> list[str]:
    """先頭の wrong_count 問の正答が不合格の実行を 3 回分保存する"""
    paths = []
    for position in range(first, first + 3):
        run_dir = parent / f"run{position}"
        create_run(run_dir, manifest(started_at=STARTED_AT + timedelta(hours=position)), CASES)
        for case in CASES:
            append_result(run_dir, result(case.id, answered(searches=[[1]])))
        grades = {
            case.id: (Grade.FAIL if index < wrong_count else Grade.PASS, Grade.PASS)
            for index, case in enumerate(CASES)
        }
        save_judgement(run_dir, judgement(grades, judge=judge))
        paths.append(str(run_dir))
    return paths


def _save_agreement(tmp_path: Path, *, human_fails: int = 5) -> str:
    """人と採点器が、最初の 5 問を不合格としたことにする記録。human_fails で人の数だけを変える"""
    run_dir = tmp_path / "labeled"
    run_dir.mkdir()
    runs = _save_runs(run_dir, 100, wrong_count=5)
    labels = tmp_path / "labels.jsonl"
    labels.write_text(
        "\n".join(
            json.dumps(
                {
                    "run_started_at": (STARTED_AT + timedelta(hours=100)).isoformat(),
                    "case_id": case.id,
                    "correctness": "不合格" if index < human_fails else "合格",
                }
            )
            for index, case in enumerate(CASES)
        ),
        encoding="utf-8",
    )
    path = tmp_path / "agreement.json"
    assert main(["agreement", "--run", *runs, "--labels", str(labels), "--json", str(path)]) == 0
    return str(path)


def _compare(tmp_path: Path, *options: str, after_wrong_count: int = 0) -> int:
    before = _save_runs(tmp_path, 0, wrong_count=10)
    after = _save_runs(tmp_path, 3, wrong_count=after_wrong_count)
    return main(["compare", "--before", *before, "--after", *after, *options])


def test_後の実行が全部の線を満たせば終了コード0を返す(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    agreement = _save_agreement(tmp_path)
    capsys.readouterr()

    exit_code = _compare(tmp_path, "--lines", str(LINES), "--agreement", agreement)

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "| 後だけの、答えがある質問の正答率 | 100.0%（60/60 回答" in output
    assert "人の不合格 5 件（目安の 30 件未満）" in output


def test_線を1つでも満たさなければ終了コード1を返す(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    agreement = _save_agreement(tmp_path)
    capsys.readouterr()

    exit_code = _compare(
        tmp_path, "--lines", str(LINES), "--agreement", agreement, after_wrong_count=9
    )

    assert exit_code == 1
    assert "| 70.0% 以上 | 満たさない |" in capsys.readouterr().out


@pytest.mark.parametrize("human_fails", [None, 20], ids=["記録が無い", "基準に届かない"])
def test_採点器を確かめていなければ正答の線を判定せず終了コード1を返す(
    human_fails: int | None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    agreement = (
        ["--agreement", _save_agreement(tmp_path, human_fails=human_fails)] if human_fails else []
    )
    capsys.readouterr()

    exit_code = _compare(tmp_path, "--lines", str(LINES), *agreement)

    assert exit_code == 1
    assert capsys.readouterr().out.count("判定できない（採点器が未確認）") == 2


def test_線を渡さなければ正答率が下がっても終了コードは変えない(tmp_path: Path) -> None:
    assert _compare(tmp_path, after_wrong_count=30) == 0


def test_違う採点器の一致の記録を断る(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    agreement = Path(_save_agreement(tmp_path))
    fields = json.loads(agreement.read_text(encoding="utf-8"))
    fields["judge"]["prompt_sha256"] = "other"
    agreement.write_text(json.dumps(fields), encoding="utf-8")

    assert _compare(tmp_path, "--agreement", str(agreement)) == 1
    assert "採点器が違います" in capsys.readouterr().err


def test_線の判定と一致を記録に残す(tmp_path: Path) -> None:
    path = tmp_path / "comparison.json"

    _compare(
        tmp_path,
        *("--lines", str(LINES), "--agreement", _save_agreement(tmp_path), "--json", str(path)),
        after_wrong_count=9,
    )

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert {one["name"]: one["outcome"] for one in saved["lines"]} == {
        "answerable_pass_rate": "満たさない",
        "unanswerable_pass_rate": "満たした",
        "cited_without_answer_questions": "満たした",
        "completed_p95_s": "満たした",
        "mean_cost_usd": "満たした",
    }
    assert saved["agreement"]["correctness"]["fail_recall"] == 1.0


@pytest.mark.parametrize("option", ["--lines", "--agreement"])
def test_読めないファイルを渡すと案内を出して終了コード1を返す(
    option: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _compare(tmp_path, option, str(tmp_path / "missing.json")) == 1
    assert "読めません" in capsys.readouterr().err


def test_人が見ていない回答のモデルでは採点器を未確認とする(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    agreement = Path(_save_agreement(tmp_path))
    fields = json.loads(agreement.read_text(encoding="utf-8"))
    agreement.write_text(json.dumps(fields | {"labeled_model_names": ["other"]}), encoding="utf-8")
    capsys.readouterr()

    exit_code = _compare(tmp_path, "--lines", str(LINES), "--agreement", str(agreement))

    output = capsys.readouterr().out
    assert exit_code == 1
    assert "後の回答のモデルには人のラベルが無い" in output
    assert output.count("判定できない（採点器が未確認）") == 2


def test_採点していない実行に一致の記録を渡すと採点を案内する(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    agreement = _save_agreement(tmp_path)
    before, after = _save_runs(tmp_path, 0), _save_runs(tmp_path, 3)
    for run_dir in (*before, *after):
        (Path(run_dir) / "judgement.json").unlink()

    exit_code = main(["compare", "--before", *before, "--after", *after, "--agreement", agreement])

    assert exit_code == 1
    assert "先に judge で採点してください" in capsys.readouterr().err
