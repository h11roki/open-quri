"""実行の保存と読み込みのテスト"""

import json
from pathlib import Path

import pytest

from evaluation.run_store import (
    Failed,
    Grade,
    RunJudgement,
    RunStoreError,
    append_result,
    create_run,
    load_measured_run,
    load_run,
    save_judgement,
)
from tests.evaluation.conftest import (
    answerable,
    answered,
    judgement,
    manifest,
    result,
    run,
    unanswerable,
)

CASES = (answerable("a", {1, 2}, {3}), unanswerable("b"))
RESULTS = (
    result(
        "a",
        answered(searches=[[1, 2]], cited=[1], answer="行\u2028区切り\u0085を含む回答"),
        vector=[3],
    ),
    result("b", Failed(reason="ModelHTTPError", request_count=2, failed_search_count=1)),
)


def test_保存した実行を読むと同じ内容に戻る(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "first"

    create_run(run_dir, manifest(), CASES)
    for one in RESULTS:
        append_result(run_dir, one)

    assert load_run(run_dir) == run(CASES, RESULTS)


def test_採点し直すと置き換わり前の採点は番号を付けて全部残る(tmp_path: Path) -> None:
    run_dir = _save_run(tmp_path)
    first = judgement({"a": (Grade.FAIL, None)})
    second = judgement({"a": (Grade.PASS, Grade.UNSURE)})
    third = judgement({"a": (Grade.PASS, Grade.PASS)})

    save_judgement(run_dir, first)
    assert load_run(run_dir).judgement == first
    save_judgement(run_dir, second)
    assert load_run(run_dir).judgement == second
    save_judgement(run_dir, third)
    assert load_run(run_dir).judgement == third
    for name, saved in (("judgement.1.json", first), ("judgement.2.json", second)):
        text = (run_dir / name).read_text(encoding="utf-8")
        assert RunJudgement.model_validate_json(text) == saved


def test_回答が出た質問と採点がそろわない実行を断る(tmp_path: Path) -> None:
    run_dir = _save_run(tmp_path)
    save_judgement(run_dir, judgement({"b": (Grade.PASS, Grade.PASS)}))

    with pytest.raises(RunStoreError, match="一致しません"):
        load_run(run_dir)


def test_壊れた採点があっても測った結果だけなら読める(tmp_path: Path) -> None:
    run_dir = _save_run(tmp_path)
    (run_dir / "judgement.json").write_text('{"judge":', encoding="utf-8")

    with pytest.raises(RunStoreError, match="読めません"):
        load_run(run_dir)
    assert load_measured_run(run_dir) == run(CASES, RESULTS)


def _save_run(tmp_path: Path) -> Path:
    run_dir = tmp_path / "run"
    create_run(run_dir, manifest(), CASES)
    for one in RESULTS:
        append_result(run_dir, one)
    return run_dir


def test_既にあるディレクトリには書かない(tmp_path: Path) -> None:
    with pytest.raises(RunStoreError, match="既にあります"):
        create_run(tmp_path, manifest(), CASES)

    assert list(tmp_path.iterdir()) == []


def test_途中で止まった実行を断る(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    create_run(run_dir, manifest(), CASES)
    append_result(run_dir, RESULTS[0])

    with pytest.raises(RunStoreError, match="質問 2 件に対して結果が 1 件"):
        load_run(run_dir)


def test_実行ではないディレクトリを断る(tmp_path: Path) -> None:
    with pytest.raises(RunStoreError, match="読めません"):
        load_run(tmp_path)


def test_文字コードの違う結果を断る(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    create_run(run_dir, manifest(), CASES)
    (run_dir / "results.jsonl").write_bytes("回答".encode("shift_jis"))

    with pytest.raises(RunStoreError, match="読めません"):
        load_run(run_dir)


def test_温度の欄が無い前の実行も記録なしとして読める(tmp_path: Path) -> None:
    run_dir = _save_run(tmp_path)
    manifest_file = run_dir / "manifest.json"
    fields = json.loads(manifest_file.read_text(encoding="utf-8"))
    del fields["temperature"]
    manifest_file.write_text(json.dumps(fields), encoding="utf-8")

    assert load_run(run_dir).manifest.temperature is None
