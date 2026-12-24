"""機械が読む記録のテスト"""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from evaluation.agreement import Label, measure_agreement
from evaluation.comparison import compare_runs
from evaluation.record import (
    AgreementRecord,
    ComparisonRecord,
    RecordError,
    load_agreement_record,
    save_record,
)
from evaluation.run_store import Failed, Grade, Run
from tests.evaluation.conftest import (
    JUDGE,
    answerable,
    answered,
    block,
    judgement,
    result,
    run,
    unanswerable,
)

STARTED_AT = datetime(2026, 12, 22, tzinfo=UTC)


def _runs(first: int, grade: Grade) -> list[Run]:
    cases = [
        case.model_copy(update={"question": "質問の文"})
        for case in (answerable("a", {7}, key_points=("要点の文",)), unanswerable("n"))
    ]
    return [
        run(
            cases,
            [
                result("a", answered(answer="回答の文", searches=[[7]], cited=[7])),
                result("n", Failed(reason="失敗の文", request_count=1, failed_search_count=0)),
            ],
            judgement=judgement({"a": (grade, Grade.PASS)}),
            started_at=STARTED_AT + timedelta(hours=first + position),
            citable_evidence=frozenset({block(7)}),
            temperature=0.0,
        )
        for position in range(3)
    ]


def _record() -> ComparisonRecord:
    before, after = _runs(0, Grade.PASS), _runs(3, Grade.FAIL)
    return ComparisonRecord.from_comparison(
        compare_runs(before=before, after=after), before=before, after=after
    )


def test_比較の記録に条件と判定と質問ごとの合格した回数を残す(tmp_path: Path) -> None:
    path = tmp_path / "comparison.json"
    save_record(path, _record())

    saved = json.loads(path.read_text(encoding="utf-8"))
    side = saved["after"]
    assert side["started_at"][0].startswith("2026-12-22T03:00:00")
    assert (side["model_name"], side["temperature"]) == ("us.amazon.nova-lite-v1:0", 0.0)
    assert (side["index_sha256"], side["cases_sha256"]) == ("index", "cases")
    assert side["judge"]["prompt_sha256"] == JUDGE.prompt_sha256
    assert side["failed_question_count"] == 3
    assert side["outcomes"][0] == {
        "case_id": "a",
        "kind": "1 か所で答えられる",
        "passed_count": 0,
        "rejected_count": 3,
        "unanswered_count": 0,
        "ungraded_count": 0,
    }
    assert saved["correctness"]["quality"] == "判定できない"
    assert saved["correctness"]["worsened_case_ids"] == ["a"]
    assert saved["correctness"]["after"]["by_kind"]["1 か所で答えられる"]["rate"] == 0.0
    correctness = next(one for one in saved["metrics"] if one["label"] == "正答率")
    assert correctness["verdict"] == "判定できない"
    assert correctness["before_mean"] == 0.5
    assert saved["lines"] is None


def test_記録に質問と要点と回答と採点の理由とブロックIDを入れない(tmp_path: Path) -> None:
    path = tmp_path / "comparison.json"
    save_record(path, _record())

    text = path.read_text(encoding="utf-8")
    for private in ("質問の文", "要点の文", "回答の文", "理由", "失敗の文", str(block(7))):
        assert private not in text


def test_一致の記録を保存して読むと同じ内容に戻る(tmp_path: Path) -> None:
    labels = [
        Label(run_started_at=STARTED_AT, case_id="a", correctness=Grade.PASS, faithfulness=None)
    ]
    record = AgreementRecord.from_report(measure_agreement(_runs(0, Grade.PASS), labels))
    path = tmp_path / "agreement.json"

    save_record(path, record)

    assert load_agreement_record(path) == record
    assert record.correctness.match_rate == 1.0
    assert record.faithfulness is None
    assert record.labeled_model_names == ("us.amazon.nova-lite-v1:0",)


@pytest.mark.parametrize("content", ["", "{}", '{"judge": 1}'])
def test_読めない一致の記録を断る(tmp_path: Path, content: str) -> None:
    path = tmp_path / "agreement.json"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(RecordError, match="一致の記録を読めません"):
        load_agreement_record(path)


def test_書けない場所を案内する(tmp_path: Path) -> None:
    with pytest.raises(RecordError, match="書けません"):
        save_record(tmp_path / "missing" / "comparison.json", _record())
