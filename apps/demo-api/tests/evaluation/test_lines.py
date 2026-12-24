"""合格ラインの判定のテスト"""

import json
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from evaluation.lines import (
    LINE_GOALS,
    AcceptanceLines,
    LineOutcome,
    LineResult,
    LinesError,
    check_lines,
    load_lines,
    measure_side,
)
from evaluation.metrics import Goal
from evaluation.run_store import Failed, Grade, Run
from tests.evaluation.conftest import (
    answerable,
    answered,
    judgement,
    result,
    run,
    unanswerable,
)

PASS, FAIL = Grade.PASS, Grade.FAIL
FAILED = Failed(reason="", request_count=1, failed_search_count=0)
LINES = AcceptanceLines(
    answerable_pass_rate=0.7,
    unanswerable_pass_rate=0.8,
    cited_without_answer_questions=0,
    completed_p95_s=10,
    mean_cost_usd=0.001,
)


def _runs(
    *,
    answerable_grades: Sequence[Grade | Failed | None] = (PASS,) * 10,
    unanswerable_grades: Sequence[Grade | Failed | None] = (PASS,) * 10,
    cited_count: int = 0,
    run_count: int = 3,
    is_judged: bool = True,
    **chat: object,
) -> list[Run]:
    cases = [answerable(f"a{i}", {1}) for i in range(len(answerable_grades))] + [
        unanswerable(f"n{i}") for i in range(len(unanswerable_grades))
    ]
    grades = dict(
        zip([case.id for case in cases], [*answerable_grades, *unanswerable_grades], strict=True)
    )
    return [
        run(
            cases,
            [
                result(
                    case_id,
                    grade
                    if isinstance(grade, Failed)
                    else answered(
                        cited=[1] if case_id in {f"n{i}" for i in range(cited_count)} else [],
                        **chat,
                    ),
                )
                for case_id, grade in grades.items()
            ],
            judgement=judgement(
                {
                    case_id: (grade, PASS)
                    for case_id, grade in grades.items()
                    if not isinstance(grade, Failed)
                }
            )
            if is_judged
            else None,
            started_at=datetime(2026, 12, 22, tzinfo=UTC) + timedelta(hours=position),
        )
        for position in range(run_count)
    ]


def _check(runs: Sequence[Run], *, is_judge_usable: bool = True) -> dict[str, LineResult]:
    results = check_lines(measure_side(runs), LINES, is_judge_usable=is_judge_usable)
    return {one.name: one for one in results}


def test_全部の線を実測と並べて判定する() -> None:
    results = _check(_runs())

    assert {name: one.outcome for name, one in results.items()} == dict.fromkeys(
        AcceptanceLines.model_fields, LineOutcome.MET
    )
    assert results["answerable_pass_rate"].measured == 1.0
    assert results["completed_p95_s"].measured == 3.0
    assert results["mean_cost_usd"].measured == pytest.approx(0.000084)


@pytest.mark.parametrize(
    ("runs", "missed"),
    [
        pytest.param(
            _runs(answerable_grades=[PASS] * 6 + [FAIL] * 4), "answerable_pass_rate", id="正しさ"
        ),
        pytest.param(
            _runs(answerable_grades=[PASS] * 6 + [FAILED] * 4, completed_s=1.0),
            "answerable_pass_rate",
            id="回答の失敗は不合格",
        ),
        pytest.param(
            _runs(unanswerable_grades=[PASS] * 7 + [FAIL] * 3), "unanswerable_pass_rate", id="無い"
        ),
        pytest.param(_runs(cited_count=1), "cited_without_answer_questions", id="出典"),
        pytest.param(_runs(completed_s=10.1), "completed_p95_s", id="時間"),
        pytest.param(_runs(input_tokens=20_000), "mean_cost_usd", id="費用"),
    ],
)
def test_1つの線だけを下回ればその線だけを満たさないとする(runs: list[Run], missed: str) -> None:
    results = _check(runs)

    assert results.pop(missed).outcome is LineOutcome.MISSED
    assert LineOutcome.MISSED not in {one.outcome for one in results.values()}


def test_ちょうど線の値なら満たしたとする() -> None:
    results = _check(
        _runs(
            answerable_grades=[PASS] * 7 + [FAIL] * 3,
            unanswerable_grades=[PASS] * 8 + [FAIL] * 2,
            completed_s=10.0,
        )
    )

    assert {one.outcome for one in results.values()} == {LineOutcome.MET}


@pytest.mark.parametrize("is_judged", [True, False])
def test_採点器が未確認なら正答の線だけを判定しない(is_judged: bool) -> None:
    results = _check(_runs(is_judged=is_judged), is_judge_usable=False)

    assert {name for name, one in results.items() if one.outcome is LineOutcome.MET} == {
        "cited_without_answer_questions",
        "completed_p95_s",
        "mean_cost_usd",
    }
    assert results["answerable_pass_rate"].outcome is LineOutcome.JUDGE_UNCONFIRMED


def test_回が3回に満たなければどの線も判定しない() -> None:
    runs = _runs(run_count=2, cited_count=1)

    assert {one.outcome for one in _check(runs).values()} == {LineOutcome.NOT_ENOUGH_DATA}


@pytest.mark.parametrize(
    ("ungraded_count", "outcome"), [(1, LineOutcome.MET), (2, LineOutcome.NOT_ENOUGH_DATA)]
)
def test_採点できた質問が9割に満たなければ正答の線を判定しない(
    ungraded_count: int, outcome: LineOutcome
) -> None:
    grades = [PASS] * (10 - ungraded_count) + [None] * ungraded_count
    results = _check(_runs(answerable_grades=grades))

    assert results["answerable_pass_rate"].outcome is outcome
    assert results["unanswerable_pass_rate"].outcome is LineOutcome.MET


def test_回答の1割を超えて失敗したら出典と時間と費用を満たしたと言わない() -> None:
    results = _check(_runs(unanswerable_grades=[PASS] * 5 + [FAILED] * 5))

    for name in ("cited_without_answer_questions", "completed_p95_s", "mean_cost_usd"):
        assert results[name].outcome is LineOutcome.NOT_ENOUGH_DATA


def test_失敗が多くても出典を付けた質問があれば満たさないとする() -> None:
    results = _check(_runs(unanswerable_grades=[PASS] * 5 + [FAILED] * 5, cited_count=1))

    assert results["cited_without_answer_questions"].outcome is LineOutcome.MISSED


def test_単価が無いモデルの費用は判定しない() -> None:
    runs = [
        Run(
            manifest=one.manifest.model_copy(update={"model_name": "unknown"}),
            cases=one.cases,
            results=one.results,
            judgement=one.judgement,
        )
        for one in _runs()
    ]

    assert _check(runs)["mean_cost_usd"].outcome is LineOutcome.NOT_ENOUGH_DATA


def test_すべての線に向きがある() -> None:
    assert set(LINE_GOALS) == set(AcceptanceLines.model_fields)
    assert LINE_GOALS["answerable_pass_rate"] is Goal.INCREASE
    assert LINE_GOALS["mean_cost_usd"] is Goal.DECREASE


def test_リポジトリの合格ラインはADRの値と同じ() -> None:
    path = Path(__file__).parents[2] / "evaluation" / "acceptance_lines.json"

    assert load_lines(path) == LINES


@pytest.mark.parametrize(
    "change",
    [{"answerable_pass_rate": None}, {"answerable_pass_rate": 70}, {"extra": 1}],
    ids=["線が無い", "割合でなく百分率", "知らない線"],
)
def test_線が欠けるか形が違うファイルを断る(tmp_path: Path, change: dict[str, object]) -> None:
    fields = LINES.model_dump() | change
    path = tmp_path / "lines.json"
    path.write_text(
        json.dumps({name: value for name, value in fields.items() if value is not None}),
        encoding="utf-8",
    )

    with pytest.raises(LinesError, match="線のファイルを読めません"):
        load_lines(path)
