"""正答率の内訳のテスト"""

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import pytest

from evaluation.breakdown import (
    CitedWithoutAnswer,
    EvidenceOutcomes,
    PassRate,
    QuestionOutcome,
    break_down,
    count_cited_without_answer,
    question_outcomes,
)
from evaluation.cases import CaseKind, EvalCase
from evaluation.run_store import Answered, Failed, Grade, Run
from tests.evaluation.conftest import (
    answerable,
    answered,
    judgement,
    result,
    run,
    unanswerable,
)

PASS, FAIL, UNSURE = Grade.PASS, Grade.FAIL, Grade.UNSURE
UNANSWERED = Failed(reason="", request_count=1, failed_search_count=0)

type _Graded = tuple[Answered | Failed, Grade | None]


def _run(position: int, cases: Sequence[EvalCase], *graded: _Graded) -> Run:
    """質問の順に、回答と正答の採点を並べた実行"""
    pairs = list(zip(cases, graded, strict=True))
    return run(
        cases,
        [result(case.id, chat) for case, (chat, _) in pairs],
        judgement=judgement(
            {case.id: (grade, PASS) for case, (chat, grade) in pairs if isinstance(chat, Answered)}
        ),
        started_at=datetime(2026, 12, 22, tzinfo=UTC) + timedelta(hours=position),
    )


def _runs(cases: Sequence[EvalCase], *grades_by_run: Sequence[Grade | None]) -> list[Run]:
    return [
        _run(position, cases, *((answered(), grade) for grade in grades))
        for position, grades in enumerate(grades_by_run)
    ]


def test_質問ごとに合格と不合格と回答の失敗と採点できなかった回を別々に数える() -> None:
    cases = [answerable("a", {1})]
    runs = [
        _run(0, cases, (answered(), PASS)),
        _run(1, cases, (answered(), UNSURE)),
        _run(2, cases, (UNANSWERED, None)),
        _run(3, cases, (answered(), None)),
    ]

    assert question_outcomes(runs) == (
        QuestionOutcome(
            case_id="a",
            kind=CaseKind.SINGLE_BLOCK,
            passed_count=1,
            rejected_count=1,
            unanswered_count=1,
            ungraded_count=1,
        ),
    )


@pytest.mark.parametrize(
    ("passed", "rejected", "unanswered", "is_mostly_passed"),
    [(3, 0, 0, True), (2, 1, 0, True), (2, 0, 1, True), (1, 2, 0, False), (1, 0, 1, False)],
)
def test_半分を超える回で合格した質問だけを合格とみなす(
    passed: int, rejected: int, unanswered: int, is_mostly_passed: bool
) -> None:
    outcome = QuestionOutcome(
        case_id="a",
        kind=CaseKind.SINGLE_BLOCK,
        passed_count=passed,
        rejected_count=rejected,
        unanswered_count=unanswered,
        ungraded_count=0,
    )

    assert outcome.is_mostly_passed is is_mostly_passed


def test_正答率を全体と答えの有無と種類ごとに回答の数つきで出す() -> None:
    cases = [answerable("one", {1}), answerable("many", {1}, {2}), unanswerable("none")]

    breakdown = break_down(_runs(cases, (PASS, PASS, FAIL), (PASS, FAIL, FAIL)))

    assert breakdown.overall == PassRate(3, 6, always_passed_question_count=1, question_count=3)
    assert breakdown.overall.rate == 0.5
    assert breakdown.answerable == PassRate(3, 4, always_passed_question_count=1, question_count=2)
    assert breakdown.unanswerable == PassRate(
        0, 2, always_passed_question_count=0, question_count=1
    )
    assert {kind: rate.rate for kind, rate in breakdown.by_kind.items()} == {
        CaseKind.SINGLE_BLOCK: 1.0,
        CaseKind.MULTIPLE_BLOCKS: 0.5,
        CaseKind.NOT_IN_MATERIALS: 0.0,
    }


def test_回答の失敗は不合格に数え採点できなかった質問は外してIDを残す() -> None:
    cases = [answerable("a", {1}), answerable("b", {1})]
    runs = [
        _run(0, cases, (UNANSWERED, None), (answered(), PASS)),
        _run(1, cases, (answered(), PASS), (answered(), None)),
    ]

    breakdown = break_down(runs)

    assert breakdown.ungraded_case_ids == ("b",)
    assert breakdown.overall == PassRate(1, 2, always_passed_question_count=0, question_count=1)


def test_回ごとの正答率と標準偏差と質問を選び直した区間を出す() -> None:
    cases = [answerable("a", {1}), answerable("b", {1})]

    breakdown = break_down(_runs(cases, (PASS, PASS), (PASS, FAIL), (PASS, FAIL)))

    assert breakdown.run_rates == (1.0, 0.5, 0.5)
    assert breakdown.run_rate_stdev == pytest.approx(0.2886751)
    assert breakdown.interval is not None
    assert breakdown.interval.lower == pytest.approx(1 / 3)
    assert breakdown.interval.upper == 1.0


def test_1回か1問だけなら標準偏差と区間を出さない() -> None:
    breakdown = break_down(_runs([answerable("a", {1})], (PASS,)))

    assert breakdown.run_rate_stdev is None
    assert breakdown.interval is None


def test_採点できた質問が無ければ正答率を出さない() -> None:
    breakdown = break_down(_runs([answerable("a", {1})], (None,)))

    assert breakdown.overall.rate is None
    assert breakdown.run_rates == ()
    assert breakdown.interval is None


def test_答えがある質問の回答を正解の根拠がそろったかと正誤で分ける() -> None:
    cases = [answerable(name, {1, 2}, {3}) for name in "abcde"] + [unanswerable("none")]
    complete, partial = answered(searches=[[2], [3]]), answered(searches=[[1]])

    breakdown = break_down(
        [
            _run(
                0,
                cases,
                (complete, PASS),
                (complete, FAIL),
                (partial, PASS),
                (partial, FAIL),
                (UNANSWERED, None),
                (answered(), PASS),
            )
        ]
    )

    assert breakdown.evidence == EvidenceOutcomes(
        found_and_passed=1,
        found_but_rejected=1,
        missed_but_passed=1,
        missed_and_rejected=1,
        unanswered=1,
    )


def test_渡した質問だけで内訳を数える() -> None:
    cases = [answerable("a", {1}), answerable("b", {1})]

    breakdown = break_down(_runs(cases, (PASS, FAIL)), exclude=frozenset({"b"}))

    assert breakdown.overall == PassRate(1, 1, always_passed_question_count=1, question_count=1)
    assert breakdown.evidence == EvidenceOutcomes(0, 0, 1, 0, 0)


def test_答えが無い質問に半分を超える回で出典を付けた質問を採点に頼らず数える() -> None:
    cases = [unanswerable("mostly"), unanswerable("once"), answerable("a", {1})]
    cited, plain = answered(cited=[1]), answered()
    runs = [
        _run(0, cases, (cited, None), (cited, FAIL), (cited, PASS)),
        _run(1, cases, (cited, PASS), (plain, FAIL), (cited, PASS)),
        _run(2, cases, (UNANSWERED, None), (plain, FAIL), (cited, PASS)),
    ]

    assert count_cited_without_answer(runs) == CitedWithoutAnswer(
        case_ids=("mostly",), cited_answer_count=3, answer_count=5, question_count=2
    )
