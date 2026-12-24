"""前後の実行の比較のテスト"""

from datetime import UTC, datetime, timedelta

import pytest

from evaluation.comparison import (
    ComparisonError,
    MetricComparison,
    Quality,
    QualityVerdict,
    RunsComparison,
    Verdict,
    compare_runs,
)
from evaluation.estimates import Interval
from evaluation.run_store import Failed, Grade, Judge, Run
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

FIRST_ANSWER_TEXT = "回答の最初の文字まで"
FAILED = Failed(reason="", request_count=1, failed_search_count=0)


def _timed_run(position: int, times: dict[str, float | None], **overrides: object) -> Run:
    """質問ごとに、回答の最初の文字までの秒数を決めた実行。None は失敗した質問"""
    return run(
        [unanswerable(case_id) for case_id in times],
        [
            result(case_id, FAILED if time is None else answered(first_answer_text_s=time))
            for case_id, time in times.items()
        ],
        **(
            {"started_at": datetime(2026, 12, 22, tzinfo=UTC) + timedelta(hours=position)}
            | overrides
        ),
    )


def _metric(comparison: RunsComparison, label: str = FIRST_ANSWER_TEXT) -> MetricComparison:
    return next(metric for metric in comparison.metrics if metric.label == label)


def test_質問ごとに実行の平均を取ってから同じ質問どうしの差を取る() -> None:
    comparison = compare_runs(
        before=[_timed_run(0, {"a": 4.0, "b": 10.0}), _timed_run(2, {"a": 6.0, "b": 10.0})],
        after=[_timed_run(1, {"a": 3.0, "b": 8.0}), _timed_run(3, {"a": 3.0, "b": 8.0})],
    )

    paired = _metric(comparison).paired
    assert paired is not None
    assert paired.question_count == 2
    assert paired.before_mean == 7.5
    assert paired.after_mean == 5.5
    assert paired.interval == Interval(lower=-2.0, upper=-2.0)


def test_どれか1回でも値が無い質問は比べずに外し失敗の件数を出す() -> None:
    comparison = compare_runs(
        before=[
            _timed_run(0, {"a": 4.0, "b": 1.0, "c": None}),
            _timed_run(2, {"a": 6.0, "b": None, "c": None}),
        ],
        after=[_timed_run(1, {"a": 3.0, "b": 100.0, "c": 100.0})],
    )

    paired = _metric(comparison).paired
    assert paired is not None
    assert paired.question_count == 1
    assert (paired.before_mean, paired.after_mean) == (5.0, 3.0)
    assert comparison.question_count == 3
    assert comparison.always_answered_question_count == 1
    assert comparison.before.failed_question_count == 3
    assert comparison.after.failed_question_count == 0


def _questions(*times: float | None, count: int = 30) -> dict[str, float | None]:
    """count 件の質問に、times の秒数を順に繰り返して割り当てる"""
    return {f"q{index}": times[index % len(times)] for index in range(count)}


def _before(*times_by_run: dict[str, float | None]) -> list[Run]:
    return [_timed_run(position * 2, times) for position, times in enumerate(times_by_run)]


def _after(*times_by_run: dict[str, float | None]) -> list[Run]:
    return [_timed_run(position * 2 + 1, times) for position, times in enumerate(times_by_run)]


@pytest.mark.parametrize(
    ("after_times", "verdict"),
    [
        pytest.param((4.0,), Verdict.IMPROVED, id="短くなった"),
        pytest.param((6.0,), Verdict.WORSENED, id="長くなった"),
        pytest.param((5.0,), Verdict.NO_EVIDENCE, id="変わらない"),
        pytest.param((1.0, 8.0), Verdict.NO_EVIDENCE, id="短くなったが区間が0をまたぐ"),
        pytest.param((9.0, 2.0), Verdict.NO_EVIDENCE, id="長くなったが区間が0をまたぐ"),
    ],
)
def test_主指標は区間が0をまたがなければ改善か悪化と判定する(
    after_times: tuple[float, ...], verdict: Verdict
) -> None:
    comparison = compare_runs(
        before=_before(*[_questions(5.0)] * 3), after=_after(*[_questions(*after_times)] * 3)
    )

    assert _metric(comparison).verdict is verdict


@pytest.mark.parametrize(
    ("before_times", "after_times"),
    [
        pytest.param((4.0, 6.0, 5.0), (4.0, 4.0, 4.0), id="前の回がぶれた"),
        pytest.param((5.0, 5.0, 5.0), (3.0, 5.0, 4.0), id="後の回がぶれた"),
    ],
)
def test_時間の差が同じ設定の回どうしの差を超えなければ改善と言わない(
    before_times: tuple[float, ...], after_times: tuple[float, ...]
) -> None:
    comparison = compare_runs(
        before=_before(*(_questions(time) for time in before_times)),
        after=_after(*(_questions(time) for time in after_times)),
    )

    metric = _metric(comparison)
    assert metric.paired is not None
    assert metric.paired.interval == Interval(lower=-1.0, upper=-1.0)
    assert metric.verdict is Verdict.NO_EVIDENCE


def test_回どうしの差は前後で比べた質問だけで測る() -> None:
    comparison = compare_runs(
        before=_before(*(_questions(5.0) | {"失敗": time} for time in (5.0, 100.0, 5.0))),
        after=_after(*[_questions(3.0) | {"失敗": None}] * 3),
    )

    assert _metric(comparison).verdict is Verdict.IMPROVED


@pytest.mark.parametrize(
    ("question_count", "compared_count", "required_count", "is_judged"),
    [
        pytest.param(40, 36, 36, True, id="ちょうど9割"),
        pytest.param(40, 35, 36, False, id="9割に満たない"),
        pytest.param(30, 30, 30, True, id="ちょうど30件"),
        pytest.param(30, 29, 30, False, id="9割以上でも30件に満たない"),
        pytest.param(41, 36, 37, False, id="9割の端数は切り上げる"),
    ],
)
def test_比べた質問が評価セットの9割かつ30件に満たなければ主指標を判定しない(
    question_count: int, compared_count: int, required_count: int, is_judged: bool
) -> None:
    all_answered = _questions(5.0, count=question_count)
    some_failed = all_answered | dict.fromkeys(list(all_answered)[compared_count:])

    comparison = compare_runs(
        before=_before(all_answered, some_failed, all_answered),
        after=_after(*[_questions(1.0, count=question_count)] * 3),
    )

    time, cost = _metric(comparison), _metric(comparison, "1 質問あたりの費用")
    assert time.paired is not None
    assert time.paired.question_count == compared_count
    assert comparison.required_question_count == required_count
    assert time.verdict is (Verdict.IMPROVED if is_judged else Verdict.UNDECIDABLE)
    assert cost.verdict is (Verdict.NO_EVIDENCE if is_judged else Verdict.UNDECIDABLE)


@pytest.mark.parametrize(("before_count", "after_count"), [(2, 3), (3, 2)])
def test_前後のどちらかが3回に満たなければ主指標を判定しない(
    before_count: int, after_count: int
) -> None:
    comparison = compare_runs(
        before=_before(*[_questions(5.0)] * before_count),
        after=_after(*[_questions(1.0)] * after_count),
    )

    assert _metric(comparison).verdict is Verdict.UNDECIDABLE
    assert _metric(comparison, "1 質問あたりの費用").verdict is Verdict.UNDECIDABLE


def test_比べられる質問が1件以下なら区間を出さず判定しない() -> None:
    one = _metric(compare_runs(before=_before(*[{"a": 5.0}] * 3), after=_after(*[{"a": 1.0}] * 3)))
    none = _metric(
        compare_runs(before=_before(*[{"a": None}] * 3), after=_after(*[{"a": 1.0}] * 3))
    )

    assert one.paired is not None
    assert one.paired.interval is None
    assert one.verdict is Verdict.UNDECIDABLE
    assert none.paired is None
    assert none.verdict is Verdict.UNDECIDABLE


def test_主指標でない指標は判定の対象にしない() -> None:
    comparison = compare_runs(before=_before({"a": 5.0}), after=_after({"a": 1.0}))

    judged = {
        metric.label for metric in comparison.metrics if metric.verdict is not Verdict.NOT_PRIMARY
    }
    assert judged == {FIRST_ANSWER_TEXT, "1 質問あたりの費用"}


def test_未コミットの変更がある実行を同じ側に並べると断る() -> None:
    changed = [_timed_run(i, {"a": 1.0}, uncommitted_changes=True) for i in (0, 2)]
    after = _after({"a": 1.0})

    with pytest.raises(ComparisonError, match="未コミット"):
        compare_runs(before=changed, after=after)
    assert compare_runs(before=changed[:1], after=after).before.run_count == 1


def test_出典の再現率は前後の両方で出典に出せる正解だけで比べる() -> None:
    cases = [answerable("a", {1, 2}, {3})]
    before = run(
        cases,
        [result("a", answered(cited=[1, 2]))],
        citable_evidence=frozenset({block(1), block(2), block(3)}),
    )
    after = run(
        cases,
        [result("a", answered(cited=[1]))],
        citable_evidence=frozenset({block(1)}),
        started_at=datetime(2026, 12, 23, tzinfo=UTC),
    )

    paired = _metric(compare_runs(before=[before], after=[after]), "出典の再現率").paired

    assert paired is not None
    assert (paired.before_mean, paired.after_mean) == (1.0, 1.0)


def test_後で出典に出せなくなった正解は前の再現率にも数えない() -> None:
    cases = [answerable("a", {1, 2})]
    before = run(
        cases,
        [result("a", answered(cited=[2]))],
        citable_evidence=frozenset({block(1), block(2)}),
    )
    after = run(
        cases,
        [result("a", answered(cited=[]))],
        citable_evidence=frozenset({block(1)}),
        started_at=datetime(2026, 12, 23, tzinfo=UTC),
    )

    paired = _metric(compare_runs(before=[before], after=[after]), "出典の再現率").paired

    assert paired is not None
    assert (paired.before_mean, paired.after_mean) == (0.0, 0.0)


def test_違う評価セットの実行を断る() -> None:
    with pytest.raises(ComparisonError, match="評価セット"):
        compare_runs(before=[_timed_run(0, {"a": 1.0})], after=[_timed_run(1, {"b": 1.0})])


@pytest.mark.parametrize(
    "changed",
    [
        {"git_commit": "f" * 16},
        {"model_name": "us.amazon.nova-micro-v1:0"},
        {"index_sha256": "other"},
    ],
)
def test_同じ側に条件の違う実行が混ざっていれば断る(changed: dict[str, str]) -> None:
    with pytest.raises(ComparisonError, match="条件"):
        compare_runs(
            before=[_timed_run(0, {"a": 1.0}), _timed_run(2, {"a": 1.0}, **changed)],
            after=[_timed_run(1, {"a": 1.0})],
        )


def test_同じ実行を2回渡すと断る() -> None:
    with pytest.raises(ComparisonError, match="同じ実行"):
        compare_runs(before=[_timed_run(0, {"a": 1.0})], after=[_timed_run(0, {"a": 1.0})])


def _judged_run(
    position: int, *, wrong_count: int, question_count: int = 60, judge: Judge = JUDGE
) -> Run:
    """最初の wrong_count 件だけ正答が不合格の実行"""
    grades = {
        f"q{index}": (Grade.FAIL if index < wrong_count else Grade.PASS, Grade.PASS)
        for index in range(question_count)
    }
    return run(
        [unanswerable(case_id) for case_id in grades],
        [result(case_id, answered()) for case_id in grades],
        judgement=judgement(grades, judge=judge),
        started_at=datetime(2026, 12, 22, tzinfo=UTC) + timedelta(hours=position),
    )


def _compare_wrong_counts(before: int, after: int, *, question_count: int = 60) -> RunsComparison:
    def runs(first: int, wrong_count: int) -> list[Run]:
        return [
            _judged_run(position, wrong_count=wrong_count, question_count=question_count)
            for position in range(first, first + 3)
        ]

    return compare_runs(before=runs(0, before), after=runs(3, after))


@pytest.mark.parametrize(
    ("before", "after", "verdict", "quality"),
    [
        pytest.param(30, 10, Verdict.IMPROVED, QualityVerdict.KEPT, id="上がった"),
        pytest.param(10, 30, Verdict.WORSENED, QualityVerdict.NOT_SHOWN, id="下がった"),
        pytest.param(10, 10, Verdict.NO_EVIDENCE, QualityVerdict.KEPT, id="変わらない"),
        pytest.param(10, 11, Verdict.NO_EVIDENCE, QualityVerdict.KEPT, id="わずかに下がった"),
        pytest.param(10, 14, Verdict.WORSENED, QualityVerdict.NOT_SHOWN, id="7ポイント下がった"),
    ],
)
def test_正答率は大きいほど良いとして判定し品質を保ったかを別に出す(
    before: int, after: int, verdict: Verdict, quality: QualityVerdict
) -> None:
    comparison = _compare_wrong_counts(before, after)

    assert _metric(comparison, "正答率").verdict is verdict
    assert _metric(comparison, "根拠への忠実さ").verdict is Verdict.NOT_PRIMARY
    assert comparison.correctness.quality == Quality(JUDGE, quality)


def test_確かな悪化でも下限が10ポイント以内なら品質を保ったと出す() -> None:
    comparison = _compare_wrong_counts(10, 22, question_count=400)

    assert _metric(comparison, "正答率").verdict is Verdict.WORSENED
    assert comparison.correctness.quality == Quality(JUDGE, QualityVerdict.KEPT)


def test_質問が足りなければ品質を保ったかも判定しない() -> None:
    comparison = _compare_wrong_counts(1, 1, question_count=29)

    assert _metric(comparison, "正答率").verdict is Verdict.UNDECIDABLE
    assert comparison.correctness.quality == Quality(JUDGE, QualityVerdict.UNDECIDABLE)


@pytest.mark.parametrize(
    "after",
    [
        pytest.param(
            _judged_run(
                1,
                wrong_count=0,
                question_count=1,
                judge=JUDGE.model_copy(update={"prompt_sha256": "other"}),
            ),
            id="採点器が違う",
        ),
        pytest.param(_timed_run(1, {"q0": 1.0}), id="採点していない"),
    ],
)
def test_採点器がそろわない実行を断る(after: Run) -> None:
    with pytest.raises(ComparisonError, match="採点"):
        compare_runs(before=[_judged_run(0, wrong_count=0, question_count=1)], after=[after])


def _graded_run(position: int, grades: dict[str, Grade | Failed | None]) -> Run:
    """質問ごとに正答の採点を決めた実行。Failed は回答の失敗、None は採点の失敗"""
    return run(
        [unanswerable(case_id) for case_id in grades],
        [
            result(case_id, grade if isinstance(grade, Failed) else answered())
            for case_id, grade in grades.items()
        ],
        judgement=judgement(
            {
                case_id: (grade, Grade.PASS)
                for case_id, grade in grades.items()
                if not isinstance(grade, Failed)
            }
        ),
        started_at=datetime(2026, 12, 22, tzinfo=UTC) + timedelta(hours=position),
    )


def _compare_grades(
    before: dict[str, list[Grade | Failed | None]], after: dict[str, list[Grade | Failed | None]]
) -> RunsComparison:
    def runs(first: int, grades: dict[str, list[Grade | Failed | None]]) -> list[Run]:
        return [
            _graded_run(
                first + position, {case_id: one[position] for case_id, one in grades.items()}
            )
            for position in range(3)
        ]

    return compare_runs(before=runs(0, before), after=runs(3, after))


def test_半分を超える回で合格していた質問がそうでなくなれば悪化とし逆を直ったとする() -> None:
    ok, ng = Grade.PASS, Grade.FAIL
    correctness = _compare_grades(
        {"悪化": [ok, ok, ng], "直った": [ng, ng, ok], "欠けた": [ok, ok, ok], "同じ": [ng] * 3},
        {
            "悪化": [ok, FAILED, ng],
            "直った": [ok, ok, ng],
            "欠けた": [ok, ng, ok],
            "同じ": [ng] * 3,
        },
    ).correctness

    assert correctness is not None
    (worsened,) = correctness.worsened
    assert worsened.case_id == "悪化"
    assert (worsened.before.passed_count, worsened.after.passed_count) == (2, 1)
    assert (worsened.before.unanswered_count, worsened.after.unanswered_count) == (0, 1)
    assert [change.case_id for change in correctness.improved] == ["直った"]


def test_内訳は正答率の行と同じ質問だけで数え外した質問のIDを残す() -> None:
    ok, ng = Grade.PASS, Grade.FAIL
    comparison = _compare_grades(
        {"a": [ok, ng, ng], "前で採点失敗": [ok, ok, None], "後で採点失敗": [ok, ok, ok]},
        {"a": [ok, ok, FAILED], "前で採点失敗": [ng, ng, ng], "後で採点失敗": [None, ng, ng]},
    )

    correctness = comparison.correctness
    paired = _metric(comparison, "正答率").paired
    assert correctness is not None
    assert paired is not None
    assert correctness.ungraded_case_ids == ("前で採点失敗", "後で採点失敗")
    assert correctness.before.run_rates == paired.before_run_means
    assert correctness.after.run_rates == paired.after_run_means
    assert correctness.worsened == ()


def test_見分けられる差の下限は正答率の差の区間の半分の幅とする() -> None:
    comparison = _compare_wrong_counts(30, 10)

    paired = _metric(comparison, "正答率").paired
    assert paired is not None
    assert paired.interval is not None
    assert comparison.correctness is not None
    assert comparison.correctness.smallest_visible_difference == pytest.approx(
        (paired.interval.upper - paired.interval.lower) / 2
    )


def test_採点していない比較には品質の判定も正答率の内訳も無い() -> None:
    assert compare_runs(before=_before({"a": 1.0}), after=_after({"a": 1.0})).correctness is None


@pytest.mark.parametrize(
    ("after_wrong_count", "question_count"),
    [
        pytest.param(10, 60, id="どの質問も変わらず区間の幅が0"),
        pytest.param(5, 29, id="質問が足りず差を判定できない"),
    ],
)
def test_差を判定できないか幅が0なら見分けられる差の下限を出さない(
    after_wrong_count: int, question_count: int
) -> None:
    comparison = _compare_wrong_counts(10, after_wrong_count, question_count=question_count)

    assert comparison.correctness.smallest_visible_difference is None
