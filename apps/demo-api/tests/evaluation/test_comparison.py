"""前後の実行の比較のテスト"""

from datetime import UTC, datetime, timedelta

import pytest

from evaluation.comparison import (
    ComparisonError,
    Interval,
    MetricComparison,
    RunsComparison,
    Verdict,
    compare_runs,
    paired_bootstrap,
)
from evaluation.run_store import Failed, Run
from tests.evaluation.conftest import answered, result, run, unanswerable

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


def test_ブートストラップの区間は差の平均を挟み同じ入力なら同じになる() -> None:
    differences = [float(value) for value in range(-10, 31)]

    interval = paired_bootstrap(differences)

    assert interval.lower == pytest.approx(10 - 1.96 * 11.83 / 41**0.5, abs=0.4)
    assert interval.upper == pytest.approx(10 + 1.96 * 11.83 / 41**0.5, abs=0.4)
    assert paired_bootstrap(differences) == interval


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


def test_片方の実行で失敗した質問は値のある実行だけで平均し_全部失敗した質問は外す() -> None:
    comparison = compare_runs(
        before=[
            _timed_run(0, {"a": 4.0, "b": None, "c": 1.0}),
            _timed_run(2, {"a": 6.0, "b": None, "c": None}),
        ],
        after=[_timed_run(1, {"a": 3.0, "b": 100.0, "c": 2.0})],
    )

    paired = _metric(comparison).paired
    assert paired is not None
    assert paired.question_count == 2
    assert paired.before_mean == 3.0
    assert paired.after_mean == 2.5
    assert comparison.before.failed_question_count == 3
    assert comparison.after.failed_question_count == 0


@pytest.mark.parametrize(
    ("after_times", "verdict"),
    [
        pytest.param({"a": 4.0, "b": 4.0}, Verdict.IMPROVED, id="短くなった"),
        pytest.param({"a": 6.0, "b": 6.0}, Verdict.WORSENED, id="長くなった"),
        pytest.param({"a": 5.0, "b": 5.0}, Verdict.NO_EVIDENCE, id="変わらない"),
        pytest.param({"a": 2.0, "b": 6.0}, Verdict.NO_EVIDENCE, id="短くなったが区間が0をまたぐ"),
        pytest.param({"a": 8.0, "b": 4.0}, Verdict.NO_EVIDENCE, id="長くなったが区間が0をまたぐ"),
    ],
)
def test_主指標は区間が0をまたがなければ改善か悪化と判定する(
    after_times: dict[str, float], verdict: Verdict
) -> None:
    comparison = compare_runs(
        before=[_timed_run(i, {"a": 5.0, "b": 5.0}) for i in (0, 2)],
        after=[_timed_run(i, after_times) for i in (1, 3)],
    )

    assert _metric(comparison).verdict is verdict


@pytest.mark.parametrize(
    ("before_times", "after_times"),
    [
        pytest.param((4.0, 6.0), (4.0, 4.0), id="前の回がぶれた"),
        pytest.param((5.0, 5.0), (3.0, 5.0), id="後の回がぶれた"),
    ],
)
def test_時間の差が同じ設定の回どうしの差を超えなければ改善と言わない(
    before_times: tuple[float, float], after_times: tuple[float, float]
) -> None:
    comparison = compare_runs(
        before=[_timed_run(i * 2, {"a": t, "b": t}) for i, t in enumerate(before_times)],
        after=[_timed_run(i * 2 + 1, {"a": t, "b": t}) for i, t in enumerate(after_times)],
    )

    metric = _metric(comparison)
    assert metric.paired is not None
    assert metric.paired.interval == Interval(lower=-1.0, upper=-1.0)
    assert metric.verdict is Verdict.NO_EVIDENCE


def test_時間は片側でも1回しか測っていなければ判定しない() -> None:
    comparison = compare_runs(
        before=[_timed_run(0, {"a": 5.0, "b": 5.0}), _timed_run(2, {"a": 5.0, "b": 5.0})],
        after=[_timed_run(1, {"a": 1.0, "b": 1.0})],
    )

    assert _metric(comparison).verdict is Verdict.UNDECIDABLE


def test_比べられる質問が1件以下なら区間を出さず判定しない() -> None:
    one = compare_runs(
        before=[_timed_run(i, {"a": 5.0}) for i in (0, 2)],
        after=[_timed_run(i, {"a": 1.0}) for i in (1, 3)],
    )
    none = compare_runs(
        before=[_timed_run(i, {"a": None}) for i in (0, 2)],
        after=[_timed_run(i, {"a": 1.0}) for i in (1, 3)],
    )

    metric = _metric(one)
    assert metric.paired is not None
    assert metric.paired.interval is None
    assert metric.verdict is Verdict.UNDECIDABLE
    assert _metric(none).paired is None
    assert _metric(none).verdict is Verdict.UNDECIDABLE


def test_主指標でない指標には判定を付けない() -> None:
    comparison = compare_runs(
        before=[_timed_run(0, {"a": 5.0, "b": 5.0})], after=[_timed_run(1, {"a": 1.0, "b": 1.0})]
    )

    judged = {metric.label for metric in comparison.metrics if metric.verdict is not None}
    assert judged == {FIRST_ANSWER_TEXT, "1 質問あたりの費用"}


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
