"""絶対の合格ラインと、測った側だけの判定。値の根拠は docs/adr/0008-acceptance-lines.md"""

import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from pydantic import Field, ValidationError

from evaluation.breakdown import (
    CitedWithoutAnswer,
    QuestionOutcome,
    count_cited_without_answer,
    outcomes_interval,
    question_outcomes,
)
from evaluation.cases import FrozenModel
from evaluation.comparison import REQUIRED_QUESTION_PERCENT, REQUIRED_RUN_COUNT
from evaluation.estimates import Interval, percentile_95
from evaluation.metrics import Goal, score_run
from evaluation.run_store import Run


class LinesError(Exception):
    """合格ラインのファイルを読めない"""


class AcceptanceLines(FrozenModel):
    """線の値。どれも省けない。大きいほど良いか小さいほど良いかは LINE_GOALS が決める"""

    answerable_pass_rate: float = Field(ge=0, le=1)
    unanswerable_pass_rate: float = Field(ge=0, le=1)
    cited_without_answer_questions: int = Field(ge=0)
    completed_p95_s: float = Field(gt=0)
    mean_cost_usd: float = Field(gt=0)


LINE_GOALS: Mapping[str, Goal] = {
    "answerable_pass_rate": Goal.INCREASE,
    "unanswerable_pass_rate": Goal.INCREASE,
    "cited_without_answer_questions": Goal.DECREASE,
    "completed_p95_s": Goal.DECREASE,
    "mean_cost_usd": Goal.DECREASE,
}


class LineOutcome(Enum):
    MET = "満たした"
    MISSED = "満たさない"
    NOT_ENOUGH_DATA = "判定できない（件数か回数の不足）"
    JUDGE_UNCONFIRMED = "判定できない（採点器が未確認）"


@dataclass(frozen=True)
class GradedGroup:
    """答えの有無で分けた質問のうち、すべての回で合否が決まったものの正答率"""

    passed_answer_count: int
    answer_count: int
    question_count: int
    ungraded_question_count: int
    interval: Interval | None

    @property
    def rate(self) -> float | None:
        return self.passed_answer_count / self.answer_count if self.answer_count else None


@dataclass(frozen=True)
class SideMeasurements:
    """片側の実行だけの実測。completed_p95_s と mean_cost_usd は、回答できた全部の回答から出す"""

    run_count: int
    answer_count: int
    failed_answer_count: int
    answerable: GradedGroup
    unanswerable: GradedGroup
    cited_without_answer: CitedWithoutAnswer
    completed_p95_s: float | None
    mean_cost_usd: float | None


@dataclass(frozen=True)
class LineResult:
    """name は AcceptanceLines の項目の名前"""

    name: str
    measured: float | None
    line: float
    outcome: LineOutcome


def load_lines(path: Path) -> AcceptanceLines:
    """
    Raises:
        LinesError: ファイルを読めない、線が欠けている、知らない線がある
    """
    try:
        return AcceptanceLines.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValidationError) as e:
        raise LinesError(f"合格ラインを読めません: {path}: {e}") from e


def measure_side(runs: Sequence[Run]) -> SideMeasurements:
    outcomes = question_outcomes(runs)
    scores = [score_run(run) for run in runs]

    def values(label: str) -> list[float]:
        return [
            value
            for score in scores
            for metric in score.metrics
            if metric.label == label
            for value in metric.values.values()
        ]

    completed, costs = values("完了まで"), values("1 質問あたりの費用")
    failed_answer_count = sum(score.failed_question_count for score in scores)
    return SideMeasurements(
        run_count=len(runs),
        answer_count=len(runs) * len(outcomes) - failed_answer_count,
        failed_answer_count=failed_answer_count,
        answerable=_measure_group([one for one in outcomes if one.is_answerable]),
        unanswerable=_measure_group([one for one in outcomes if not one.is_answerable]),
        cited_without_answer=count_cited_without_answer(runs),
        completed_p95_s=percentile_95(completed) if completed else None,
        mean_cost_usd=statistics.fmean(costs) if costs else None,
    )


def check_lines(
    side: SideMeasurements, lines: AcceptanceLines, *, is_judge_usable: bool
) -> tuple[LineResult, ...]:
    """
    Args:
        is_judge_usable: 採点器が人のラベルとの一致の基準に届いているか。届いていなければ、
            正答率の線を判定しない
    """
    has_enough_runs = side.run_count >= REQUIRED_RUN_COUNT
    cited = side.cited_without_answer
    cited_question_count = len(cited.case_ids)
    has_enough_answers = _is_enough(side.answer_count, side.failed_answer_count)
    has_enough_unanswerable = _is_enough(
        cited.answer_count, cited.question_count * side.run_count - cited.answer_count
    )

    def grade_outcome(name: str, group: GradedGroup, line: float) -> LineResult:
        if not is_judge_usable:
            return LineResult(name, group.rate, line, LineOutcome.JUDGE_UNCONFIRMED)
        is_enough = _is_enough(group.question_count, group.ungraded_question_count)
        return _compare(name, group.rate, line, is_decidable=has_enough_runs and is_enough)

    return (
        grade_outcome("answerable_pass_rate", side.answerable, lines.answerable_pass_rate),
        grade_outcome("unanswerable_pass_rate", side.unanswerable, lines.unanswerable_pass_rate),
        _compare(
            "cited_without_answer_questions",
            cited_question_count,
            lines.cited_without_answer_questions,
            is_decidable=has_enough_runs
            and (
                has_enough_unanswerable
                or cited_question_count > lines.cited_without_answer_questions
            ),
        ),
        _compare(
            "completed_p95_s",
            side.completed_p95_s,
            lines.completed_p95_s,
            is_decidable=has_enough_runs and has_enough_answers,
        ),
        _compare(
            "mean_cost_usd",
            side.mean_cost_usd,
            lines.mean_cost_usd,
            is_decidable=has_enough_runs and has_enough_answers,
        ),
    )


def _measure_group(outcomes: Sequence[QuestionOutcome]) -> GradedGroup:
    graded = [one for one in outcomes if not one.ungraded_count]
    return GradedGroup(
        passed_answer_count=sum(one.passed_count for one in graded),
        answer_count=sum(one.run_count for one in graded),
        question_count=len(graded),
        ungraded_question_count=len(outcomes) - len(graded),
        interval=outcomes_interval(graded),
    )


def _is_enough(usable_count: int, unusable_count: int) -> bool:
    total = usable_count + unusable_count
    return total > 0 and usable_count * 100 >= total * REQUIRED_QUESTION_PERCENT


def _compare(name: str, measured: float | None, line: float, *, is_decidable: bool) -> LineResult:
    if measured is None or not is_decidable:
        return LineResult(name, measured, line, LineOutcome.NOT_ENOUGH_DATA)
    is_met = measured >= line if LINE_GOALS[name] is Goal.INCREASE else measured <= line
    return LineResult(name, measured, line, LineOutcome.MET if is_met else LineOutcome.MISSED)
