"""前か後の実行だけから、正答率の内訳を数える。数え方は docs/adr/0008-acceptance-lines.md"""

import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

from evaluation.cases import Answerable, CaseKind
from evaluation.estimates import Interval, bootstrap_mean
from evaluation.metrics import CORRECTNESS_LABEL, score_run
from evaluation.run_store import Answered, Failed, Run

_UNANSWERABLE_KINDS = frozenset({CaseKind.NOT_IN_MATERIALS, CaseKind.NOT_IN_LECTURE})


@dataclass(frozen=True)
class QuestionOutcome:
    """1 つの質問の、回ごとの正答の数。4 つの数は重ならず、合計が回の数になる

    unanswered_count は回答を出せなかった回で、正答率では不合格に数える。
    """

    case_id: str
    kind: CaseKind
    passed_count: int
    rejected_count: int
    unanswered_count: int
    ungraded_count: int

    @property
    def run_count(self) -> int:
        return self.passed_count + self.rejected_count + self.unanswered_count + self.ungraded_count

    @property
    def is_answerable(self) -> bool:
        return self.kind not in _UNANSWERABLE_KINDS

    @property
    def is_mostly_passed(self) -> bool:
        return self.passed_count * 2 > self.run_count


@dataclass(frozen=True)
class PassRate:
    passed_answer_count: int
    answer_count: int
    always_passed_question_count: int
    question_count: int

    @property
    def rate(self) -> float | None:
        return self.passed_answer_count / self.answer_count if self.answer_count else None


@dataclass(frozen=True)
class EvidenceOutcomes:
    """答えがある質問の回答の数。found は、正解の根拠の組が全部、検索に出たもの"""

    found_and_passed: int
    found_but_rejected: int
    missed_but_passed: int
    missed_and_rejected: int
    unanswered: int


@dataclass(frozen=True)
class CitedWithoutAnswer:
    """答えが無い質問に、教材の出典を付けた回答。case_ids は、半分を超える回で付けた質問"""

    case_ids: tuple[str, ...]
    cited_answer_count: int
    answer_count: int
    question_count: int


@dataclass(frozen=True)
class CorrectnessBreakdown:
    """すべての回で合否が決まった質問だけの内訳。ungraded_case_ids は、そのために外した質問"""

    outcomes: tuple[QuestionOutcome, ...]
    ungraded_case_ids: tuple[str, ...]
    run_rates: tuple[float, ...]
    interval: Interval | None
    evidence: EvidenceOutcomes

    @property
    def run_rate_stdev(self) -> float | None:
        return statistics.stdev(self.run_rates) if len(self.run_rates) > 1 else None

    @cached_property
    def overall(self) -> PassRate:
        return _pass_rate(self.outcomes)

    @cached_property
    def answerable(self) -> PassRate:
        return _pass_rate([one for one in self.outcomes if one.is_answerable])

    @cached_property
    def unanswerable(self) -> PassRate:
        return _pass_rate([one for one in self.outcomes if not one.is_answerable])

    @cached_property
    def by_kind(self) -> dict[CaseKind, PassRate]:
        return {
            kind: _pass_rate(outcomes)
            for kind in CaseKind
            if (outcomes := [one for one in self.outcomes if one.kind is kind])
        }


def question_outcomes(runs: Sequence[Run]) -> tuple[QuestionOutcome, ...]:
    """採点した実行から、質問ごとの正答を評価セットの順に数える"""
    values_by_run = [_correctness_values(run) for run in runs]
    outcomes = []
    for position, case in enumerate(runs[0].cases):
        unanswered_count = sum(isinstance(run.results[position].chat, Failed) for run in runs)
        values = [values[case.id] for values in values_by_run if case.id in values]
        passed_count = sum(value == 1 for value in values)
        outcomes.append(
            QuestionOutcome(
                case_id=case.id,
                kind=case.kind,
                passed_count=passed_count,
                rejected_count=len(values) - passed_count - unanswered_count,
                unanswered_count=unanswered_count,
                ungraded_count=len(runs) - len(values),
            )
        )
    return tuple(outcomes)


def break_down(
    runs: Sequence[Run], *, exclude: frozenset[str] = frozenset()
) -> CorrectnessBreakdown:
    """
    Args:
        exclude: 数えない質問の ID。前後で同じ質問だけを数えるときに渡す
    """
    candidates = [one for one in question_outcomes(runs) if one.case_id not in exclude]
    outcomes = tuple(one for one in candidates if not one.ungraded_count)
    case_ids = [one.case_id for one in outcomes]
    values_by_run = [_correctness_values(run) for run in runs]
    return CorrectnessBreakdown(
        outcomes=outcomes,
        ungraded_case_ids=tuple(one.case_id for one in candidates if one.ungraded_count),
        run_rates=tuple(
            statistics.fmean(values[case_id] for case_id in case_ids) for values in values_by_run
        )
        if outcomes
        else (),
        interval=outcomes_interval(outcomes),
        evidence=_count_evidence_outcomes(runs, frozenset(case_ids)),
    )


def outcomes_interval(outcomes: Sequence[QuestionOutcome]) -> Interval | None:
    """正答率の 95% 区間。質問が 1 件以下なら None"""
    if len(outcomes) < 2:
        return None
    return bootstrap_mean([one.passed_count / one.run_count for one in outcomes])


def count_cited_without_answer(runs: Sequence[Run]) -> CitedWithoutAnswer:
    cited_counts: dict[str, int] = {}
    answer_count = 0
    for run in runs:
        for case, result in zip(run.cases, run.results, strict=True):
            if case.kind not in _UNANSWERABLE_KINDS:
                continue
            chat = result.chat
            answer_count += isinstance(chat, Answered)
            is_cited = (
                isinstance(chat, Answered)
                and chat.basis is not None
                and bool(chat.basis.cited_block_ids)
            )
            cited_counts[case.id] = cited_counts.get(case.id, 0) + is_cited
    return CitedWithoutAnswer(
        case_ids=tuple(case_id for case_id, count in cited_counts.items() if count * 2 > len(runs)),
        cited_answer_count=sum(cited_counts.values()),
        answer_count=answer_count,
        question_count=len(cited_counts),
    )


def _correctness_values(run: Run) -> dict[str, float]:
    return next(
        (metric.values for metric in score_run(run).metrics if metric.label == CORRECTNESS_LABEL),
        {},
    )


def _pass_rate(outcomes: Sequence[QuestionOutcome]) -> PassRate:
    return PassRate(
        passed_answer_count=sum(one.passed_count for one in outcomes),
        answer_count=sum(one.run_count for one in outcomes),
        always_passed_question_count=sum(one.passed_count == one.run_count for one in outcomes),
        question_count=len(outcomes),
    )


def _count_evidence_outcomes(runs: Sequence[Run], case_ids: frozenset[str]) -> EvidenceOutcomes:
    unanswered = 0
    counts = {(found, passed): 0 for found in (True, False) for passed in (True, False)}
    for run in runs:
        values = _correctness_values(run)
        for case, result in zip(run.cases, run.results, strict=True):
            if case.id not in case_ids or not isinstance(case.expectation, Answerable):
                continue
            if isinstance(result.chat, Failed):
                unanswered += 1
                continue
            searched = frozenset(result.chat.searched_block_ids)
            found = all(not group.isdisjoint(searched) for group in case.expectation.evidence)
            counts[found, values[case.id] == 1] += 1
    return EvidenceOutcomes(
        found_and_passed=counts[True, True],
        found_but_rejected=counts[True, False],
        missed_but_passed=counts[False, True],
        missed_and_rejected=counts[False, False],
        unanswered=unanswered,
    )
