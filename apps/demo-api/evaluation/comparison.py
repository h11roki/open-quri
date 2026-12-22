"""前と後の実行を、同じ質問どうしの差で比べる。基準は docs/adr/0002-rag-evaluation.md"""

import math
import random
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import Enum
from uuid import UUID

from evaluation.metrics import CORRECTNESS_LABEL, Goal, Metric, RunScore, Unit, score_run
from evaluation.run_store import Answered, Judge, Run, RunManifest

_REQUIRED_RUN_COUNT = 3
_MINIMUM_QUESTION_COUNT = 30
_REQUIRED_QUESTION_PERCENT = 90
ACCEPTED_CORRECTNESS_DROP = 0.10
_RESAMPLE_COUNT = 10_000
_RANDOM_SEED = 0


class ComparisonError(Exception):
    """比べてはいけない組み合わせの実行"""


class Verdict(Enum):
    IMPROVED = "改善"
    WORSENED = "悪化"
    NO_EVIDENCE = "差があるとは言えない"
    UNDECIDABLE = "判定できない"
    NOT_PRIMARY = "対象外"


class QualityVerdict(Enum):
    KEPT = "保った"
    NOT_SHOWN = "保ったとは言えない"
    UNDECIDABLE = "判定できない"


@dataclass(frozen=True)
class Quality:
    """正答率を保ったかの判定と、その正答率を付けた採点器"""

    judge: Judge
    verdict: QualityVerdict


@dataclass(frozen=True)
class Interval:
    lower: float
    upper: float


@dataclass(frozen=True)
class PairedMeans:
    """前後のすべての回で値がある質問だけの、回ごとの平均。

    interval は、質問ごとの差（後 − 前）の平均の 95% 区間。質問が 1 件なら None。
    """

    question_count: int
    before_run_means: tuple[float, ...]
    after_run_means: tuple[float, ...]
    interval: Interval | None

    @property
    def before_mean(self) -> float:
        return statistics.fmean(self.before_run_means)

    @property
    def after_mean(self) -> float:
        return statistics.fmean(self.after_run_means)


@dataclass(frozen=True)
class MetricComparison:
    """paired が None なら比べられる質問が無い。主指標でなければ verdict は NOT_PRIMARY"""

    label: str
    unit: Unit
    paired: PairedMeans | None
    verdict: Verdict


@dataclass(frozen=True)
class SideSummary:
    """前か後の、実行をまたいだ合計"""

    manifest: RunManifest
    run_count: int
    failed_question_count: int
    failed_search_count: int
    no_text_after_last_search_count: int
    unsure_judgement_count: int
    failed_judgement_count: int


@dataclass(frozen=True)
class RunsComparison:
    """quality は、採点していない実行どうしの比較では None"""

    question_count: int
    always_answered_question_count: int
    required_question_count: int
    before: SideSummary
    after: SideSummary
    metrics: tuple[MetricComparison, ...]
    quality: Quality | None


def compare_runs(*, before: Sequence[Run], after: Sequence[Run]) -> RunsComparison:
    """
    Raises:
        ComparisonError: 評価セットが違う、同じ側の実行が同じ条件だと言えない、同じ実行が 2 回ある、
            採点器がそろっていない
    """
    _ensure_comparable(before, after)
    citable = frozenset.intersection(*(run.manifest.citable_evidence for run in (*before, *after)))
    before_scores = [_score_with_citable(run, citable) for run in before]
    after_scores = [_score_with_citable(run, citable) for run in after]
    question_count = len(before[0].cases)
    required_question_count = max(
        _MINIMUM_QUESTION_COUNT, math.ceil(question_count * _REQUIRED_QUESTION_PERCENT / 100)
    )
    results_by_question = zip(*(run.results for run in (*before, *after)), strict=True)
    metrics = tuple(
        _compare_metric(before_metrics, after_metrics, required_question_count)
        for before_metrics, after_metrics in zip(
            zip(*(score.metrics for score in before_scores), strict=True),
            zip(*(score.metrics for score in after_scores), strict=True),
            strict=True,
        )
    )
    return RunsComparison(
        question_count=question_count,
        always_answered_question_count=sum(
            all(isinstance(result.chat, Answered) for result in results)
            for results in results_by_question
        ),
        required_question_count=required_question_count,
        before=_summarize(before, before_scores),
        after=_summarize(after, after_scores),
        metrics=metrics,
        quality=_decide_quality(judgement.judge, metrics, required_question_count)
        if (judgement := before[0].judgement)
        else None,
    )


def paired_bootstrap(differences: Sequence[float]) -> Interval:
    """質問を選び直して、差の平均の 95% 区間を出す。同じ入力には同じ区間を返す"""
    generator = random.Random(_RANDOM_SEED)
    means = sorted(
        statistics.fmean(generator.choices(differences, k=len(differences)))
        for _ in range(_RESAMPLE_COUNT)
    )
    tail = round(_RESAMPLE_COUNT * 0.025)
    return Interval(lower=means[tail], upper=means[-tail - 1])


def _ensure_comparable(before: Sequence[Run], after: Sequence[Run]) -> None:
    runs = [*before, *after]
    if any(run.cases != runs[0].cases for run in runs):
        raise ComparisonError("評価セットが違う実行は比べられません")
    if len({run.manifest.started_at for run in runs}) < len(runs):
        raise ComparisonError("同じ実行が 2 回渡されています")
    if len({run.judgement.judge if run.judgement else None for run in runs}) > 1:
        raise ComparisonError("採点器の違う実行か、採点していない実行が混ざっています")
    for side, side_runs in (("前", before), ("後", after)):
        if len({_conditions(run.manifest) for run in side_runs}) > 1:
            raise ComparisonError(f"{side}の実行に、条件の違うものが混ざっています")
        if len(side_runs) > 1 and side_runs[0].manifest.uncommitted_changes:
            raise ComparisonError(
                f"{side}の実行に未コミットの変更があり、同じ条件で測ったと確かめられません"
            )


def _conditions(manifest: RunManifest) -> str:
    return manifest.model_dump_json(exclude={"started_at", "cases_sha256", "citable_evidence"})


def _score_with_citable(run: Run, citable: frozenset[UUID]) -> RunScore:
    """出典に出せる正解をそろえて計算する。索引の表示可否の違いだけで再現率が動かないようにする"""
    manifest = run.manifest.model_copy(update={"citable_evidence": citable})
    return score_run(replace(run, manifest=manifest))


def _summarize(runs: Sequence[Run], scores: Sequence[RunScore]) -> SideSummary:
    return SideSummary(
        manifest=runs[0].manifest,
        run_count=len(runs),
        failed_question_count=sum(score.failed_question_count for score in scores),
        failed_search_count=sum(score.failed_search_count for score in scores),
        no_text_after_last_search_count=sum(
            score.no_text_after_last_search_count for score in scores
        ),
        unsure_judgement_count=sum(score.unsure_judgement_count for score in scores),
        failed_judgement_count=sum(score.failed_judgement_count for score in scores),
    )


def _compare_metric(
    before: Sequence[Metric], after: Sequence[Metric], required_question_count: int
) -> MetricComparison:
    paired = _pair(before, after)
    metric = before[0]
    return MetricComparison(
        label=metric.label,
        unit=metric.unit,
        paired=paired,
        verdict=(
            _decide(paired, metric.goal, metric.unit, required_question_count)
            if metric.goal
            else Verdict.NOT_PRIMARY
        ),
    )


def _pair(before: Sequence[Metric], after: Sequence[Metric]) -> PairedMeans | None:
    case_ids = [
        case_id
        for case_id in before[0].values
        if all(case_id in metric.values for metric in (*before, *after))
    ]
    if not case_ids:
        return None
    differences = [
        statistics.fmean(metric.values[case_id] for metric in after)
        - statistics.fmean(metric.values[case_id] for metric in before)
        for case_id in case_ids
    ]
    return PairedMeans(
        question_count=len(case_ids),
        before_run_means=_run_means(before, case_ids),
        after_run_means=_run_means(after, case_ids),
        interval=paired_bootstrap(differences) if len(differences) > 1 else None,
    )


def _run_means(metrics: Sequence[Metric], case_ids: Sequence[str]) -> tuple[float, ...]:
    return tuple(
        statistics.fmean(metric.values[case_id] for case_id in case_ids) for metric in metrics
    )


def _decidable_interval(
    paired: PairedMeans | None, required_question_count: int
) -> Interval | None:
    """回と質問の数が足りていれば、差の区間を返す"""
    if paired is None or paired.question_count < required_question_count:
        return None
    if min(len(paired.before_run_means), len(paired.after_run_means)) < _REQUIRED_RUN_COUNT:
        return None
    return paired.interval


def _decide(
    paired: PairedMeans | None, goal: Goal, unit: Unit, required_question_count: int
) -> Verdict:
    interval = _decidable_interval(paired, required_question_count)
    if paired is None or interval is None:
        return Verdict.UNDECIDABLE
    if unit is Unit.SECONDS:
        sides = (paired.before_run_means, paired.after_run_means)
        largest_gap_between_runs = max(max(means) - min(means) for means in sides)
        if abs(paired.after_mean - paired.before_mean) <= largest_gap_between_runs:
            return Verdict.NO_EVIDENCE
    if interval.lower <= 0 <= interval.upper:
        return Verdict.NO_EVIDENCE
    increased = interval.lower > 0
    return Verdict.IMPROVED if increased is (goal is Goal.INCREASE) else Verdict.WORSENED


def _decide_quality(
    judge: Judge, metrics: Sequence[MetricComparison], required_question_count: int
) -> Quality:
    correctness = next(metric for metric in metrics if metric.label == CORRECTNESS_LABEL)
    interval = _decidable_interval(correctness.paired, required_question_count)
    if interval is None:
        verdict = QualityVerdict.UNDECIDABLE
    elif interval.lower > -ACCEPTED_CORRECTNESS_DROP:
        verdict = QualityVerdict.KEPT
    else:
        verdict = QualityVerdict.NOT_SHOWN
    return Quality(judge=judge, verdict=verdict)
