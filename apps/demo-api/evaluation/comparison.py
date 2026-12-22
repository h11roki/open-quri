"""前と後の実行を、同じ質問どうしの差で比べる。基準は docs/adr/0002-rag-evaluation.md"""

import random
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from itertools import combinations

from evaluation.metrics import Metric, RunScore, Unit, score_run
from evaluation.run_store import Run, RunManifest

_REQUIRED_RUN_COUNT = 3
_RESAMPLE_COUNT = 10_000
_RANDOM_SEED = 0


class ComparisonError(Exception):
    """比べてはいけない組み合わせの実行"""


class Verdict(Enum):
    IMPROVED = "改善"
    WORSENED = "悪化"
    NO_EVIDENCE = "差があるとは言えない"
    UNDECIDABLE = "判定できない"
    NOT_JUDGED = "対象外"


@dataclass(frozen=True)
class Interval:
    lower: float
    upper: float


@dataclass(frozen=True)
class PairedMeans:
    """前後の両方に値がある質問だけの平均。interval は差（後 − 前）の平均の 95% 区間"""

    case_ids: frozenset[str]
    before_mean: float
    after_mean: float
    interval: Interval | None


@dataclass(frozen=True)
class MetricComparison:
    """paired が None なら比べられる質問が無い。主指標でなければ verdict は NOT_JUDGED"""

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


@dataclass(frozen=True)
class RunsComparison:
    before: SideSummary
    after: SideSummary
    metrics: tuple[MetricComparison, ...]


def compare_runs(*, before: Sequence[Run], after: Sequence[Run]) -> RunsComparison:
    """
    Raises:
        ComparisonError: 評価セットか出典に出せる正解が違う、同じ側の実行が同じ条件だと言えない、
            同じ実行が 2 回ある
    """
    _ensure_comparable(before, after)
    before_scores = [score_run(run) for run in before]
    after_scores = [score_run(run) for run in after]
    return RunsComparison(
        before=_summarize(before, before_scores),
        after=_summarize(after, after_scores),
        metrics=tuple(
            _compare_metric(before_metrics, after_metrics)
            for before_metrics, after_metrics in zip(
                zip(*(score.metrics for score in before_scores), strict=True),
                zip(*(score.metrics for score in after_scores), strict=True),
                strict=True,
            )
        ),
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
    if len({run.manifest.citable_evidence for run in runs}) > 1:
        raise ComparisonError("出典に出せる正解が違うので、出典の再現率を比べられません")
    for side, side_runs in (("前", before), ("後", after)):
        if len({_conditions(run.manifest) for run in side_runs}) > 1:
            raise ComparisonError(f"{side}の実行に、条件の違うものが混ざっています")
        if len(side_runs) > 1 and side_runs[0].manifest.uncommitted_changes:
            raise ComparisonError(
                f"{side}の実行に未コミットの変更があり、同じ条件で測ったと確かめられません"
            )


def _conditions(manifest: RunManifest) -> str:
    return manifest.model_dump_json(exclude={"started_at", "cases_sha256", "citable_evidence"})


def _summarize(runs: Sequence[Run], scores: Sequence[RunScore]) -> SideSummary:
    return SideSummary(
        manifest=runs[0].manifest,
        run_count=len(runs),
        failed_question_count=sum(score.failed_question_count for score in scores),
        failed_search_count=sum(score.failed_search_count for score in scores),
        no_text_after_last_search_count=sum(
            score.no_text_after_last_search_count for score in scores
        ),
    )


def _compare_metric(before: Sequence[Metric], after: Sequence[Metric]) -> MetricComparison:
    before_values = _mean_by_question(before)
    after_values = _mean_by_question(after)
    paired = _pair(before_values, after_values)
    metric = before[0]
    return MetricComparison(
        label=metric.label,
        unit=metric.unit,
        paired=paired,
        verdict=_judge(paired, before, after) if metric.is_primary else Verdict.NOT_JUDGED,
    )


def _mean_by_question(metrics: Sequence[Metric]) -> dict[str, float]:
    case_ids = dict.fromkeys(case_id for metric in metrics for case_id in metric.values)
    return {
        case_id: statistics.fmean(
            metric.values[case_id] for metric in metrics if case_id in metric.values
        )
        for case_id in case_ids
    }


def _pair(before: dict[str, float], after: dict[str, float]) -> PairedMeans | None:
    shared = [case_id for case_id in before if case_id in after]
    if not shared:
        return None
    return PairedMeans(
        case_ids=frozenset(shared),
        before_mean=statistics.fmean(before[case_id] for case_id in shared),
        after_mean=statistics.fmean(after[case_id] for case_id in shared),
        interval=paired_bootstrap([after[case_id] - before[case_id] for case_id in shared])
        if len(shared) > 1
        else None,
    )


def _judge(
    paired: PairedMeans | None, before: Sequence[Metric], after: Sequence[Metric]
) -> Verdict:
    """主指標はどれも小さいほど良い"""
    if min(len(before), len(after)) < _REQUIRED_RUN_COUNT:
        return Verdict.UNDECIDABLE
    if paired is None or paired.interval is None:
        return Verdict.UNDECIDABLE
    if before[0].unit is Unit.SECONDS:
        gaps = [_largest_gap_between_runs(side, paired.case_ids) for side in (before, after)]
        if None in gaps:
            return Verdict.UNDECIDABLE
        if abs(paired.after_mean - paired.before_mean) <= max(gaps):
            return Verdict.NO_EVIDENCE
    if paired.interval.upper < 0:
        return Verdict.IMPROVED
    if paired.interval.lower > 0:
        return Verdict.WORSENED
    return Verdict.NO_EVIDENCE


def _largest_gap_between_runs(metrics: Sequence[Metric], case_ids: frozenset[str]) -> float | None:
    """同じ設定の回どうしで、同じ質問の平均がどれだけ動いたかの最大。

    どの 2 回にも共通して答えた質問が無ければ None。
    """
    gaps = []
    for first, second in combinations(metrics, 2):
        shared = case_ids & first.values.keys() & second.values.keys()
        if shared:
            gaps.append(
                abs(statistics.fmean(second.values[i] - first.values[i] for i in sorted(shared)))
            )
    return max(gaps, default=None)
