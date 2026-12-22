"""指標と比較を Markdown の表にする"""

import math
import statistics
from collections import Counter

from evaluation.cases import CaseKind
from evaluation.comparison import MetricComparison, RunsComparison
from evaluation.metrics import Metric, RunScore, Unit
from evaluation.run_store import Run, RunManifest

_NOT_AVAILABLE = "-"


def percentile_95(values: list[float]) -> float:
    """95 パーセンタイル（最近順位法。実際に測った値のどれかになる）"""
    return sorted(values)[math.ceil(len(values) * 0.95) - 1]


def format_run_table(run: Run, score: RunScore) -> str:
    manifest = run.manifest
    kinds = Counter(case.kind for case in run.cases)
    lines = [
        _format_conditions(manifest),
        f"評価セット: {len(run.cases)} 件（"
        + "、".join(f"{kind} {kinds[kind]}" for kind in CaseKind if kinds[kind])
        + f"）、版 {manifest.cases_sha256[:12]}",
        "",
        "| 指標 | 平均 | 中央値 | 95 パーセンタイル | 質問の数 |",
        "|---|---|---|---|---|",
        *(_metric_row(metric) for metric in score.metrics),
        "",
        "| 失敗と注意 | 件数 |",
        "|---|---|",
        f"| 失敗した質問 | {score.failed_question_count} 件 |",
        f"| 失敗した検索 | {score.failed_search_count} 件 |",
        f"| 最後の検索のあとに本文が無い質問 | {score.no_text_after_last_search_count} 件 |",
    ]
    return "\n".join(lines)


def format_comparison_table(comparison: RunsComparison) -> str:
    before, after = comparison.before, comparison.after
    counts = (
        ("失敗した質問", before.failed_question_count, after.failed_question_count),
        ("失敗した検索", before.failed_search_count, after.failed_search_count),
        (
            "最後の検索のあとに本文が無い質問",
            before.no_text_after_last_search_count,
            after.no_text_after_last_search_count,
        ),
    )
    lines = [
        f"前: {before.run_count} 回、{_format_conditions(before.manifest)}",
        f"後: {after.run_count} 回、{_format_conditions(after.manifest)}",
        f"評価セット: {comparison.question_count} 件、うち前後のすべての回で回答できた質問: "
        f"{comparison.always_answered_question_count} 件"
        f"（判定には {comparison.required_question_count} 件以上が必要）",
        "",
        "| 指標 | 前 | 後 | 差 | 差の 95% 区間 | 質問の数 | 判定 |",
        "|---|---|---|---|---|---|---|",
        *(_comparison_row(metric) for metric in comparison.metrics),
        "",
        "| 失敗と注意（全部の回の合計） | 前 | 後 |",
        "|---|---|---|",
        *(f"| {label} | {of_before} 件 | {of_after} 件 |" for label, of_before, of_after in counts),
    ]
    return "\n".join(lines)


def _format_conditions(manifest: RunManifest) -> str:
    changes = "（未コミットの変更あり）" if manifest.uncommitted_changes else ""
    return (
        f"モデル: {manifest.model_name}、埋め込み: {manifest.embedding_model}、"
        f"コミット: {manifest.git_commit[:7]}{changes}"
    )


def _comparison_row(metric: MetricComparison) -> str:
    paired = metric.paired
    if paired is None:
        return (
            f"| {metric.label} | {' | '.join([_NOT_AVAILABLE] * 4)} | 0 | {metric.verdict.value} |"
        )
    interval = (
        f"{_format_difference(paired.interval.lower, metric.unit)} 〜 "
        f"{_format_difference(paired.interval.upper, metric.unit)}"
        if paired.interval
        else _NOT_AVAILABLE
    )
    cells = (
        _format_value(paired.before_mean, metric.unit),
        _format_value(paired.after_mean, metric.unit),
        _format_difference(paired.after_mean - paired.before_mean, metric.unit),
        interval,
    )
    return f"| {metric.label} | {' | '.join(cells)} | {paired.question_count} | {metric.verdict.value} |"


def _format_difference(difference: float, unit: Unit) -> str:
    sign = "-" if difference < 0 else "+"
    if unit is Unit.RATIO:
        return f"{sign}{abs(difference) * 100:.1f} ポイント"
    return f"{sign}{_format_value(abs(difference), unit)}"


def _metric_row(metric: Metric) -> str:
    values = list(metric.values.values())
    if not values:
        return f"| {metric.label} | {' | '.join([_NOT_AVAILABLE] * 3)} | 0 |"
    cells = [
        _format_value(value, metric.unit)
        for value in (statistics.fmean(values), statistics.median(values), percentile_95(values))
    ]
    return f"| {metric.label} | {' | '.join(cells)} | {len(values)} |"


def _format_value(value: float, unit: Unit) -> str:
    match unit:
        case Unit.RATIO:
            return f"{value:.1%}"
        case Unit.COUNT:
            return f"{value:,.1f}"
        case Unit.SECONDS:
            return f"{value:.2f} 秒"
        case Unit.USD:
            return f"${value:.8f}"
