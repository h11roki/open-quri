"""指標と比較を Markdown の表にする"""

import math
import statistics
from collections import Counter

from evaluation.agreement import Agreement, AgreementReport
from evaluation.cases import CaseKind
from evaluation.comparison import (
    ACCEPTED_CORRECTNESS_DROP,
    MetricComparison,
    RunsComparison,
)
from evaluation.metrics import Metric, RunScore, Unit
from evaluation.prices import MODEL_PRICES
from evaluation.run_store import Judge, Run, RunJudgement, RunManifest

_NOT_AVAILABLE = "-"
_VERSION_LENGTH = 12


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
        + f"）、版 {manifest.cases_sha256[:_VERSION_LENGTH]}",
        _format_judgement(run.judgement) if run.judgement else "採点: なし",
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
        f"| 要確認の採点（不合格に数えた） | {score.unsure_judgement_count} 件 |",
        f"| 採点できなかった回答 | {score.failed_judgement_count} 件 |",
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
        (
            "要確認の採点（不合格に数えた）",
            before.unsure_judgement_count,
            after.unsure_judgement_count,
        ),
        ("採点できなかった回答", before.failed_judgement_count, after.failed_judgement_count),
    )
    lines = [
        f"前: {before.run_count} 回、{_format_conditions(before.manifest)}",
        f"後: {after.run_count} 回、{_format_conditions(after.manifest)}",
        f"評価セット: {comparison.question_count} 件、うち前後のすべての回で回答できた質問: "
        f"{comparison.always_answered_question_count} 件"
        f"（判定には、各行の「質問の数」が {comparison.required_question_count} 件以上必要）",
        *_quality_lines(comparison),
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


def format_agreement_table(report: AgreementReport) -> str:
    lines = [
        _format_judge(report.judge),
        "",
        "| 基準 | 回答のモデル | ラベルの数 | 人の不合格 | 不合格の再現率 | κ | 採点できなかった回答 | 改善の根拠に |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for one in (report.correctness, report.faithfulness):
        usable = "使える" if one.overall.is_usable else "使えない"
        lines.append(_agreement_row(one.criterion, "全体", one.overall, usable))
        lines.extend(
            _agreement_row(one.criterion, model_name, agreement, _NOT_AVAILABLE)
            for model_name, agreement in one.by_model.items()
        )
    return "\n".join(lines)


def _agreement_row(criterion: str, model_name: str, agreement: Agreement, usable: str) -> str:
    fail_recall = (
        _NOT_AVAILABLE
        if agreement.fail_recall is None
        else _format_value(agreement.fail_recall, Unit.RATIO)
    )
    kappa = _NOT_AVAILABLE if agreement.kappa is None else f"{agreement.kappa:.2f}"
    return (
        f"| {criterion} | {model_name} | {agreement.label_count} | {agreement.human_fail_count} "
        f"| {fail_recall} | {kappa} | {agreement.unjudged_count} | {usable} |"
    )


def _quality_lines(comparison: RunsComparison) -> list[str]:
    if comparison.quality is None:
        return ["採点: なし"]
    return [
        _format_judge(comparison.quality.judge),
        f"品質（正答率の差の 95% 区間の下限が "
        f"-{ACCEPTED_CORRECTNESS_DROP * 100:.0f} ポイントより上か）: {comparison.quality.verdict.value}",
        "正答率と品質の判定は、agreement の基準に届いた採点器のときだけ根拠に使う",
    ]


def _format_judge(judge: Judge) -> str:
    return (
        f"採点: {judge.provider}:{judge.model_name}"
        f"（指示文の版 {judge.instructions_sha256[:_VERSION_LENGTH]}）"
    )


def _format_judgement(judgement: RunJudgement) -> str:
    price = MODEL_PRICES.get(judgement.judge.model_name)
    cost = (
        _format_value(
            price.cost_usd(
                input_tokens=judgement.input_tokens, output_tokens=judgement.output_tokens
            ),
            Unit.USD,
        )
        if price
        else _NOT_AVAILABLE
    )
    return f"{_format_judge(judgement.judge)}、採点の費用: {cost}"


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
