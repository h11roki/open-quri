"""指標を Markdown の表にする"""

import math
import statistics
from collections import Counter

from evaluation.cases import CaseKind
from evaluation.metrics import Metric, RunScore, Unit
from evaluation.run_store import Run

_NOT_AVAILABLE = "-"


def percentile_95(values: list[float]) -> float:
    """95 パーセンタイル（最近順位法。実際に測った値のどれかになる）"""
    return sorted(values)[math.ceil(len(values) * 0.95) - 1]


def format_run_table(run: Run, score: RunScore) -> str:
    manifest = run.manifest
    kinds = Counter(case.kind for case in run.cases)
    changes = "（未コミットの変更あり）" if manifest.uncommitted_changes else ""
    lines = [
        f"モデル: {manifest.model_name}、埋め込み: {manifest.embedding_model}、"
        f"コミット: {manifest.git_commit[:7]}{changes}",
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
            return f"${value:.6f}"
