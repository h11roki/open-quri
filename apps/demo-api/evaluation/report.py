"""指標と比較を Markdown の表にする"""

import statistics
from collections import Counter
from collections.abc import Sequence

from evaluation.agreement import RECOMMENDED_HUMAN_FAIL_COUNT, Agreement, AgreementReport
from evaluation.breakdown import PassRate
from evaluation.cases import CaseKind
from evaluation.comparison import (
    ACCEPTED_CORRECTNESS_DROP,
    CorrectnessComparison,
    MetricComparison,
    QuestionChange,
    RunsComparison,
)
from evaluation.estimates import Interval, percentile_95
from evaluation.lines import LINE_GOALS, GradedGroup, LineOutcome, LineResult, SideMeasurements
from evaluation.metrics import Goal, Metric, RunScore, Unit
from evaluation.prices import MODEL_PRICES
from evaluation.record import AgreementRecord
from evaluation.run_store import Judge, Run, RunJudgement, RunManifest

_NOT_AVAILABLE = "-"
_VERSION_LENGTH = 12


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


def format_breakdown_table(comparison: RunsComparison) -> str:
    before, after = comparison.before, comparison.after
    lines = [
        f"回答のモデルの温度: 前 {_format_temperature(before.manifest)}、"
        f"後 {_format_temperature(after.manifest)}",
        "",
        *(_correctness_lines(comparison.correctness) if comparison.correctness else ()),
        "数え方: 答えが無い質問の全部。採点に頼らず、半分を超える回で出典を付けた質問を 1 問と数える",
        "",
        "| 出典を付けて答えた数（答えが無い質問） | 前 | 後 |",
        "|---|---|---|",
        _sides_row(
            "出典を付けた質問",
            *(
                f"{len(side.cited_without_answer.case_ids)}/"
                f"{side.cited_without_answer.question_count} 問"
                for side in (before, after)
            ),
        ),
        _sides_row(
            "出典を付けた回答",
            *(
                f"{side.cited_without_answer.cited_answer_count}/"
                f"{side.cited_without_answer.answer_count} 件"
                for side in (before, after)
            ),
        ),
    ]
    return "\n".join(lines)


def format_question_changes(comparison: RunsComparison) -> str:
    """採点していない比較では空文字を返す"""
    correctness = comparison.correctness
    if correctness is None:
        return ""
    difference = correctness.smallest_visible_difference
    visible = _NOT_AVAILABLE if difference is None else _format_points(difference)
    lines = [
        "数え方: 半分を超える回で合格していた質問が、半分以下になれば悪化、逆なら直った。"
        "かっこの中は合格した回数と、回答に失敗した回数の変化",
        "",
        "| 合否が変わった質問 | 件数 | 質問 |",
        "|---|---|---|",
        *(
            f"| {label} | {len(changes)} 件 "
            f"| {'、'.join(map(_format_change, changes)) or _NOT_AVAILABLE} |"
            for label, changes in (
                ("悪化した質問", correctness.worsened),
                ("直った質問", correctness.improved),
            )
        ),
        "",
        f"見分けられる差の下限（正答率の差の 95% 区間の半分の幅。目安で、判定は上の表が優先）: {visible}",
    ]
    return "\n".join(lines)


def format_agreement_table(report: AgreementReport) -> str:
    lines = [
        _format_judge(report.judge),
        "",
        "| 基準 | 回答のモデル | ラベルの数 | 人の不合格 | 不合格の再現率 | κ | 採点できなかった回答 | 改善の根拠に |",
        "|---|---|---|---|---|---|---|---|",
    ]
    criteria = [one for one in (report.correctness, report.faithfulness) if one]
    for one in criteria:
        usable = "使える" if one.overall.is_usable else "使えない"
        lines.append(_agreement_row(one.criterion, "全体", one.overall, usable))
        lines.extend(
            _agreement_row(one.criterion, model_name, agreement, _NOT_AVAILABLE)
            for model_name, agreement in one.by_model.items()
        )
    lines.append("")
    lines.extend(f"{one.criterion}: {_format_agreement_details(one.overall)}" for one in criteria)
    return "\n".join(lines)


def format_agreement_summary(record: AgreementRecord | None, *, model_name: str) -> str:
    """正答率の隣に並べる、採点器と人の一致。record が None なら、一致の記録を渡していない"""
    if record is None:
        return "採点器と人の一致: 記録なし（正答率は暫定）"
    if model_name not in record.labeled_model_names:
        return "採点器と人の一致: 後の回答のモデルには人のラベルが無い（正答率を根拠にしない）"
    agreement = record.correctness
    usable = "基準に届いた" if agreement.is_usable else "基準に届かない（正答率を根拠にしない）"
    return (
        f"採点器と人の一致: {usable}。ラベル {agreement.label_count} 件、"
        f"不合格の再現率 {_format_ratio(agreement.fail_recall)}、κ {_format_kappa(agreement)}、"
        f"{_format_agreement_details(agreement)}"
    )


def _format_agreement_details(agreement: Agreement) -> str:
    note = (
        ""
        if agreement.has_enough_human_fails
        else f"（目安の {RECOMMENDED_HUMAN_FAIL_COUNT} 件未満）"
    )
    return (
        f"不合格の再現率の 95% 区間 {_format_interval(agreement.fail_recall_interval)}、"
        f"合格を通した割合 {_format_ratio(agreement.pass_recall)}、"
        f"一致率 {_format_ratio(agreement.match_rate)}、"
        f"人の不合格 {agreement.human_fail_count} 件{note}"
    )


def _format_kappa(agreement: Agreement) -> str:
    return _NOT_AVAILABLE if agreement.kappa is None else f"{agreement.kappa:.2f}"


def format_lines_table(
    side: SideMeasurements, results: Sequence[LineResult], *, title: str = "合格ライン"
) -> str:
    cited = side.cited_without_answer
    answered = f"回答 {side.answer_count} 件、失敗 {side.failed_answer_count} 件"
    rows = {
        "answerable_pass_rate": (
            "後だけの、答えがある質問の正答率",
            Unit.RATIO,
            _format_group(side.answerable),
        ),
        "unanswerable_pass_rate": (
            "後だけの、答えが無い質問の正答率",
            Unit.RATIO,
            _format_group(side.unanswerable),
        ),
        "cited_without_answer_questions": (
            "出典を付けて答えた質問（答えが無い質問）",
            Unit.COUNT,
            f"{cited.question_count} 問のうち。回答では {cited.cited_answer_count}/"
            f"{cited.answer_count} 件",
        ),
        "completed_p95_s": ("完了までの 95 パーセンタイル", Unit.SECONDS, answered),
        "mean_cost_usd": (
            "1 質問あたりの費用の平均",
            Unit.USD,
            "単価の表に無いモデル" if side.mean_cost_usd is None else answered,
        ),
    }

    def row(result: LineResult) -> str:
        label, unit, detail = rows[result.name]
        line = _format_line_value(result.line, unit)
        measured = (
            _NOT_AVAILABLE if result.measured is None else _format_line_value(result.measured, unit)
        )
        if measured == line and result.measured != result.line:
            measured = _format_unrounded(result.measured, unit)
        direction = "以上" if LINE_GOALS[result.name] is Goal.INCREASE else "以下"
        return f"| {label} | {measured}（{detail}） | {line} {direction} | {result.outcome.value} |"

    is_met = all(result.outcome is LineOutcome.MET for result in results)
    return "\n".join(
        [
            "数え方: 後の実行だけ。正答率は、後のすべての回で合否が決まった質問で、"
            "回答の失敗を不合格に数える。時間と費用は回答できた分",
            "",
            f"| {title} | 実測 | 線 | 判定 |",
            "|---|---|---|---|",
            *map(row, results),
            "",
            f"{title}: {'全部の線を満たした' if is_met else '満たしていない線か、判定できない線がある'}",
        ]
    )


def _format_group(group: GradedGroup) -> str:
    return (
        f"{group.passed_answer_count}/{group.answer_count} 回答、{group.question_count} 問、"
        f"95% 区間 {_format_interval(group.interval)}、"
        f"採点できずに外した質問 {group.ungraded_question_count} 問"
    )


def _format_line_value(value: float, unit: Unit) -> str:
    return f"{value:g} 問" if unit is Unit.COUNT else _format_value(value, unit)


def _format_unrounded(value: float, unit: Unit) -> str:
    match unit:
        case Unit.RATIO:
            return f"{value * 100:.10g}%"
        case Unit.COUNT:
            return f"{value:.10g} 問"
        case Unit.SECONDS:
            return f"{value:.10g} 秒"
        case Unit.USD:
            return f"${value:.10g}"


def _format_ratio(ratio: float | None) -> str:
    return _NOT_AVAILABLE if ratio is None else _format_value(ratio, Unit.RATIO)


def _agreement_row(criterion: str, model_name: str, agreement: Agreement, usable: str) -> str:
    return (
        f"| {criterion} | {model_name} | {agreement.label_count} | {agreement.human_fail_count} "
        f"| {_format_ratio(agreement.fail_recall)} | {_format_kappa(agreement)} "
        f"| {agreement.unjudged_count} | {usable} |"
    )


def _correctness_lines(correctness: CorrectnessComparison) -> list[str]:
    before, after = correctness.before, correctness.after
    excluded = (
        [f"採点できなかった回があり外した質問: {'、'.join(correctness.ungraded_case_ids)}"]
        if correctness.ungraded_case_ids
        else []
    )
    of_before, of_after = before.evidence, after.evidence
    evidence_rows = (
        ("根拠がそろった・合格", of_before.found_and_passed, of_after.found_and_passed),
        ("根拠がそろった・不合格", of_before.found_but_rejected, of_after.found_but_rejected),
        ("根拠が欠けた・合格", of_before.missed_but_passed, of_after.missed_but_passed),
        ("根拠が欠けた・不合格", of_before.missed_and_rejected, of_after.missed_and_rejected),
        ("回答の失敗", of_before.unanswered, of_after.unanswered),
    )
    return [
        f"数え方: 正答率の行と同じ質問 {before.overall.question_count} 件。"
        "回答の失敗は不合格に数える",
        *excluded,
        "",
        "| 正答率の内訳 | 前 | 後 |",
        "|---|---|---|",
        _sides_row("全体", _format_pass_rate(before.overall), _format_pass_rate(after.overall)),
        _sides_row("95% 区間", _format_interval(before.interval), _format_interval(after.interval)),
        _sides_row(
            "回ごとの標準偏差",
            *(
                _NOT_AVAILABLE
                if side.run_rate_stdev is None
                else _format_points(side.run_rate_stdev)
                for side in (before, after)
            ),
        ),
        _sides_row(
            "すべての回で合格した質問",
            *(
                f"{side.overall.always_passed_question_count}/{side.overall.question_count} 問"
                for side in (before, after)
            ),
        ),
        _sides_row(
            "答えがある質問",
            _format_pass_rate(before.answerable),
            _format_pass_rate(after.answerable),
        ),
        _sides_row(
            "答えが無い質問",
            _format_pass_rate(before.unanswerable),
            _format_pass_rate(after.unanswerable),
        ),
        *(
            _sides_row(kind, _format_pass_rate(rate), _format_pass_rate(after.by_kind[kind]))
            for kind, rate in before.by_kind.items()
        ),
        "",
        "数え方: 上と同じ質問のうち、答えがある質問の回答。正解の根拠の組が全部、"
        "検索に出たものを「根拠がそろった」とする",
        "",
        "| 検索と正誤 | 前 | 後 |",
        "|---|---|---|",
        *(
            _sides_row(label, f"{before_count} 件", f"{after_count} 件")
            for label, before_count, after_count in evidence_rows
        ),
        "",
    ]


def _sides_row(label: str, before: str, after: str) -> str:
    return f"| {label} | {before} | {after} |"


def _format_pass_rate(rate: PassRate) -> str:
    if rate.rate is None:
        return _NOT_AVAILABLE
    return (
        f"{_format_value(rate.rate, Unit.RATIO)}"
        f"（{rate.passed_answer_count}/{rate.answer_count} 回答）"
    )


def _format_interval(interval: Interval | None) -> str:
    if interval is None:
        return _NOT_AVAILABLE
    return f"{_format_value(interval.lower, Unit.RATIO)} 〜 {_format_value(interval.upper, Unit.RATIO)}"


def _format_points(ratio: float) -> str:
    return f"{ratio * 100:.1f} ポイント"


def _format_change(change: QuestionChange) -> str:
    before, after = change.before, change.after

    def transition(before_count: int, after_count: int) -> str:
        if before.run_count == after.run_count:
            return f"{before_count}→{after_count}"
        return f"{before_count}/{before.run_count}→{after_count}/{after.run_count}"

    unanswered = (
        f"、失敗 {transition(before.unanswered_count, after.unanswered_count)}"
        if before.unanswered_count or after.unanswered_count
        else ""
    )
    return f"{change.case_id}({transition(before.passed_count, after.passed_count)}{unanswered})"


def _format_temperature(manifest: RunManifest) -> str:
    match manifest.temperature:
        case None:
            return "記録なし"
        case float(value):
            return f"{value:g}"
        case unspecified:
            return unspecified


def _quality_lines(comparison: RunsComparison) -> list[str]:
    if comparison.correctness is None:
        return ["採点: なし"]
    return [
        _format_judge(comparison.correctness.quality.judge),
        f"品質（正答率の差の 95% 区間の下限が "
        f"-{ACCEPTED_CORRECTNESS_DROP * 100:.0f} ポイントより上か）: {comparison.correctness.quality.verdict.value}",
        "正答率と品質の判定は、agreement の基準に届いた採点器のときだけ根拠に使う",
    ]


def _format_judge(judge: Judge) -> str:
    return (
        f"採点: {judge.provider}:{judge.model_name}"
        f"（採点の指示の版 {judge.prompt_sha256[:_VERSION_LENGTH]}）"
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
