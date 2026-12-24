"""品質ゲートの結果を Markdown の表にする"""

from evaluation.gate import GateDecision
from evaluation.gate_record import FullSetRecord, GateRecord, RegressionCaseRecord, RegressionRecord
from evaluation.metrics import CORRECTNESS_LABEL
from evaluation.report import format_agreement_summary, format_lines_table


def format_gate_report(record: GateRecord | None, decision: GateDecision) -> str:
    """record が None なら、合否に使った記録が無いので、見つけたことだけを出す"""
    sections = [f"## 品質ゲート: {'通す' if decision.is_passed else '止める'}"]
    if decision.findings:
        sections.append(
            "\n".join(
                [
                    "| 判定 | 段階 | 見つけたこと |",
                    "|---|---|---|",
                    *(
                        f"| {one.severity.value} | {one.stage.value} | {_escape(one.message)} |"
                        for one in decision.findings
                    ),
                ]
            )
        )
    elif record is None:
        sections.append("答えを決めるコードも記録も変わっていないので、測り直しを求めない")
    if record:
        sections.append(_format_regression(record.regression))
        if record.full_set:
            sections.append(_format_full_set(record.full_set))
            sections.append(
                "### 段階 2: 絶対の下限\n\n"
                "次の表の「合格ライン」と「線」は、ここでは品質ゲートの下限（floor_lines.json）を指す\n\n"
                f"{format_lines_table(record.full_set.after_measurements, decision.floor_results)}"
            )
    return "\n\n".join(sections)


def _escape(message: str) -> str:
    """記録の文字は PR の側が書ける。改行で見出しや CI への命令を作らせない"""
    return " ".join(message.split()).replace("|", "\\|")


def _format_regression(record: RegressionRecord) -> str:
    side = record.side
    return "\n".join(
        [
            "### 段階 1: 退行ケース",
            "",
            f"モデル: {_escape(side.model_name)}、埋め込み: {_escape(side.embedding_model)}、"
            f"コミット: {_escape(side.git_commit[:7])}、測った日: {side.started_at[0]:%Y-%m-%d}",
            "",
            "| 質問 | 種類 | 合格 | 不合格 | 採点できなかった | 破ったルール |",
            "|---|---|---|---|---|---|",
            *map(_format_case, record.cases),
        ]
    )


def _format_case(case: RegressionCaseRecord) -> str:
    rules = "、".join(f"{rule} ×{count}" for rule, count in case.broken_rules.items()) or "-"
    return (
        f"| {_escape(case.case_id)} | {case.kind} | {case.passed_count}/{case.run_count} "
        f"| {case.failed_count} | {case.undecided_count} | {rules} |"
    )


def _format_full_set(record: FullSetRecord) -> str:
    comparison = record.comparison
    metric = next((one for one in comparison.metrics if one.label == CORRECTNESS_LABEL), None)
    lines = [
        "### 段階 2: 変更前との比較",
        "",
        f"前: コミット {_escape(comparison.before.git_commit[:7])}、後: コミット "
        f"{_escape(comparison.after.git_commit[:7])}",
    ]
    if metric and metric.before_mean is not None and metric.after_mean is not None:
        lines.append(
            f"正答率: 前 {metric.before_mean:.1%} → 後 {metric.after_mean:.1%}"
            f"（比べた質問 {metric.question_count} 件）"
        )
    if metric and metric.interval:
        lines.append(
            f"差の 95% 区間: {metric.interval.lower * 100:+.1f} 〜 "
            f"{metric.interval.upper * 100:+.1f} ポイント"
        )
    if comparison.correctness:
        stdevs = [
            "-" if side.run_rate_stdev is None else f"{side.run_rate_stdev * 100:.1f} ポイント"
            for side in (comparison.correctness.before, comparison.correctness.after)
        ]
        lines.append(f"回ごとの標準偏差: 前 {stdevs[0]}、後 {stdevs[1]}")
    lines.append(
        format_agreement_summary(comparison.agreement, model_name=comparison.after.model_name)
    )
    return "\n".join([*lines[:2], *(f"- {line}" for line in lines[2:])])
