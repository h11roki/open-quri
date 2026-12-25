"""品質ゲートの段階 1 と 2 の合否。線と理由は docs/adr/0007-quality-gate.md"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from enum import Enum

from evaluation.comparison import (
    ACCEPTED_CORRECTNESS_DROP,
    REQUIRED_QUESTION_PERCENT,
    REQUIRED_RUN_COUNT,
    Verdict,
)
from evaluation.gate_policy import GatePolicy
from evaluation.gate_record import (
    FullSetRecord,
    GateRecord,
    RegressionCaseRecord,
    RegressionRecord,
    find_correctness_metric,
    measured_conditions,
)
from evaluation.lines import AcceptanceLines, LineOutcome, LineResult, check_lines
from evaluation.record import ComparisonRecord, SideRecord


class Severity(Enum):
    STOP = "止める"
    CAUTION = "注意"


class Stage(Enum):
    CHECK = "照合"
    REGRESSION = "段階 1"
    FULL_SET = "段階 2"


@dataclass(frozen=True)
class Finding:
    severity: Severity
    stage: Stage
    message: str


@dataclass(frozen=True)
class GateDecision:
    """floor_results は、段階 2 を測っていなければ空"""

    findings: tuple[Finding, ...]
    floor_results: tuple[LineResult, ...] = ()

    @property
    def is_passed(self) -> bool:
        return all(one.severity is not Severity.STOP for one in self.findings)


def decide_gate(record: GateRecord, *, policy: GatePolicy, floor: AcceptanceLines) -> GateDecision:
    """記録の数字だけから合否を決める。記録に書かれた判定の文字は、通す理由に使わない"""
    regression = tuple(_check_regression(record.regression, policy))
    if record.full_set is None:
        missing = Finding(Severity.STOP, Stage.FULL_SET, "調整用の全件を測っていない")
        return GateDecision(findings=(*regression, missing))
    floor_results = check_lines(
        record.full_set.after_measurements,
        floor,
        is_judge_usable=is_judge_confirmed(record.full_set.comparison),
    )
    return GateDecision(
        findings=(
            *regression,
            *_check_same_conditions(record.regression, record.full_set),
            *_check_sides(record.full_set.comparison, policy),
            *_check_correctness(record.full_set.comparison, policy),
            *_check_floor(floor_results),
        ),
        floor_results=floor_results,
    )


def is_judge_confirmed(comparison: ComparisonRecord) -> bool:
    return find_judge_problem(comparison) is None


def find_judge_problem(comparison: ComparisonRecord) -> str | None:
    """採点器を人と照合できていない理由と、次にすること。照合できていれば None"""
    agreement, after = comparison.agreement, comparison.after
    if agreement is None or agreement.judge != after.judge:
        return "採点に使った採点器の、人との一致の記録が無い。--agreement を付けて記録を書き直す"
    if not agreement.correctness.is_usable:
        return (
            "採点器と人の一致が基準に届いていない。人のラベルが足りなければ足す。"
            "採点器を直したら、新しい人のラベルで照合し直す"
        )
    if not agreement.is_usable_for(after.model_name):
        return (
            f"後の回答のモデル（{after.model_name}）に、人のラベルが無い。"
            "このモデルの回答に人のラベルを付けて照合し直す"
        )
    return None


def _check_regression(record: RegressionRecord, policy: GatePolicy) -> Iterator[Finding]:
    def stop(message: str) -> Finding:
        return Finding(Severity.STOP, Stage.REGRESSION, message)

    for message in _find_side_problems(record.side, policy):
        yield stop(message)
    case_ids = [case.case_id for case in record.cases]
    if sorted(case_ids) != sorted(policy.regression_case_ids):
        yield stop(
            f"退行ケースが一覧と違う: 一覧は {len(policy.regression_case_ids)} 件、"
            f"記録は {len(case_ids)} 件"
        )
    dropped = [case for case in record.cases if case.is_dropped]
    if dropped:
        yield stop(
            f"退行ケース {len(record.cases)} 件中 {len(dropped)} 件が落ちた: "
            f"{'、'.join(map(_describe_dropped, dropped))}"
        )
    undecided = [case for case in record.cases if not case.is_dropped and not case.is_kept]
    if undecided:
        yield stop(
            "合否が決まらない退行ケースがある（採点し直す）: "
            f"{'、'.join(case.case_id for case in undecided)}"
        )


def _describe_dropped(case: RegressionCaseRecord) -> str:
    return (
        f"{case.case_id}（{case.run_count} 回中 {case.failed_count} 回不合格。"
        f"破ったルール: {case.broken_rules_text}）"
    )


def _find_side_problems(side: SideRecord, policy: GatePolicy) -> Iterator[str]:
    run_count = len(side.started_at)
    if run_count < REQUIRED_RUN_COUNT:
        yield f"{run_count} 回しか測っていない（{REQUIRED_RUN_COUNT} 回要る）"
    if run_count > REQUIRED_RUN_COUNT:
        yield f"{run_count} 回測っている（{REQUIRED_RUN_COUNT} 回でなければ判定しない）"
    if side.uncommitted_changes:
        yield "未コミットの変更がある実行なので、測ったコードを確かめられない"
    if side.cases_sha256 != policy.cases_sha256:
        yield "調整用の評価セットと違う質問で測っている"


def _check_same_conditions(
    regression: RegressionRecord, full_set: FullSetRecord
) -> Iterator[Finding]:
    before, after = full_set.comparison.before, full_set.comparison.after
    if (regression.fingerprint, measured_conditions(regression.side), regression.side.judge) != (
        full_set.after_fingerprint,
        measured_conditions(after),
        after.judge,
    ):
        yield Finding(
            Severity.STOP,
            Stage.FULL_SET,
            "段階 1 と 2 で測った条件が違う（コード、モデル、温度、埋め込み、索引、採点器のどれか）",
        )
    if measured_conditions(before) != measured_conditions(after):
        yield Finding(
            Severity.CAUTION,
            Stage.FULL_SET,
            "前後でモデル、温度、埋め込み、索引のどれかが違う。コードだけの差ではない",
        )


def _check_sides(comparison: ComparisonRecord, policy: GatePolicy) -> Iterator[Finding]:
    for label, side in (("前", comparison.before), ("後", comparison.after)):
        for message in _find_side_problems(side, policy):
            yield Finding(Severity.STOP, Stage.FULL_SET, f"{label}: {message}")
        if side.outcomes is not None and len(side.outcomes) != policy.case_count:
            yield Finding(
                Severity.STOP,
                Stage.FULL_SET,
                f"{label}: 調整用の評価セットと違う件数を測っている: "
                f"{len(side.outcomes)} 件（{policy.case_count} 件要る）",
            )


def _check_correctness(comparison: ComparisonRecord, policy: GatePolicy) -> Iterator[Finding]:
    metric = find_correctness_metric(comparison)
    correctness = comparison.correctness
    if (
        metric is None
        or correctness is None
        or metric.interval is None
        or metric.before_mean is None
        or metric.after_mean is None
        or metric.verdict is Verdict.UNDECIDABLE
        or metric.question_count * 100 < policy.case_count * REQUIRED_QUESTION_PERCENT
    ):
        count = metric.question_count if metric else 0
        yield Finding(
            Severity.STOP,
            Stage.FULL_SET,
            f"正答率の差を判定できない: 比べられた質問は {policy.case_count} 件中 {count} 件",
        )
        return
    difference = (
        f"{metric.before_mean:.1%} → {metric.after_mean:.1%}"
        f"（差の 95% 区間 {metric.interval.lower * 100:+.1f} 〜 "
        f"{metric.interval.upper * 100:+.1f} ポイント）"
    )
    if metric.interval.upper < 0:
        yield Finding(Severity.STOP, Stage.FULL_SET, f"正答率が悪化した: {difference}")
    elif metric.interval.lower <= -ACCEPTED_CORRECTNESS_DROP:
        yield Finding(
            Severity.CAUTION, Stage.FULL_SET, f"品質を保ったと示せない: 正答率 {difference}"
        )
    if correctness.worsened_case_ids:
        yield Finding(
            Severity.CAUTION,
            Stage.FULL_SET,
            f"半分以下の回でしか合格しなくなった質問: {'、'.join(correctness.worsened_case_ids)}",
        )


def _check_floor(results: Sequence[LineResult]) -> Iterator[Finding]:
    unconfirmed = [one for one in results if one.outcome is LineOutcome.JUDGE_UNCONFIRMED]
    if unconfirmed:
        yield Finding(
            Severity.CAUTION,
            Stage.FULL_SET,
            f"採点器が未確認なので、正答率の下限では止めない: {_format_lines(unconfirmed)}",
        )
    unpriced = [one for one in results if one.name == "mean_cost_usd" and one.measured is None]
    if unpriced:
        yield Finding(
            Severity.STOP,
            Stage.FULL_SET,
            "費用の下限を判定できない。単価の表（prices.py）に無いモデルなら、先に単価を足す",
        )
    for outcome, message in (
        (LineOutcome.MISSED, "絶対の下限を満たさない"),
        (LineOutcome.NOT_ENOUGH_DATA, "件数か回数が足りず、絶対の下限を判定できない"),
    ):
        matched = [one for one in results if one.outcome is outcome and one not in unpriced]
        if matched:
            yield Finding(Severity.STOP, Stage.FULL_SET, f"{message}: {_format_lines(matched)}")


def _format_lines(results: Sequence[LineResult]) -> str:
    return "、".join(
        f"{one.name}（実測 {'-' if one.measured is None else f'{one.measured:.4g}'}、"
        f"下限 {one.line:g}）"
        for one in results
    )
