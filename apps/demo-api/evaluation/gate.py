"""品質ゲートの段階 1 と 2 の合否。線と理由は docs/adr/0007-quality-gate.md"""

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

from evaluation.cases import Answerable, EvalCase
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
    RegressionRule,
)
from evaluation.lines import AcceptanceLines, LineOutcome, LineResult, check_lines
from evaluation.metrics import CORRECTNESS_LABEL, score_run
from evaluation.record import ComparisonRecord, SideRecord
from evaluation.run_store import Answered, CaseResult, Run


class Severity(Enum):
    STOP = "止める"
    CAUTION = "注意"


class Stage(Enum):
    CHECK = "照合"
    REGRESSION = "段階 1"
    FULL_SET = "段階 2"


class GateError(Exception):
    """品質ゲートに渡せない組み合わせの実行"""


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


def record_regression(runs: Sequence[Run], *, fingerprint: str) -> RegressionRecord:
    """
    Raises:
        GateError: 質問、コミット、モデル、索引、採点器などのどれかが違う実行が混ざっている、
            同じ実行が 2 回ある
    """
    sides = [SideRecord.from_runs([run]) for run in runs]
    if (
        any(run.cases != runs[0].cases for run in runs)
        or len({(side.git_commit, side.judge, _conditions(side)) for side in sides}) > 1
    ):
        raise GateError("退行ケースの実行に、条件の違うものが混ざっています")
    if len({run.manifest.started_at for run in runs}) < len(runs):
        raise GateError("退行ケースの同じ実行が 2 回渡されています")
    return RegressionRecord(
        fingerprint=fingerprint, side=SideRecord.from_runs(runs), cases=measure_regression(runs)
    )


def measure_regression(runs: Sequence[Run]) -> tuple[RegressionCaseRecord, ...]:
    """同じ退行ケースを測った実行から、質問ごとに合格した回と破ったルールを数える"""
    values_by_run = [
        {metric.label: metric.values for metric in score_run(run).metrics} for run in runs
    ]
    records = []
    for position, case in enumerate(runs[0].cases):
        broken_by_run = [
            _broken_rules(case, run.results[position], values)
            for run, values in zip(runs, values_by_run, strict=True)
        ]
        failed_count = sum(map(bool, broken_by_run))
        undecided_count = sum(
            not broken and case.id not in values.get(CORRECTNESS_LABEL, {})
            for broken, values in zip(broken_by_run, values_by_run, strict=True)
        )
        records.append(
            RegressionCaseRecord(
                case_id=case.id,
                kind=case.kind,
                passed_count=len(runs) - failed_count - undecided_count,
                failed_count=failed_count,
                undecided_count=undecided_count,
                broken_rules=Counter(rule for broken in broken_by_run for rule in broken),
            )
        )
    return tuple(records)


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
    agreement, after = comparison.agreement, comparison.after
    return (
        agreement is not None
        and agreement.judge == after.judge
        and agreement.is_usable_for(after.model_name)
    )


def _broken_rules(
    case: EvalCase, result: CaseResult, values: Mapping[str, Mapping[str, float]]
) -> list[RegressionRule]:
    chat = result.chat
    if not isinstance(chat, Answered):
        return [RegressionRule.ANSWERED]
    kept = {
        RegressionRule.SEARCHED: bool(chat.searches),
        RegressionRule.SEARCHES_SUCCEEDED: chat.failed_search_count == 0,
        RegressionRule.CORRECT: values.get(CORRECTNESS_LABEL, {}).get(case.id) != 0,
    }
    if isinstance(case.expectation, Answerable):
        kept[RegressionRule.EVIDENCE_FOUND] = values["根拠の再現率"][case.id] == 1
        kept[RegressionRule.EVIDENCE_CITED] = values["出典の再現率"].get(case.id) != 0
    else:
        kept[RegressionRule.NOTHING_CITED] = values["答えが無い質問に付いた出典の数"][case.id] == 0
    return [rule for rule, is_kept in kept.items() if not is_kept]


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
            f"{'、'.join(map(_format_dropped, dropped))}"
        )
    undecided = [case for case in record.cases if not case.is_dropped and not case.is_kept]
    if undecided:
        yield stop(
            "合否が決まらない退行ケースがある（採点し直す）: "
            f"{'、'.join(case.case_id for case in undecided)}"
        )


def _format_dropped(case: RegressionCaseRecord) -> str:
    rules = "、".join(f"{rule} ×{count}" for rule, count in case.broken_rules.items())
    return f"{case.case_id}（{case.run_count} 回中 {case.failed_count} 回不合格。破ったルール: {rules}）"


def _find_side_problems(side: SideRecord, policy: GatePolicy) -> Iterator[str]:
    run_count = len(side.started_at)
    if run_count < REQUIRED_RUN_COUNT:
        yield f"{run_count} 回しか測っていない（{REQUIRED_RUN_COUNT} 回要る）"
    if side.uncommitted_changes:
        yield "未コミットの変更がある実行なので、測ったコードを確かめられない"
    if side.cases_sha256 != policy.cases_sha256:
        yield "調整用の評価セットと違う質問で測っている"


def _check_same_conditions(
    regression: RegressionRecord, full_set: FullSetRecord
) -> Iterator[Finding]:
    before, after = full_set.comparison.before, full_set.comparison.after
    if (regression.fingerprint, _conditions(regression.side), regression.side.judge) != (
        full_set.after_fingerprint,
        _conditions(after),
        after.judge,
    ):
        yield Finding(
            Severity.STOP,
            Stage.FULL_SET,
            "段階 1 と 2 で測った条件が違う（コード、モデル、温度、埋め込み、索引、採点器のどれか）",
        )
    if _conditions(before) != _conditions(after):
        yield Finding(
            Severity.CAUTION,
            Stage.FULL_SET,
            "前後でモデル、温度、埋め込み、索引のどれかが違う。コードだけの差ではない",
        )


def _conditions(side: SideRecord) -> tuple[object, ...]:
    return (
        side.llm_provider,
        side.model_name,
        side.temperature,
        side.embedding_model,
        side.index_sha256,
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
    metric = next((one for one in comparison.metrics if one.label == CORRECTNESS_LABEL), None)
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
