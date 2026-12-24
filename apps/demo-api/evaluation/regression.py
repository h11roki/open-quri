"""退行ケースを測った実行から、質問ごとに合格した回と破ったルールを数える。ルールは docs/adr/0007-quality-gate.md"""

from collections import Counter
from collections.abc import Mapping, Sequence

from evaluation.cases import Answerable, EvalCase
from evaluation.gate_record import (
    GateError,
    RegressionCaseRecord,
    RegressionRecord,
    RegressionRule,
    measured_conditions,
)
from evaluation.metrics import CORRECTNESS_LABEL, score_run
from evaluation.record import SideRecord
from evaluation.run_store import Answered, CaseResult, Run


def record_regression(runs: Sequence[Run], *, fingerprint: str) -> RegressionRecord:
    """
    Raises:
        GateError: 質問、コミット、モデル、索引、採点器などのどれかが違う実行が混ざっている、
            同じ実行が 2 回ある
    """
    sides = [SideRecord.from_runs([run]) for run in runs]
    if (
        any(run.cases != runs[0].cases for run in runs)
        or len({(side.git_commit, side.judge, measured_conditions(side)) for side in sides}) > 1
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
