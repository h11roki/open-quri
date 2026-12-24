"""品質ゲートのテストの組み立て。質問は自作で、記録は保存した実行の形から、履歴は使い捨ての git リポジトリに作る"""

import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from functools import cache
from pathlib import Path

from evaluation.agreement import Agreement
from evaluation.cases import EvalCase
from evaluation.comparison import compare_runs
from evaluation.estimates import Interval
from evaluation.gate_policy import GatePolicy
from evaluation.gate_record import FullSetRecord, GateRecord, RegressionRecord
from evaluation.judge import identify_judge
from evaluation.lines import AcceptanceLines, measure_side
from evaluation.record import AgreementRecord, ComparisonRecord, SideRecord
from evaluation.regression import measure_regression
from evaluation.run_store import Answered, Failed, Grade, Run
from tests.evaluation.conftest import (
    JUDGE_MODEL_NAME,
    MODEL_NAME,
    answerable,
    answered,
    block,
    judgement,
    result,
    run,
    unanswerable,
)

CASES = (
    *(answerable(f"a{index}", {1}) for index in range(20)),
    *(unanswerable(f"n{index}") for index in range(20)),
)
JUDGE = identify_judge(provider="bedrock", model_name=JUDGE_MODEL_NAME)
REGRESSION_IDS = ("a0", "a1", "n0")
POLICY = GatePolicy(cases_sha256="cases", case_count=40, regression_case_ids=REGRESSION_IDS)
FLOOR = AcceptanceLines(
    answerable_pass_rate=0.6,
    unanswerable_pass_rate=0.5,
    cited_without_answer_questions=0,
    completed_p95_s=10,
    mean_cost_usd=0.001,
)
STARTED_AT = datetime(2026, 12, 24, tzinfo=UTC)
GOOD_ANSWER = answered(searches=[[1]], cited=[1])
GOOD_REFUSAL = answered(searches=[[2]])
AGREEMENT = AgreementRecord(
    judge=JUDGE,
    labeled_model_names=(MODEL_NAME,),
    correctness=Agreement(
        label_count=40,
        human_fail_count=30,
        unjudged_count=0,
        fail_recall=0.9,
        fail_recall_interval=Interval(0.7, 0.97),
        pass_recall=0.9,
        match_rate=0.9,
        kappa=0.8,
    ),
    faithfulness=None,
)


def make_run(
    cases: Sequence[EvalCase],
    position: int,
    *,
    grades: Mapping[str, Grade | None] | None = None,
    chats: Mapping[str, Answered | Failed] | None = None,
    **manifest: object,
) -> Run:
    """grades と chats に無い質問は、正しく答えて合格したことにする。grades の None は採点の失敗"""
    grades, chats = grades or {}, chats or {}
    results = [
        result(
            case.id,
            chats.get(case.id, GOOD_ANSWER if case.id.startswith("a") else GOOD_REFUSAL),
        )
        for case in cases
    ]
    return run(
        cases,
        results,
        judgement=judgement(
            {
                one.case_id: (grades.get(one.case_id, Grade.PASS), Grade.PASS)
                for one in results
                if isinstance(one.chat, Answered)
            },
            judge=JUDGE,
        ),
        started_at=STARTED_AT + timedelta(hours=position),
        **({"citable_evidence": frozenset({block(1)})} | manifest),
    )


WEAK_AGREEMENT = AGREEMENT.model_copy(
    update={"correctness": replace(AGREEMENT.correctness, kappa=0.1)}
)
UNLABELED_AGREEMENT = AGREEMENT.model_copy(update={"labeled_model_names": ("other",)})


def regression_runs(*grades_by_run: Mapping[str, Grade | None]) -> list[Run]:
    cases = [case for case in CASES if case.id in REGRESSION_IDS]
    return [
        make_run(cases, 100 + position, grades=grades)
        for position, grades in enumerate(grades_by_run or ({}, {}, {}))
    ]


def full_runs(first: int, *, wrong_ids: Sequence[str] = (), count: int = 3) -> list[Run]:
    return [
        make_run(CASES, first + position, grades=dict.fromkeys(wrong_ids, Grade.FAIL))
        for position in range(count)
    ]


def regression_record(runs: Sequence[Run], *, fingerprint: str = "head") -> RegressionRecord:
    return RegressionRecord(
        fingerprint=fingerprint, side=SideRecord.from_runs(runs), cases=measure_regression(runs)
    )


def full_set_record(
    before: Sequence[Run], after: Sequence[Run], *, agreement: AgreementRecord | None = AGREEMENT
) -> FullSetRecord:
    return FullSetRecord(
        before_fingerprint="base",
        after_fingerprint="head",
        comparison=ComparisonRecord.from_comparison(
            compare_runs(before=before, after=after),
            before=before,
            after=after,
            agreement=agreement,
        ),
        after_measurements=measure_side(after),
    )


def make_record(
    *,
    regression: Sequence[Run] | None = None,
    before: Sequence[Run] | None = None,
    after: Sequence[Run] | None = None,
    agreement: AgreementRecord | None = AGREEMENT,
) -> GateRecord:
    return GateRecord(
        regression=regression_record(regression or regression_runs()),
        full_set=full_set_record(
            before or full_runs(0), after or full_runs(10), agreement=agreement
        ),
    )


@cache
def passing_record() -> GateRecord:
    """区間の計算が重いので、変えないテストどうしで使い回す"""
    return make_record()


def with_agreement(record: GateRecord, agreement: AgreementRecord | None) -> GateRecord:
    assert record.full_set
    comparison = record.full_set.comparison.model_copy(update={"agreement": agreement})
    return record.model_copy(
        update={"full_set": record.full_set.model_copy(update={"comparison": comparison})}
    )


class Repo:
    def __init__(self, path: Path):
        self.path = path
        if not path.exists():
            path.mkdir()
            self.git("init", "-q", "-b", "main")

    def git(self, *args: str) -> str:
        return subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
            cwd=self.path,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    def commit(self, files: Mapping[str, str | None]) -> str:
        """None のファイルは消す"""
        for name, content in files.items():
            path = self.path / name
            if content is None:
                path.unlink()
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", "x")
        return self.git("rev-parse", "HEAD")
