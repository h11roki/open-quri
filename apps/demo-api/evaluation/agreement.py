"""採点器と人の判定の一致を測る。使ってよい基準は docs/adr/0002-rag-evaluation.md"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import ValidationError

from evaluation.cases import FrozenModel
from evaluation.estimates import Interval, wilson_interval
from evaluation.run_store import (
    CaseJudgement,
    CriterionJudgement,
    Grade,
    Judge,
    Judged,
    JudgementFailed,
    Run,
)

_REQUIRED_FAIL_RECALL = 0.8
_REQUIRED_KAPPA = 0.6
RECOMMENDED_HUMAN_FAIL_COUNT = 30


class AgreementError(Exception):
    """ラベルを読めない、またはラベルと採点が対応しない"""


class Label(FrozenModel):
    """1 つの回答への人の判定。同じ質問でも回ごとに回答が違うので、実行は開始時刻で見分ける

    faithfulness が None なら、人は忠実さを見ていない。
    """

    run_started_at: datetime
    case_id: str
    correctness: Literal[Grade.PASS, Grade.FAIL]
    faithfulness: Literal[Grade.PASS, Grade.FAIL] | None = None


@dataclass(frozen=True)
class Agreement:
    """人の不合格が無ければ fail_recall は None、合格が無ければ pass_recall は None、
    偶然の一致と区別できなければ kappa は None

    unjudged_count は、採点できなかった回答の数。人と食い違ったものとして、ほかの値に数える。
    """

    label_count: int
    human_fail_count: int
    unjudged_count: int
    fail_recall: float | None
    fail_recall_interval: Interval | None
    pass_recall: float | None
    match_rate: float
    kappa: float | None

    @property
    def has_enough_human_fails(self) -> bool:
        return self.human_fail_count >= RECOMMENDED_HUMAN_FAIL_COUNT

    @property
    def is_usable(self) -> bool:
        return (
            self.fail_recall is not None
            and self.kappa is not None
            and self.fail_recall >= _REQUIRED_FAIL_RECALL
            and self.kappa >= _REQUIRED_KAPPA
        )


@dataclass(frozen=True)
class CriterionAgreement:
    criterion: str
    overall: Agreement
    by_model: dict[str, Agreement]


@dataclass(frozen=True)
class AgreementReport:
    judge: Judge
    correctness: CriterionAgreement
    faithfulness: CriterionAgreement | None


@dataclass(frozen=True)
class _LabeledAnswer:
    model_name: str
    label: Label
    judgement: CaseJudgement


def load_labels(path: Path) -> tuple[Label, ...]:
    """1 行 1 件の JSONL を読む。

    Raises:
        AgreementError: ファイルを読めない、空、形が違う
    """
    try:
        lines = path.read_text(encoding="utf-8").split("\n")
    except (OSError, UnicodeDecodeError) as e:
        raise AgreementError(f"ラベルを読めません: {path}: {e}") from e
    labels = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            labels.append(Label.model_validate_json(line))
        except ValidationError as e:
            raise AgreementError(f"{path}:{line_number}: {e}") from e
    if not labels:
        raise AgreementError(f"ラベルがありません: {path}")
    return tuple(labels)


def measure_agreement(runs: Sequence[Run], labels: Sequence[Label]) -> AgreementReport:
    """ラベルの付いた回答だけで、正答と忠実さの一致を測る。忠実さは、ラベルが無ければ None。

    Raises:
        AgreementError: 採点していない実行か、採点器の違う実行がある。ラベルが重複しているか、
            対応する回答が無い
    """
    judge = _shared_judge(runs)
    answers = _match(runs, labels)
    faithfulness_pairs = [
        (answer.model_name, human, answer.judgement.faithfulness)
        for answer in answers
        if (human := answer.label.faithfulness)
    ]
    return AgreementReport(
        judge=judge,
        correctness=_measure_criterion(
            "正答",
            [
                (answer.model_name, answer.label.correctness, answer.judgement.correctness)
                for answer in answers
            ],
        ),
        faithfulness=_measure_criterion("忠実さ", faithfulness_pairs)
        if faithfulness_pairs
        else None,
    )


def _shared_judge(runs: Sequence[Run]) -> Judge:
    judges = {run.judgement.judge if run.judgement else None for run in runs}
    if len(judges) > 1:
        raise AgreementError("採点器の違う実行か、採点していない実行が混ざっています")
    judge = judges.pop()
    if judge is None:
        raise AgreementError("採点していない実行です。先に judge で採点してください")
    return judge


def _match(runs: Sequence[Run], labels: Sequence[Label]) -> list[_LabeledAnswer]:
    if len({run.manifest.started_at for run in runs}) < len(runs):
        raise AgreementError("同じ実行が 2 回渡されています")
    judged = {
        (run.manifest.started_at, case.case_id): (run.manifest.model_name, case)
        for run in runs
        if run.judgement
        for case in run.judgement.cases
    }

    answers: dict[tuple[datetime, str], _LabeledAnswer] = {}
    for label in labels:
        key = (label.run_started_at, label.case_id)
        name = f"{label.run_started_at.isoformat()} の {label.case_id}"
        if key in answers:
            raise AgreementError(f"ラベルが重複しています: {name}")
        if key not in judged:
            raise AgreementError(f"ラベルに対応する回答がありません: {name}")
        model_name, judgement = judged[key]
        answers[key] = _LabeledAnswer(model_name, label, judgement)
    return list(answers.values())


type _Pair = tuple[str, Grade, CriterionJudgement]


def _measure_criterion(criterion: str, pairs: Sequence[_Pair]) -> CriterionAgreement:
    models = dict.fromkeys(model_name for model_name, _, _ in pairs)
    return CriterionAgreement(
        criterion=criterion,
        overall=_measure(pairs),
        by_model={
            model_name: _measure([pair for pair in pairs if pair[0] == model_name])
            for model_name in models
        },
    )


def _measure(pairs: Sequence[_Pair]) -> Agreement:
    failed = [
        (
            human is Grade.FAIL,
            judgement.grade is not Grade.PASS
            if isinstance(judgement, Judged)
            else human is Grade.PASS,
        )
        for _, human, judgement in pairs
    ]
    human_fail_count = sum(human for human, _ in failed)
    human_pass_count = len(failed) - human_fail_count
    found_fail_count = sum(human and judge for human, judge in failed)
    passed_through_count = sum(not human and not judge for human, judge in failed)
    return Agreement(
        label_count=len(failed),
        human_fail_count=human_fail_count,
        unjudged_count=sum(isinstance(judgement, JudgementFailed) for _, _, judgement in pairs),
        fail_recall=found_fail_count / human_fail_count if human_fail_count else None,
        fail_recall_interval=wilson_interval(found_fail_count, human_fail_count)
        if human_fail_count
        else None,
        pass_recall=passed_through_count / human_pass_count if human_pass_count else None,
        match_rate=(found_fail_count + passed_through_count) / len(failed),
        kappa=_kappa(failed),
    )


def _kappa(failed: Sequence[tuple[bool, bool]]) -> float | None:
    if not failed:
        return None
    human_rate = sum(human for human, _ in failed) / len(failed)
    judge_rate = sum(judge for _, judge in failed) / len(failed)
    observed = sum(human == judge for human, judge in failed) / len(failed)
    expected = human_rate * judge_rate + (1 - human_rate) * (1 - judge_rate)
    return None if expected == 1 else (observed - expected) / (1 - expected)
