"""機械が読む記録。質問、要点、回答、採点の理由、教材のブロック ID は入れない"""

from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Self

from pydantic import ValidationError

from evaluation.agreement import Agreement, AgreementReport
from evaluation.breakdown import (
    CitedWithoutAnswer,
    CorrectnessBreakdown,
    EvidenceOutcomes,
    PassRate,
    QuestionOutcome,
    count_cited_without_answer,
    question_outcomes,
)
from evaluation.cases import CaseKind, FrozenModel
from evaluation.comparison import (
    CorrectnessComparison,
    MetricComparison,
    QualityVerdict,
    RunsComparison,
    Verdict,
)
from evaluation.estimates import Interval
from evaluation.lines import LineResult
from evaluation.metrics import score_run
from evaluation.run_store import Judge, ProviderDefault, Run


class RecordError(Exception):
    """記録を書けない、または読めない"""


class AgreementRecord(FrozenModel):
    """labeled_model_names は、人が回答を見たモデル。ほかのモデルの採点は確かめていない"""

    judge: Judge
    labeled_model_names: tuple[str, ...]
    correctness: Agreement
    faithfulness: Agreement | None

    def is_usable_for(self, model_name: str) -> bool:
        return self.correctness.is_usable and model_name in self.labeled_model_names

    @classmethod
    def from_report(cls, report: AgreementReport) -> Self:
        return cls(
            judge=report.judge,
            labeled_model_names=tuple(report.correctness.by_model),
            correctness=report.correctness.overall,
            faithfulness=report.faithfulness.overall if report.faithfulness else None,
        )


class SideRecord(FrozenModel):
    """片側の実行の条件と、質問ごとの正答の数。outcomes は、採点していなければ None"""

    started_at: tuple[datetime, ...]
    git_commit: str
    uncommitted_changes: bool
    llm_provider: str
    model_name: str
    temperature: float | ProviderDefault | None
    embedding_model: str
    index_sha256: str
    cases_sha256: str
    judge: Judge | None
    failed_question_count: int
    failed_search_count: int
    failed_judgement_count: int
    outcomes: tuple[QuestionOutcome, ...] | None
    cited_without_answer: CitedWithoutAnswer

    @classmethod
    def from_runs(cls, runs: Sequence[Run]) -> Self:
        manifest, judgement = runs[0].manifest, runs[0].judgement
        scores = [score_run(run) for run in runs]
        return cls(
            started_at=tuple(run.manifest.started_at for run in runs),
            git_commit=manifest.git_commit,
            uncommitted_changes=manifest.uncommitted_changes,
            llm_provider=manifest.llm_provider,
            model_name=manifest.model_name,
            temperature=manifest.temperature,
            embedding_model=manifest.embedding_model,
            index_sha256=manifest.index_sha256,
            cases_sha256=manifest.cases_sha256,
            judge=judgement.judge if judgement else None,
            failed_question_count=sum(score.failed_question_count for score in scores),
            failed_search_count=sum(score.failed_search_count for score in scores),
            failed_judgement_count=sum(score.failed_judgement_count for score in scores),
            outcomes=question_outcomes(runs) if judgement else None,
            cited_without_answer=count_cited_without_answer(runs),
        )


class PassRateRecord(FrozenModel):
    rate: float | None
    passed_answer_count: int
    answer_count: int
    always_passed_question_count: int
    question_count: int

    @classmethod
    def from_rate(cls, rate: PassRate) -> Self:
        return cls(
            rate=rate.rate,
            passed_answer_count=rate.passed_answer_count,
            answer_count=rate.answer_count,
            always_passed_question_count=rate.always_passed_question_count,
            question_count=rate.question_count,
        )


class BreakdownRecord(FrozenModel):
    overall: PassRateRecord
    answerable: PassRateRecord
    unanswerable: PassRateRecord
    by_kind: dict[CaseKind, PassRateRecord]
    run_rates: tuple[float, ...]
    run_rate_stdev: float | None
    interval: Interval | None
    evidence: EvidenceOutcomes

    @classmethod
    def from_breakdown(cls, breakdown: CorrectnessBreakdown) -> Self:
        return cls(
            overall=PassRateRecord.from_rate(breakdown.overall),
            answerable=PassRateRecord.from_rate(breakdown.answerable),
            unanswerable=PassRateRecord.from_rate(breakdown.unanswerable),
            by_kind={
                kind: PassRateRecord.from_rate(rate) for kind, rate in breakdown.by_kind.items()
            },
            run_rates=breakdown.run_rates,
            run_rate_stdev=breakdown.run_rate_stdev,
            interval=breakdown.interval,
            evidence=breakdown.evidence,
        )


class CorrectnessRecord(FrozenModel):
    """前後のすべての回で合否が決まった質問だけの内訳。ungraded_case_ids は外した質問"""

    quality: QualityVerdict
    before: BreakdownRecord
    after: BreakdownRecord
    worsened_case_ids: tuple[str, ...]
    improved_case_ids: tuple[str, ...]
    ungraded_case_ids: tuple[str, ...]
    smallest_visible_difference: float | None

    @classmethod
    def from_comparison(cls, correctness: CorrectnessComparison) -> Self:
        return cls(
            quality=correctness.quality.verdict,
            before=BreakdownRecord.from_breakdown(correctness.before),
            after=BreakdownRecord.from_breakdown(correctness.after),
            worsened_case_ids=tuple(change.case_id for change in correctness.worsened),
            improved_case_ids=tuple(change.case_id for change in correctness.improved),
            ungraded_case_ids=correctness.ungraded_case_ids,
            smallest_visible_difference=correctness.smallest_visible_difference,
        )


class MetricRecord(FrozenModel):
    """前後の平均は、比べられる質問が無ければ None"""

    label: str
    question_count: int
    before_mean: float | None
    after_mean: float | None
    interval: Interval | None
    verdict: Verdict

    @classmethod
    def from_metric(cls, metric: MetricComparison) -> Self:
        paired = metric.paired
        return cls(
            label=metric.label,
            question_count=paired.question_count if paired else 0,
            before_mean=paired.before_mean if paired else None,
            after_mean=paired.after_mean if paired else None,
            interval=paired.interval if paired else None,
            verdict=metric.verdict,
        )


class ComparisonRecord(FrozenModel):
    """correctness は採点していない比較、lines と agreement は渡していない比較では None"""

    before: SideRecord
    after: SideRecord
    metrics: tuple[MetricRecord, ...]
    correctness: CorrectnessRecord | None
    lines: tuple[LineResult, ...] | None
    agreement: AgreementRecord | None

    @classmethod
    def from_comparison(
        cls,
        comparison: RunsComparison,
        *,
        before: Sequence[Run],
        after: Sequence[Run],
        lines: tuple[LineResult, ...] | None = None,
        agreement: AgreementRecord | None = None,
    ) -> Self:
        return cls(
            before=SideRecord.from_runs(before),
            after=SideRecord.from_runs(after),
            metrics=tuple(map(MetricRecord.from_metric, comparison.metrics)),
            correctness=CorrectnessRecord.from_comparison(comparison.correctness)
            if comparison.correctness
            else None,
            lines=lines,
            agreement=agreement,
        )


def save_record(path: Path, record: AgreementRecord | ComparisonRecord) -> None:
    """
    Raises:
        RecordError: ファイルを書けない
    """
    try:
        path.write_text(f"{record.model_dump_json(indent=2)}\n", encoding="utf-8")
    except OSError as e:
        raise RecordError(f"記録を書けません: {path}: {e}") from e


def load_agreement_record(path: Path) -> AgreementRecord:
    """
    Raises:
        RecordError: ファイルを読めない、形が違う
    """
    try:
        return AgreementRecord.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValidationError) as e:
        raise RecordError(f"一致の記録を読めません: {path}: {e}") from e
