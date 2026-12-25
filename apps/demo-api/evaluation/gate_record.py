"""品質ゲートの記録。ゲートの合否を書く欄は無く、読む側が数字から計算する

前後の比較の判定の文字（「悪化」など）は入るが、通す理由には使わない。

質問、要点、回答、採点の理由、教材のブロック ID は入れない。
"""

from enum import StrEnum
from pathlib import Path
from typing import Self

from pydantic import Field, NonNegativeInt, ValidationError, model_validator

from evaluation.cases import CaseKind, FrozenModel
from evaluation.lines import SideMeasurements
from evaluation.metrics import CORRECTNESS_LABEL
from evaluation.record import ComparisonRecord, MetricRecord, SideRecord


class GateRecordError(Exception):
    """ゲートの記録を書けない、または読めない"""


class GateError(Exception):
    """品質ゲートの記録にできない組み合わせの実行"""


class RegressionRule(StrEnum):
    ANSWERED = "回答が出た"
    SEARCHED = "1 回以上検索した"
    SEARCHES_SUCCEEDED = "検索が失敗しない"
    EVIDENCE_FOUND = "正解の根拠が全部、検索に出た"
    EVIDENCE_CITED = "出典に正解の教材が入った"
    NOTHING_CITED = "出典を付けていない"
    CORRECT = "正答の採点が合格"


class RegressionCaseRecord(FrozenModel):
    """退行ケース 1 件の回の数。undecided_count は、ルールは守ったが採点できなかった回"""

    case_id: str
    kind: CaseKind
    passed_count: NonNegativeInt
    failed_count: NonNegativeInt
    undecided_count: NonNegativeInt
    broken_rules: dict[RegressionRule, NonNegativeInt]

    @property
    def run_count(self) -> int:
        return self.passed_count + self.failed_count + self.undecided_count

    @property
    def is_dropped(self) -> bool:
        return self.failed_count * 2 > self.run_count

    @property
    def is_kept(self) -> bool:
        return self.passed_count * 2 > self.run_count

    @property
    def broken_rules_text(self) -> str:
        return "、".join(f"{rule} ×{count}" for rule, count in self.broken_rules.items())

    @model_validator(mode="after")
    def _ensure_failures_have_rules(self) -> Self:
        if sum(self.broken_rules.values()) < self.failed_count:
            raise ValueError("不合格の回に、破ったルールがありません")
        return self


class RegressionRecord(FrozenModel):
    """段階 1。fingerprint は、測ったコミットの答えを決めるコードの指紋"""

    fingerprint: str
    side: SideRecord
    cases: tuple[RegressionCaseRecord, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _ensure_same_run_count(self) -> Self:
        if not self.side.started_at:
            raise ValueError("退行ケースを 1 回も測っていません")
        if len(set(self.side.started_at)) < len(self.side.started_at):
            raise ValueError("退行ケースの同じ実行を、2 回以上数えています")
        if any(case.run_count != len(self.side.started_at) for case in self.cases):
            raise ValueError("退行ケースの回の数が、測った回数と違います")
        return self


class FullSetRecord(FrozenModel):
    """段階 2。前は変更前、後は変更後"""

    before_fingerprint: str
    after_fingerprint: str
    comparison: ComparisonRecord
    after_measurements: SideMeasurements


class GateRecord(FrozenModel):
    """full_set が None なら、段階 1 だけを測った"""

    regression: RegressionRecord
    full_set: FullSetRecord | None


def measured_conditions(side: SideRecord) -> tuple[object, ...]:
    """コードと採点器のほかに、答えを変えうる条件"""
    return (
        side.llm_provider,
        side.model_name,
        side.temperature,
        side.embedding_model,
        side.index_sha256,
    )


def find_correctness_metric(comparison: ComparisonRecord) -> MetricRecord | None:
    return next((one for one in comparison.metrics if one.label == CORRECTNESS_LABEL), None)


def save_gate_record(path: Path, record: GateRecord) -> None:
    """
    Raises:
        GateRecordError: ファイルを書けない
    """
    try:
        path.write_text(f"{record.model_dump_json(indent=2)}\n", encoding="utf-8")
    except OSError as e:
        raise GateRecordError(f"ゲートの記録を書けません: {path}: {e}") from e


def parse_gate_record(text: str) -> GateRecord:
    """
    Raises:
        GateRecordError: 形が違う
    """
    try:
        return GateRecord.model_validate_json(text)
    except ValidationError as e:
        raise GateRecordError(f"ゲートの記録を読めません: {e}") from e
