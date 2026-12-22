"""評価セット: 質問と正解の形と、その読み込み"""

import sqlite3
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, ValidationError

EvidenceGroup = Annotated[frozenset[UUID], Field(min_length=1)]


class CasesError(Exception):
    """評価セットを読めない、または教材索引と合わない"""


class CaseKind(StrEnum):
    SINGLE_BLOCK = "1 か所で答えられる"
    MULTIPLE_BLOCKS = "複数の箇所にまたがる"
    WITHIN_LECTURE = "講義を絞り、その講義に答えがある"
    REPHRASED = "言い換え"
    NOT_IN_MATERIALS = "教材に答えが無い"
    NOT_IN_LECTURE = "絞った講義に答えが無い"


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Lecture(FrozenModel):
    course_slug: str
    lecture_slug: str


class Answerable(FrozenModel):
    """教材に答えがある質問

    evidence の各組は、含まれるブロックのどれか 1 つが出れば満たされる（同じ内容の教材が
    複数あるため）。答えに複数の根拠が要るときは、組を並べる。
    """

    type: Literal["answerable"] = "answerable"
    evidence: tuple[EvidenceGroup, ...] = Field(min_length=1)
    key_points: tuple[str, ...] = Field(min_length=1)
    rephrased: bool


class Unanswerable(FrozenModel):
    """教材（講義を絞った質問ではその講義）に答えが無い質問"""

    type: Literal["unanswerable"] = "unanswerable"


class EvalCase(FrozenModel):
    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    lecture: Lecture | None
    expectation: Answerable | Unanswerable = Field(discriminator="type")

    @property
    def kind(self) -> CaseKind:
        match self.expectation:
            case Unanswerable():
                return CaseKind.NOT_IN_LECTURE if self.lecture else CaseKind.NOT_IN_MATERIALS
            case Answerable() if self.lecture:
                return CaseKind.WITHIN_LECTURE
            case Answerable(rephrased=True):
                return CaseKind.REPHRASED
            case Answerable(evidence=evidence):
                return CaseKind.MULTIPLE_BLOCKS if len(evidence) > 1 else CaseKind.SINGLE_BLOCK


def load_cases(path: Path) -> tuple[EvalCase, ...]:
    """1 行 1 質問の JSONL を読む。

    Raises:
        CasesError: ファイルを読めない、空、形が違う、ID が重複している
    """
    try:
        lines = path.read_text(encoding="utf-8").split("\n")
    except (OSError, UnicodeDecodeError) as e:
        raise CasesError(f"評価セットを読めません: {path}: {e}") from e

    cases: dict[str, EvalCase] = {}
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            case = EvalCase.model_validate_json(line)
        except ValidationError as e:
            raise CasesError(f"{path}:{line_number}: {e}") from e
        if case.id in cases:
            raise CasesError(f"{path}:{line_number}: ID が重複しています: {case.id}")
        cases[case.id] = case
    if not cases:
        raise CasesError(f"評価セットに質問がありません: {path}")
    return tuple(cases.values())


def find_citable_evidence(
    cases: Sequence[EvalCase], index_conn: sqlite3.Connection
) -> frozenset[UUID]:
    """正解のブロックのうち、出典に出せる（表示可の教材の）ものを返す。

    Raises:
        CasesError: 正解のブロックか絞った講義が教材索引に無い、正解が絞った講義の外にある
    """
    blocks = {
        UUID(row["id"]): row
        for row in index_conn.execute(
            "SELECT b.id, m.visible, m.course_slug, m.lecture_slug "
            "FROM blocks b JOIN materials m ON m.id = b.material_id"
        )
    }
    lectures = {
        (row["course_slug"], row["slug"])
        for row in index_conn.execute("SELECT course_slug, slug FROM lectures")
    }
    citable: set[UUID] = set()
    for case in cases:
        if case.lecture and (case.lecture.course_slug, case.lecture.lecture_slug) not in lectures:
            raise CasesError(f"{case.id}: 講義が教材索引にありません: {case.lecture.lecture_slug}")
        if isinstance(case.expectation, Unanswerable):
            continue
        for block_id in frozenset().union(*case.expectation.evidence):
            block = blocks.get(block_id)
            if block is None:
                raise CasesError(f"{case.id}: 正解のブロックが教材索引にありません: {block_id}")
            if case.lecture and case.lecture != Lecture(
                course_slug=block["course_slug"], lecture_slug=block["lecture_slug"]
            ):
                raise CasesError(f"{case.id}: 正解のブロックが絞った講義の外にあります: {block_id}")
            if block["visible"]:
                citable.add(block_id)
    return frozenset(citable)
