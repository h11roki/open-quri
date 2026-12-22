"""評価セットの形と読み込みのテスト"""

import json
import sqlite3
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from evaluation.cases import CaseKind, CasesError, EvalCase, find_citable_evidence, load_cases

LECTURE = {"course_slug": "ml-basics", "lecture_slug": "nn"}


def _answerable(*groups: list[str], rephrased: bool = False) -> dict:
    return {
        "type": "answerable",
        "evidence": groups or ([str(uuid4())],),
        "key_points": ["要点"],
        "rephrased": rephrased,
    }


def _case(expectation: dict, *, case_id: str = "a", lecture: dict | None = None) -> dict:
    return {"id": case_id, "question": "質問", "lecture": lecture, "expectation": expectation}


def _write(path: Path, *cases: dict) -> Path:
    path.write_text("\n\n".join(json.dumps(case) for case in cases), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("case", "kind"),
    [
        (_case(_answerable()), CaseKind.SINGLE_BLOCK),
        (_case(_answerable([str(uuid4())], [str(uuid4())])), CaseKind.MULTIPLE_BLOCKS),
        (_case(_answerable(rephrased=True)), CaseKind.REPHRASED),
        (_case(_answerable(rephrased=True), lecture=LECTURE), CaseKind.WITHIN_LECTURE),
        (_case({"type": "unanswerable"}), CaseKind.NOT_IN_MATERIALS),
        (_case({"type": "unanswerable"}, lecture=LECTURE), CaseKind.NOT_IN_LECTURE),
    ],
)
def test_質問の種類は正解と講義の絞り込みから決まる(case: dict, kind: CaseKind) -> None:
    assert EvalCase.model_validate(case).kind is kind


def test_空行を飛ばして1行1質問で読む(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "cases.jsonl",
        _case(_answerable(), case_id="a"),
        _case({"type": "unanswerable"}, case_id="b"),
    )

    assert [case.id for case in load_cases(path)] == ["a", "b"]


@pytest.mark.parametrize(
    "expectation",
    [
        {"type": "unanswerable", "key_points": ["書けない"]},
        {**_answerable(), "evidence": []},
        {**_answerable(), "evidence": [[]]},
        {**_answerable(), "key_points": []},
    ],
    ids=["答えが無い質問に要点", "根拠なし", "空の組", "要点なし"],
)
def test_矛盾した正解は行番号を示して断る(tmp_path: Path, expectation: dict) -> None:
    path = _write(tmp_path / "cases.jsonl", _case(expectation))

    with pytest.raises(CasesError, match="cases.jsonl:1"):
        load_cases(path)


def test_IDの重複を断る(tmp_path: Path) -> None:
    path = _write(tmp_path / "cases.jsonl", _case(_answerable()), _case(_answerable()))

    with pytest.raises(CasesError, match="ID が重複"):
        load_cases(path)


def test_質問が無いファイルと無いファイルを断る(tmp_path: Path) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")

    with pytest.raises(CasesError, match="質問がありません"):
        load_cases(empty)
    with pytest.raises(CasesError, match="読めません"):
        load_cases(tmp_path / "missing.jsonl")


def test_出典に出せる正解は表示可の教材のブロックだけ(
    index_conn: sqlite3.Connection, block_ids: dict[str, str]
) -> None:
    case = EvalCase.model_validate(
        _case(_answerable([block_ids["nn.txt"], block_ids["draft.txt"]]))
    )

    assert find_citable_evidence([case], index_conn) == {UUID(block_ids["nn.txt"])}


def test_索引に無いブロックと講義を断る(index_conn: sqlite3.Connection) -> None:
    unknown_block = EvalCase.model_validate(_case(_answerable()))
    unknown_lecture = EvalCase.model_validate(
        _case({"type": "unanswerable"}, lecture={**LECTURE, "lecture_slug": "none"})
    )

    with pytest.raises(CasesError, match="正解のブロック"):
        find_citable_evidence([unknown_block], index_conn)
    with pytest.raises(CasesError, match="講義"):
        find_citable_evidence([unknown_lecture], index_conn)


def test_絞った講義の外にある正解を断る(
    index_conn: sqlite3.Connection, block_ids: dict[str, str]
) -> None:
    case = EvalCase.model_validate(_case(_answerable([block_ids["prob.txt"]]), lecture=LECTURE))

    with pytest.raises(CasesError, match="絞った講義の外"):
        find_citable_evidence([case], index_conn)
