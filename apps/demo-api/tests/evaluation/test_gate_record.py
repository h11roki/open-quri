"""品質ゲートの記録の保存と、文が入らないことのテスト"""

import json
from pathlib import Path
from uuid import UUID

import pytest

from evaluation.gate_record import GateRecord, GateRecordError, parse_gate_record, save_gate_record
from evaluation.run_store import Grade
from tests.evaluation.conftest import answered
from tests.evaluation.gate_builders import (
    CASES,
    make_record,
    make_run,
    passing_record,
    regression_runs,
)


def test_記録を保存して読むと同じ内容に戻る(tmp_path: Path) -> None:
    record = make_record(regression=regression_runs({"a0": Grade.FAIL}, {}, {}))
    path = tmp_path / "record.json"

    save_gate_record(path, record)

    assert parse_gate_record(path.read_text(encoding="utf-8")) == record


def _strings(value: object) -> set[str]:
    match value:
        case dict():
            return set().union(*map(_strings, value.values()))
        case list():
            return set().union(*map(_strings, value))
        case str():
            return {value}
    return set()


def test_記録に質問と要点と回答と採点の理由とブロックIDを入れない() -> None:
    chat = answered(answer="回答の全文。", searches=[[1]], cited=[1])
    after = [make_run(CASES, 10 + position, chats={"a5": chat}) for position in range(3)]

    found = _strings(json.loads(make_record(after=after).model_dump_json()))

    assert "正答率" in found
    assert found.isdisjoint({"質問", "要点", "回答", "回答の全文。", "理由"})
    assert not any("。" in one or "\n" in one or len(one) > 64 for one in found)
    assert not any(_is_uuid(one) for one in found)


def _is_uuid(text: str) -> bool:
    try:
        UUID(text)
    except ValueError:
        return False
    return True


@pytest.mark.parametrize(
    "path",
    [
        (),
        ("regression",),
        ("regression", "side"),
        ("regression", "cases", 0),
        ("full_set", "comparison"),
        ("full_set", "comparison", "after", "outcomes", 0),
        ("full_set", "comparison", "correctness"),
        ("full_set", "after_measurements"),
        ("full_set", "after_measurements", "answerable"),
    ],
)
def test_どの階層にも自由な文の項目を足せない(path: tuple[str | int, ...]) -> None:
    fields = json.loads(passing_record().model_dump_json())
    target = fields
    for key in path:
        target = target[key]
    target["answer"] = "回答の文"

    with pytest.raises(GateRecordError, match="読めません"):
        parse_gate_record(json.dumps(fields))


def test_ゲートの合否を書く項目が無い() -> None:
    assert set(GateRecord.model_fields) == {"regression", "full_set"}


def test_JSONでない記録を断る() -> None:
    with pytest.raises(GateRecordError, match="読めません"):
        parse_gate_record("{")


def test_書けない場所を案内する(tmp_path: Path) -> None:
    with pytest.raises(GateRecordError, match="書けません"):
        save_gate_record(tmp_path / "missing" / "record.json", passing_record())
