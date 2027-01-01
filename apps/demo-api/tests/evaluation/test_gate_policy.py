"""退行ケースの一覧の読み込みと、緩みの検査のテスト"""

import json
from pathlib import Path

import pytest

from evaluation.gate_policy import (
    GatePolicy,
    PolicyError,
    find_loosened_lines,
    find_loosened_policy,
    load_policy,
)

POLICY = {"cases_sha256": "cases", "case_count": 64, "regression_case_ids": ["a", "b"]}
LINES = {
    "answerable_pass_rate": 0.6,
    "unanswerable_pass_rate": 0.2,
    "cited_without_answer_questions": 4,
    "completed_p95_s": 10,
    "mean_cost_usd": 0.001,
}


def test_退行ケースの一覧を読む(tmp_path: Path) -> None:
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(POLICY), encoding="utf-8")

    assert load_policy(path) == GatePolicy(
        cases_sha256="cases", case_count=64, regression_case_ids=("a", "b")
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"regression_case_ids": []},
        {"regression_case_ids": ["a", "a"]},
        {"case_count": 1},
        {"note": "メモ"},
    ],
    ids=["空", "ID の重複", "全件より多い退行ケース", "知らない項目"],
)
def test_形の違う一覧を断る(tmp_path: Path, overrides: dict) -> None:
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(POLICY | overrides), encoding="utf-8")

    with pytest.raises(PolicyError, match="読めません"):
        load_policy(path)


def test_無い一覧を断る(tmp_path: Path) -> None:
    with pytest.raises(PolicyError, match="読めません"):
        load_policy(tmp_path / "missing.json")


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, []),
        ({"regression_case_ids": ["b", "c", "a"], "case_count": 70}, []),
        ({"regression_case_ids": ["a"]}, ["退行ケースが減った: b"]),
        ({"regression_case_ids": ["a", "c"]}, ["退行ケースが減った: b"]),
        ({"case_count": 63}, ["調整用の件数が減った: 64 → 63"]),
        ({"case_count": "64"}, ["調整用の件数が減った: 64 → 64"]),
        ({"regression_case_ids": None}, ["退行ケースが減った: a、b"]),
    ],
)
def test_退行ケースか件数が減ったら緩めたとみなす(overrides: dict, expected: list[str]) -> None:
    assert find_loosened_policy(POLICY, POLICY | overrides) == expected


@pytest.mark.parametrize("name", list(LINES))
def test_線の項目が消えたら緩めたとみなす(name: str) -> None:
    head = {key: value for key, value in LINES.items() if key != name}

    assert find_loosened_lines(LINES, head) == [f"線が消えた: {name}"]


@pytest.mark.parametrize(
    ("name", "looser", "stricter"),
    [
        ("answerable_pass_rate", 0.59, 0.61),
        ("unanswerable_pass_rate", 0.19, 0.21),
        ("cited_without_answer_questions", 5, 3),
        ("completed_p95_s", 10.1, 9.9),
        ("mean_cost_usd", 0.0011, 0.0009),
    ],
)
def test_線を緩めると見つけ_厳しくするのは通す(name: str, looser: float, stricter: float) -> None:
    assert find_loosened_lines(LINES, LINES | {name: looser}) == [
        f"線を緩めた: {name} {LINES[name]} → {looser}"
    ]
    assert find_loosened_lines(LINES, LINES | {name: stricter}) == []


def test_線が増えただけなら緩めたとみなさない() -> None:
    assert find_loosened_lines(LINES, LINES | {"new_line": 1}) == []


@pytest.mark.parametrize("value", [None, "0.9", True, float("nan"), [1]])
def test_数でない線は緩めたとみなす(value: object) -> None:
    assert find_loosened_lines(LINES, LINES | {"answerable_pass_rate": value}) == [
        f"線を緩めた: answerable_pass_rate 0.6 → {value}"
    ]
