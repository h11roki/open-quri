"""採点器と人の判定の一致のテスト"""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from evaluation.agreement import (
    Agreement,
    AgreementError,
    Label,
    load_labels,
    measure_agreement,
)
from evaluation.run_store import Failed, Grade, Run
from tests.evaluation.conftest import JUDGE, answered, judgement, result, run, unanswerable

STARTED_AT = datetime(2026, 12, 22, tzinfo=UTC)
PASS, FAIL, UNSURE = Grade.PASS, Grade.FAIL, Grade.UNSURE


def _judged_run(*grades: Grade | None, **overrides: object) -> Run:
    ids = [str(index) for index in range(len(grades))]
    return run(
        [unanswerable(case_id) for case_id in ids],
        [result(case_id, answered()) for case_id in ids],
        judgement=judgement(
            {case_id: (grade, PASS) for case_id, grade in zip(ids, grades, strict=True)}
        ),
        **({"started_at": STARTED_AT} | overrides),
    )


def _labels(*grades: Grade, started_at: datetime = STARTED_AT) -> list[Label]:
    return [
        Label(run_started_at=started_at, case_id=str(index), correctness=grade, faithfulness=PASS)
        for index, grade in enumerate(grades)
    ]


def test_不合格の再現率とκを手計算の値と比べる() -> None:
    target = _judged_run(FAIL, UNSURE, PASS, FAIL, PASS, PASS, PASS, PASS, PASS, PASS)
    labels = _labels(FAIL, FAIL, FAIL, PASS, PASS, PASS, PASS, PASS, PASS, PASS)

    report = measure_agreement([target], labels)
    correctness, faithfulness = report.correctness, report.faithfulness

    assert correctness.criterion == "正答"
    assert correctness.overall.label_count == 10
    assert correctness.overall.human_fail_count == 3
    assert correctness.overall.fail_recall == pytest.approx(2 / 3)
    assert correctness.overall.kappa == pytest.approx((0.8 - 0.58) / (1 - 0.58))
    assert correctness.overall.pass_recall == pytest.approx(6 / 7)
    assert correctness.overall.match_rate == pytest.approx(0.8)
    assert faithfulness.criterion == "忠実さ"
    assert faithfulness.overall.fail_recall is None
    assert faithfulness.overall.kappa is None


@pytest.mark.parametrize(
    ("fail_recall", "kappa", "is_usable"),
    [
        (0.8, 0.6, True),
        (0.79, 0.6, False),
        (0.8, 0.59, False),
        (None, None, False),
    ],
)
def test_不合格の再現率が8割以上かつκが6割以上のときだけ使える(
    fail_recall: float | None, kappa: float | None, is_usable: bool
) -> None:
    agreement = Agreement(
        label_count=10,
        human_fail_count=5,
        unjudged_count=0,
        fail_recall=fail_recall,
        fail_recall_interval=None,
        pass_recall=1.0,
        match_rate=1.0,
        kappa=kappa,
    )

    assert agreement.is_usable is is_usable


def test_一致を回答のモデルごとにも出す() -> None:
    later = datetime(2026, 12, 23, tzinfo=UTC)
    runs = [
        _judged_run(FAIL, PASS),
        _judged_run(PASS, PASS, started_at=later, model_name="us.amazon.nova-micro-v1:0"),
    ]

    correctness = measure_agreement(
        runs, [*_labels(FAIL, PASS), *_labels(FAIL, PASS, started_at=later)]
    ).correctness

    assert correctness.overall.fail_recall == 0.5
    assert {model: one.fail_recall for model, one in correctness.by_model.items()} == {
        "us.amazon.nova-lite-v1:0": 1.0,
        "us.amazon.nova-micro-v1:0": 0.0,
    }


def test_採点できなかった回答は人と食い違ったものとして数える() -> None:
    correctness = measure_agreement(
        [_judged_run(None, FAIL, PASS)], _labels(FAIL, FAIL, PASS)
    ).correctness

    assert correctness.overall.unjudged_count == 1
    assert correctness.overall.label_count == 3
    assert correctness.overall.fail_recall == 0.5
    assert correctness.overall.kappa == pytest.approx((2 / 3 - 4 / 9) / (1 - 4 / 9))


def test_ラベルの無い回答は計算に入れない() -> None:
    correctness = measure_agreement(
        [_judged_run(FAIL, PASS, PASS)], _labels(FAIL, PASS)
    ).correctness

    assert correctness.overall.label_count == 2


@pytest.mark.parametrize(
    ("runs", "labels", "message"),
    [
        pytest.param([_judged_run(PASS)], _labels(PASS, PASS), "回答がありません", id="質問が無い"),
        pytest.param(
            [_judged_run(PASS)],
            _labels(PASS, started_at=datetime(2026, 1, 1, tzinfo=UTC)),
            "回答がありません",
            id="別の実行のラベル",
        ),
        pytest.param([_judged_run(PASS)], _labels(PASS) * 2, "重複", id="同じ回答に2つ"),
        pytest.param([_judged_run(PASS)] * 2, _labels(PASS), "同じ実行", id="同じ実行を2回"),
        pytest.param(
            [run([unanswerable("0")], [result("0", answered())])],
            _labels(PASS),
            "採点していない",
            id="未採点",
        ),
        pytest.param(
            [
                run(
                    [unanswerable("0")],
                    [result("0", Failed(reason="", request_count=1, failed_search_count=0))],
                    judgement=judgement({}),
                )
            ],
            _labels(PASS),
            "回答がありません",
            id="失敗した質問",
        ),
    ],
)
def test_ラベルと実行が対応しなければ止まる(
    runs: list[Run], labels: list[Label], message: str
) -> None:
    with pytest.raises(AgreementError, match=message):
        measure_agreement(runs, labels)


def test_採点器の違う実行を混ぜない() -> None:
    other = _judged_run(PASS, started_at=datetime(2026, 12, 23, tzinfo=UTC))
    assert other.judgement is not None
    changed = other.judgement.model_copy(
        update={"judge": JUDGE.model_copy(update={"model_name": "other"})}
    )

    with pytest.raises(AgreementError, match="採点器"):
        measure_agreement(
            [
                _judged_run(PASS),
                run(
                    other.cases,
                    other.results,
                    judgement=changed,
                    started_at=other.manifest.started_at,
                ),
            ],
            _labels(PASS),
        )


def test_ラベルを1行1件で読む(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    path.write_text("\n".join(label.model_dump_json() for label in _labels(FAIL, PASS)) + "\n")

    assert load_labels(path) == tuple(_labels(FAIL, PASS))


@pytest.mark.parametrize("grade", ["要確認", "合"])
def test_人のラベルは合格か不合格だけを受け付け行番号を示す(tmp_path: Path, grade: str) -> None:
    path = tmp_path / "labels.jsonl"
    path.write_text(_labels(PASS)[0].model_dump_json().replace("合格", grade), encoding="utf-8")

    with pytest.raises(AgreementError, match="labels.jsonl:1"):
        load_labels(path)


@pytest.mark.parametrize("content", [b"", "合格".encode("shift_jis")])
def test_空か文字コードの違うラベルを断る(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "labels.jsonl"
    path.write_bytes(content)

    with pytest.raises(AgreementError):
        load_labels(path)


def test_不合格の再現率に95パーセント区間を付ける() -> None:
    grades = [FAIL] * 18 + [PASS] * 2
    correctness = measure_agreement([_judged_run(*grades)], _labels(*[FAIL] * 20)).correctness

    interval = correctness.overall.fail_recall_interval
    assert interval is not None
    assert (interval.lower, interval.upper) == pytest.approx((0.699, 0.972), abs=0.001)
    assert correctness.overall.pass_recall is None


@pytest.mark.parametrize(("fail_count", "is_enough"), [(29, False), (30, True)])
def test_人の不合格が30件あるかを基準とは別に示す(fail_count: int, is_enough: bool) -> None:
    grades = [FAIL] * fail_count + [PASS] * 5
    overall = measure_agreement([_judged_run(*grades)], _labels(*grades)).correctness.overall

    assert overall.has_enough_human_fails is is_enough
    assert overall.is_usable


def test_忠実さのラベルが無ければ正答だけの一致を出す(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    fields = {"run_started_at": STARTED_AT.isoformat(), "case_id": "0", "correctness": "不合格"}
    path.write_text(json.dumps(fields), encoding="utf-8")

    report = measure_agreement([_judged_run(FAIL)], load_labels(path))

    assert report.correctness.overall.fail_recall == 1.0
    assert report.faithfulness is None
