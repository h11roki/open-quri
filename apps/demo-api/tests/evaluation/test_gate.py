"""品質ゲートの段階 1 と 2 の合否のテスト。質問は自作で、記録は保存した実行の形から組み立てる"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from functools import cache

import pytest

from evaluation.agreement import Agreement
from evaluation.cases import EvalCase
from evaluation.comparison import compare_runs
from evaluation.estimates import Interval
from evaluation.gate import (
    Finding,
    GateDecision,
    GateError,
    Severity,
    decide_gate,
    measure_regression,
    record_regression,
)
from evaluation.gate_policy import GatePolicy
from evaluation.gate_record import (
    FullSetRecord,
    GateRecord,
    RegressionCaseRecord,
    RegressionRecord,
    RegressionRule,
)
from evaluation.judge import identify_judge
from evaluation.lines import AcceptanceLines, measure_side
from evaluation.record import AgreementRecord, ComparisonRecord, SideRecord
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
        citable_evidence=frozenset({block(1)}),
        **manifest,
    )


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


def _decide(record: GateRecord) -> GateDecision:
    return decide_gate(record, policy=POLICY, floor=FLOOR)


def _messages(findings: Sequence[Finding], severity: Severity) -> str:
    return "\n".join(one.message for one in findings if one.severity is severity)


def _stops(record: GateRecord) -> str:
    decision = _decide(record)
    stops = _messages(decision.findings, Severity.STOP)
    assert decision.is_passed is not bool(stops)
    return stops


def _cautions(record: GateRecord) -> str:
    return _messages(_decide(record).findings, Severity.CAUTION)


def test_退行ケースも全件も下がっていなければ通す() -> None:
    decision = _decide(passing_record())

    assert decision.is_passed
    assert decision.findings == ()


@pytest.mark.parametrize(
    ("case_id", "chat", "broken"),
    [
        ("a0", Failed(reason="失敗", request_count=1, failed_search_count=0), "回答が出た"),
        ("a0", answered(cited=[1]), "1 回以上検索した"),
        ("a0", answered(searches=[[1]], cited=[1], failed_search_count=1), "検索が失敗しない"),
        ("a0", answered(searches=[[2]], cited=[1]), "正解の根拠が全部、検索に出た"),
        ("a0", answered(searches=[[1, 2]], cited=[2]), "出典に正解の教材が入った"),
        ("a0", answered(searches=[[1]], basis=None), "出典に正解の教材が入った"),
        ("n0", answered(searches=[[2]], cited=[2]), "出典を付けていない"),
    ],
)
def test_ルールを破った回を_正答が合格でも不合格にする(
    case_id: str, chat: Answered | Failed, broken: str
) -> None:
    cases = [case for case in CASES if case.id in REGRESSION_IDS]
    runs = [make_run(cases, position, chats={case_id: chat}) for position in range(3)]

    measured = {one.case_id: one for one in measure_regression(runs)}

    assert measured[case_id].failed_count == 3
    assert measured[case_id].broken_rules[RegressionRule(broken)] == 3
    assert all(one.passed_count == 3 for key, one in measured.items() if key != case_id)


def test_出典に出せる正解が無い質問では出典のルールを当てない() -> None:
    case = answerable("a0", {9})
    runs = [make_run([case], 0, chats={"a0": answered(searches=[[9]])})]

    (measured,) = measure_regression(runs)

    assert measured.passed_count == 1


@pytest.mark.parametrize(
    ("grades", "counts"),
    [
        ((Grade.PASS, Grade.FAIL, None), (1, 1, 1)),
        ((Grade.PASS, Grade.UNSURE, Grade.PASS), (2, 1, 0)),
    ],
)
def test_採点できなかった回を合格にも不合格にも数えない(
    grades: tuple[Grade | None, ...], counts: tuple[int, int, int]
) -> None:
    measured = measure_regression(regression_runs(*({"a0": grade} for grade in grades)))[0]

    assert (measured.passed_count, measured.failed_count, measured.undecided_count) == counts


def test_採点できなくてもルールを破った回は不合格にする() -> None:
    cases = [case for case in CASES if case.id in REGRESSION_IDS]
    runs = [make_run(cases, 0, grades={"n0": None}, chats={"n0": answered(cited=[1])})]

    measured = measure_regression(runs)[-1]

    assert (measured.failed_count, measured.undecided_count) == (1, 0)


def test_3回中2回落ちた退行ケースを_破ったルールと回数を添えて止める() -> None:
    record = make_record(regression=regression_runs({"a0": Grade.FAIL}, {"a0": Grade.FAIL}, {}))

    assert (
        "退行ケース 3 件中 1 件が落ちた: "
        "a0（3 回中 2 回不合格。破ったルール: 正答の採点が合格 ×2）" in _stops(record)
    )


def test_3回中1回だけ落ちた退行ケースは通す() -> None:
    record = make_record(regression=regression_runs({"a0": Grade.FAIL}, {}, {}))

    assert _stops(record) == ""


def test_採点できない回が残って合否が決まらない退行ケースを止める() -> None:
    record = make_record(regression=regression_runs({"a0": Grade.FAIL}, {"a0": None}, {}))

    assert "合否が決まらない退行ケースがある（採点し直す）: a0" in _stops(record)


def test_退行ケースが一覧とそろっていなければ止める() -> None:
    policy = POLICY.model_copy(update={"regression_case_ids": (*REGRESSION_IDS, "a2")})

    decision = decide_gate(passing_record(), policy=policy, floor=FLOOR)

    assert "退行ケースが一覧と違う" in _messages(decision.findings, Severity.STOP)


def test_段階2を測っていなければ止める() -> None:
    record = passing_record().model_copy(update={"full_set": None})

    assert "調整用の全件を測っていない" in _stops(record)


def test_3回に満たない段階を止める() -> None:
    regression = make_record(regression=regression_runs({}, {}))
    after = make_record(after=full_runs(10, count=2))
    before = make_record(before=full_runs(0, count=2))

    assert "2 回しか測っていない" in _stops(regression)
    assert "2 回しか測っていない" in _stops(after)
    assert "2 回しか測っていない" in _stops(before)


def test_正答率が悪化したら止める() -> None:
    record = make_record(after=full_runs(10, wrong_ids=[f"a{index}" for index in range(2, 10)]))

    stops = _stops(record)

    assert "正答率が悪化した: 100.0% → 80.0%" in stops


def test_保ったと示せないだけなら注意を出して通す() -> None:
    record = make_record(
        before=full_runs(0, wrong_ids=["a2", "a3", "a4"]),
        after=full_runs(10, wrong_ids=["a5", "a6", "a7", "a8"]),
    )

    assert _stops(record) == ""
    assert "品質を保ったと示せない" in _cautions(record)
    assert "半分以下の回でしか合格しなくなった質問: a5、a6、a7、a8" in _cautions(record)


@pytest.mark.parametrize("verdict", ["差があるとは言えない", "改善"])
def test_判定の文字だけを書き換えても_数字から止める(verdict: str) -> None:
    record = make_record(after=full_runs(10, wrong_ids=[f"a{index}" for index in range(2, 10)]))
    rewritten = GateRecord.model_validate_json(record.model_dump_json().replace("悪化", verdict))

    assert "正答率が悪化した" in _stops(rewritten)


def test_採点できない質問が多くて比べられなければ止める() -> None:
    ungraded = {f"a{index}": None for index in range(2, 9)}
    after = [make_run(CASES, 10 + position, grades=ungraded) for position in range(3)]

    record = make_record(after=after)
    rewritten = GateRecord.model_validate_json(
        record.model_dump_json().replace(
            '"verdict":"判定できない"', '"verdict":"差があるとは言えない"'
        )
    )

    assert "正答率の差を判定できない" in _stops(record)
    assert "正答率の差を判定できない" in _stops(rewritten)


def test_調整用が30件に満たなければ_全部測っていても判定できない() -> None:
    cases = CASES[:20]
    policy = POLICY.model_copy(update={"case_count": 20, "regression_case_ids": ("a0", "a1")})
    regression = [make_run(CASES[:2], 100 + position) for position in range(3)]
    before, after = (
        [make_run(cases, first + position) for position in range(3)] for first in (0, 10)
    )

    decision = decide_gate(
        make_record(regression=regression, before=before, after=after), policy=policy, floor=FLOOR
    )

    assert "正答率の差を判定できない" in _messages(decision.findings, Severity.STOP)


def test_絶対の下限を割ったら_悪化していなくても止める() -> None:
    wrong_ids = [f"a{index}" for index in range(2, 12)]
    record = make_record(
        before=full_runs(0, wrong_ids=wrong_ids), after=full_runs(10, wrong_ids=wrong_ids)
    )

    assert "絶対の下限を満たさない: answerable_pass_rate" in _stops(record)


def test_採点器が未確認なら_正答率の下限は注意にし_退行と悪化では止める() -> None:
    wrong_ids = [f"a{index}" for index in range(2, 12)]
    same = make_record(
        before=full_runs(0, wrong_ids=wrong_ids),
        after=full_runs(10, wrong_ids=wrong_ids),
        agreement=None,
    )
    worsened = make_record(
        regression=regression_runs(*[{"a0": Grade.FAIL}] * 3),
        after=full_runs(10, wrong_ids=wrong_ids),
        agreement=None,
    )

    assert _stops(same) == ""
    assert "採点器が未確認なので、正答率の下限では止めない" in _cautions(same)
    assert "が落ちた" in _stops(worsened)
    assert "正答率が悪化した" in _stops(worsened)


def test_採点器が未確認でも_出典の下限では止める() -> None:
    cited = answered(searches=[[2]], cited=[2])
    after = [make_run(CASES, 10 + position, chats={"n5": cited}) for position in range(3)]

    assert "cited_without_answer_questions" in _stops(make_record(after=after, agreement=None))


def test_採点できず実測の無い下限があれば_ほかが足りていても止める() -> None:
    cases = (*(answerable(f"a{index}", {1}) for index in range(38)), *CASES[20:22])
    ungraded = {"n0": None, "n1": None}
    before, after = (
        [make_run(cases, first + position, grades=ungraded) for position in range(3)]
        for first in (0, 10)
    )

    stops = _stops(make_record(before=before, after=after))

    assert "絶対の下限を判定できない: unanswerable_pass_rate（実測 -" in stops


def test_単価の無いモデルでは_測り直しでなく単価を足すよう案内する() -> None:
    model = {"model_name": "unknown"}
    cases = [case for case in CASES if case.id in REGRESSION_IDS]
    record = make_record(
        regression=[make_run(cases, 100 + position, **model) for position in range(3)],
        after=[make_run(CASES, 10 + position, **model) for position in range(3)],
    )

    stops = _stops(record)

    assert "単価の表（prices.py）に無いモデル" in stops
    assert "件数か回数が足りず" not in stops


def test_違う採点器の一致の記録では_採点器を確かめたことにしない() -> None:
    other = AGREEMENT.model_copy(
        update={"judge": JUDGE.model_copy(update={"prompt_sha256": "other"})}
    )

    assert "採点器が未確認" in _cautions(make_record(agreement=other))


def test_調整用と違う評価セットで測った記録を止める() -> None:
    policy = POLICY.model_copy(update={"cases_sha256": "other"})
    fewer = POLICY.model_copy(update={"case_count": 41})

    for one in (policy, fewer):
        decision = decide_gate(passing_record(), policy=one, floor=FLOOR)
        assert "調整用の評価セットと違う" in _messages(decision.findings, Severity.STOP)


@pytest.mark.parametrize(
    "overrides",
    [{"model_name": "other"}, {"index_sha256": "other"}, {"temperature": 1.0}],
)
def test_段階1と段階2の条件が違えば止める(overrides: dict) -> None:
    cases = [case for case in CASES if case.id in REGRESSION_IDS]
    regression = [make_run(cases, 100 + position, **overrides) for position in range(3)]

    assert "段階 1 と 2 で測った条件が違う" in _stops(make_record(regression=regression))


def test_段階1と段階2のコードが違えば止める() -> None:
    record = passing_record()
    regression = record.regression.model_copy(update={"fingerprint": "older"})

    assert "段階 1 と 2 で測った条件が違う" in _stops(
        record.model_copy(update={"regression": regression})
    )


def test_前後でモデルか索引が違えば注意を出す() -> None:
    before = [make_run(CASES, position, index_sha256="older") for position in range(3)]

    record = make_record(before=before)

    assert _stops(record) == ""
    assert "前後でモデル、温度、埋め込み、索引のどれかが違う" in _cautions(record)


def test_未コミットの変更がある実行の記録を止める() -> None:
    runs = regression_runs()
    dirty = [
        replace(one, manifest=one.manifest.model_copy(update={"uncommitted_changes": True}))
        for one in runs
    ]

    assert "未コミットの変更がある実行" in _stops(make_record(regression=dirty))


def test_同じ実行を2回数えて_落ちた退行ケースを合格にできない() -> None:
    dropped, also_dropped, passed = regression_runs({"a0": Grade.FAIL}, {"a0": Grade.FAIL}, {})
    runs = [dropped, also_dropped, passed, passed, passed]

    with pytest.raises(GateError, match="同じ実行"):
        record_regression(runs, fingerprint="head")
    with pytest.raises(ValueError, match="同じ実行"):
        regression_record(runs)


@pytest.mark.parametrize(
    "overrides",
    [
        lambda fields: fields | {"passed_count": 3},
        lambda fields: fields | {"broken_rules": {}},
        lambda fields: fields | {"passed_count": -1, "undecided_count": 2},
    ],
    ids=["合計が回数と違う", "不合格の理由が無い", "負の回数"],
)
def test_数の合わない退行ケースの記録は作れない(overrides: Callable[[dict], dict]) -> None:
    runs = regression_runs({"a0": Grade.FAIL}, {"a0": Grade.FAIL}, {})
    record = regression_record(runs)
    first, *others = [one.model_dump() for one in record.cases]

    with pytest.raises(ValueError, match="validation error"):
        RegressionRecord(
            fingerprint="head",
            side=record.side,
            cases=tuple(RegressionCaseRecord(**one) for one in (overrides(first), *others)),
        )


def test_1回も測っていない退行ケースの記録は作れない() -> None:
    record = passing_record().regression
    empty = {"passed_count": 0, "failed_count": 0, "undecided_count": 0}

    with pytest.raises(ValueError, match="1 回も測っていません"):
        RegressionRecord(
            fingerprint="head",
            side=record.side.model_copy(update={"started_at": ()}),
            cases=tuple(one.model_copy(update=empty) for one in record.cases),
        )
