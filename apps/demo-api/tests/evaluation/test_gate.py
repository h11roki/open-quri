"""品質ゲートの段階 1 と 2 の合否のテスト"""

from collections.abc import Callable, Sequence
from dataclasses import replace

import pytest

from evaluation.gate import Finding, GateDecision, Severity, decide_gate
from evaluation.gate_record import (
    GateError,
    GateRecord,
    RegressionCaseRecord,
    RegressionRecord,
    RegressionRule,
    find_correctness_metric,
)
from evaluation.record import AgreementRecord
from evaluation.regression import measure_regression, record_regression
from evaluation.run_store import Answered, Failed, Grade, Run
from tests.evaluation.conftest import answerable, answered, block
from tests.evaluation.gate_builders import (
    AGREEMENT,
    CASES,
    FLOOR,
    JUDGE,
    POLICY,
    REGRESSION_IDS,
    UNLABELED_AGREEMENT,
    WEAK_AGREEMENT,
    full_runs,
    make_record,
    make_run,
    passing_record,
    regression_record,
    regression_runs,
    with_agreement,
)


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


@pytest.mark.parametrize(
    ("chat", "broken"),
    [
        (answered(searches=[[1]], cited=[1]), [RegressionRule.EVIDENCE_FOUND]),
        (answered(searches=[[1, 2]], cited=[1]), []),
    ],
    ids=["検索には全部要る", "出典は一部でよい"],
)
def test_根拠が2組ある質問では_検索に全部_出典に1つ以上を求める(
    chat: Answered, broken: list[RegressionRule]
) -> None:
    citable = frozenset({block(1), block(2)})
    runs = [make_run([answerable("a0", {1}, {2})], 0, chats={"a0": chat}, citable_evidence=citable)]

    (measured,) = measure_regression(runs)

    assert list(measured.broken_rules) == broken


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


def test_落ちたあとに回を足しても合格にせず_3回を超える段階を止める() -> None:
    dropped = {"a0": Grade.FAIL}
    regression = make_record(regression=regression_runs(dropped, dropped, {}, {}, {}))
    after = make_record(after=full_runs(10, count=4))
    before = make_record(before=full_runs(0, count=4))

    assert "5 回測っている（3 回でなければ判定しない）" in _stops(regression)
    assert "後: 4 回測っている（3 回でなければ判定しない）" in _stops(after)
    assert "前: 4 回測っている（3 回でなければ判定しない）" in _stops(before)


def test_正答率が悪化したら止める() -> None:
    record = make_record(after=full_runs(10, wrong_ids=[f"a{index}" for index in range(2, 10)]))

    stops = _stops(record)

    assert "正答率が悪化した: 100.0% → 80.0%" in stops


def test_わずかでも_区間が0より下なら悪化で止める() -> None:
    record = make_record(after=full_runs(10, wrong_ids=["a2", "a3", "a4", "a5"]))

    assert record.full_set
    metric = find_correctness_metric(record.full_set.comparison)
    assert metric and metric.interval
    assert -0.05 < metric.interval.upper < 0
    assert "正答率が悪化した" in _stops(record)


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

    assert "採点器が未確認" in _cautions(with_agreement(passing_record(), other))


@pytest.mark.parametrize(
    "agreement", [WEAK_AGREEMENT, UNLABELED_AGREEMENT], ids=["基準に届かない", "ラベルが無い"]
)
def test_使えない一致の記録では_採点器を確かめたことにしない(agreement: AgreementRecord) -> None:
    assert "採点器が未確認" in _cautions(with_agreement(passing_record(), agreement))


def test_調整用と違う評価セットで測った記録を止める() -> None:
    policy = POLICY.model_copy(update={"cases_sha256": "other"})
    fewer = POLICY.model_copy(update={"case_count": 41})

    for one in (policy, fewer):
        decision = decide_gate(passing_record(), policy=one, floor=FLOOR)
        assert "調整用の評価セットと違う" in _messages(decision.findings, Severity.STOP)


@pytest.mark.parametrize(
    "overrides",
    [
        {"model_name": "other"},
        {"index_sha256": "other"},
        {"temperature": 1.0},
        {"embedding_model": "other"},
        {"llm_provider": "other"},
    ],
)
def test_段階1と段階2の条件が違えば止める(overrides: dict) -> None:
    cases = [case for case in CASES if case.id in REGRESSION_IDS]
    regression = [make_run(cases, 100 + position, **overrides) for position in range(3)]

    assert "段階 1 と 2 で測った条件が違う" in _stops(make_record(regression=regression))


def test_段階1と段階2の採点器が違えば止める() -> None:
    record = passing_record()
    other = JUDGE.model_copy(update={"model_name": "other"})
    regression = record.regression.model_copy(
        update={"side": record.regression.side.model_copy(update={"judge": other})}
    )

    assert "段階 1 と 2 で測った条件が違う" in _stops(
        record.model_copy(update={"regression": regression})
    )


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


def _with_other_commit(run: Run) -> Run:
    return replace(run, manifest=run.manifest.model_copy(update={"git_commit": "other"}))


def _with_other_judge(run: Run) -> Run:
    other = JUDGE.model_copy(update={"model_name": "other"})
    assert run.judgement
    return replace(run, judgement=run.judgement.model_copy(update={"judge": other}))


def _with_other_cases(run: Run) -> Run:
    first, *others = run.cases
    return replace(run, cases=(first.model_copy(update={"question": "別の質問"}), *others))


@pytest.mark.parametrize(
    "change",
    [_with_other_commit, _with_other_judge, _with_other_cases],
    ids=["コミット", "採点器", "質問"],
)
def test_測ったものが違う退行ケースの実行を_1つの記録に混ぜない(
    change: Callable[[Run], Run],
) -> None:
    first, second, third = regression_runs()

    with pytest.raises(GateError, match="条件の違うもの"):
        record_regression([first, second, change(third)], fingerprint="head")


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
