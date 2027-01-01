"""指標の計算を、手で計算した値と比べるテスト"""

import pytest

from evaluation.metrics import score_run
from evaluation.run_store import CaseResult, Failed, FailedDirectSearch, Grade, Run
from tests.evaluation.conftest import (
    answerable,
    answered,
    block,
    judgement,
    result,
    run,
    unanswerable,
)


def _values(target: Run) -> dict[str, dict[str, float]]:
    return {metric.label: metric.values for metric in score_run(target).metrics}


def test_根拠の再現率は組ごとにどれか1つが出れば満たしたと数える() -> None:
    case = answerable("a", {1, 2}, {3})
    chat = answered(searches=[[9, 2], [8]])

    assert _values(run([case], [result("a", chat)]))["根拠の再現率"] == {"a": 0.5}


def test_検索だけの再現率とMRRは検索ごとに分けて計算する() -> None:
    case = answerable("a", {1}, {3})
    values = _values(run([case], [result("a", answered(), keyword=[], vector=[7, 3, 1])]))

    assert values["検索だけの再現率@5(keyword)"] == {"a": 0.0}
    assert values["検索だけの MRR(keyword)"] == {"a": 0.0}
    assert values["検索だけの再現率@5(vector)"] == {"a": 1.0}
    assert values["検索だけの MRR(vector)"] == {"a": 0.5}


def test_重複の割合は質問の中の全検索をまたいで数える() -> None:
    cases = [answerable("a", {1}), answerable("b", {1})]
    values = _values(
        run(
            cases,
            [result("a", answered(searches=[[1, 1], [1, 2]])), result("b", answered(searches=[]))],
        )
    )

    assert values["重複の割合"] == {"a": 0.5}
    assert values["検索の回数"] == {"a": 2.0, "b": 0.0}


def test_出典の適合率と再現率() -> None:
    case = answerable("a", {1, 2}, {3})
    target = run(
        [case],
        [result("a", answered(cited=[1, 8, 9, 7]))],
        citable_evidence=frozenset({block(1), block(3)}),
    )

    assert _values(target)["出典の適合率"] == {"a": 0.25}
    assert _values(target)["出典の再現率"] == {"a": 0.5}


def test_出典が無ければ適合率を_出せる正解が無ければ再現率を計算しない() -> None:
    case = answerable("a", {1})

    values = _values(run([case], [result("a", answered(cited=[]))], citable_evidence=frozenset()))

    assert values["出典の適合率"] == {}
    assert values["出典の再現率"] == {}


def test_答えが無い質問では余計な出典だけを数え検索の再現率に入れない() -> None:
    values = _values(run([unanswerable("a")], [result("a", answered(cited=[4, 5]))]))

    assert values["答えが無い質問に付いた出典の数"] == {"a": 2.0}
    assert values["根拠の再現率"] == {}
    assert values["検索だけの再現率@5(vector)"] == {}


def test_申告の誤りを数える() -> None:
    cases = [answerable("a", {1}), answerable("b", {1})]
    values = _values(
        run(
            cases,
            [
                result("a", answered(basis=None)),
                result("b", answered(rejected_id_count=2)),
            ],
        )
    )

    assert values["申告なしの割合"] == {"a": 1.0, "b": 0.0}
    assert values["外された ID の数"] == {"a": 0.0, "b": 2.0}


def test_費用は入力と出力の単価を分けて掛ける() -> None:
    chat = answered(input_tokens=1_000_000, output_tokens=500_000)

    values = _values(run([unanswerable("a")], [result("a", chat)]))

    assert values["1 質問あたりの費用"] == {"a": pytest.approx(0.06 + 0.12)}


def test_単価の分からないモデルの費用は0にせず値なしにする() -> None:
    target = run([unanswerable("a")], [result("a", answered())], model_name="unknown")

    assert _values(target)["1 質問あたりの費用"] == {}


def test_失敗した質問は件数に数え時間に混ぜない() -> None:
    cases = [answerable("a", {1}), answerable("b", {1})]
    score = score_run(
        run(
            cases,
            [
                result(
                    "a",
                    Failed(reason="ModelHTTPError", request_count=1, failed_search_count=3),
                    vector=[1],
                ),
                result("b", answered(failed_search_count=2)),
            ],
        )
    )
    values = {metric.label: metric.values for metric in score.metrics}

    assert (score.failed_question_count, score.failed_search_count) == (1, 5)
    assert values["完了まで"] == {"b": 3.0}
    assert values["検索だけの再現率@5(vector)"] == {"a": 1.0, "b": 0.0}


def test_検索だけの失敗は再現率0にせず失敗した検索に数える() -> None:
    failed = FailedDirectSearch(retriever="vector", reason="TimeoutError")
    target = run(
        [answerable("a", {1})],
        [CaseResult(case_id="a", chat=answered(), direct_searches=(failed,))],
    )

    assert _values(target)["検索だけの再現率@5(vector)"] == {}
    assert score_run(target).failed_search_count == 1


def test_要確認と失敗した質問は不合格に数え採点できなかった回答は割合から外す() -> None:
    grades = {
        "合格": (Grade.PASS, Grade.PASS),
        "不合格": (Grade.FAIL, Grade.PASS),
        "要確認": (Grade.UNSURE, Grade.UNSURE),
        "採点の失敗": (None, Grade.PASS),
    }
    failed = Failed(reason="", request_count=1, failed_search_count=0)
    target = run(
        [unanswerable(case_id) for case_id in (*grades, "質問の失敗")],
        [*(result(case_id, answered()) for case_id in grades), result("質問の失敗", failed)],
        judgement=judgement(grades),
    )

    score = score_run(target)

    assert _values(target)["正答率"] == {
        "合格": 1.0,
        "不合格": 0.0,
        "要確認": 0.0,
        "質問の失敗": 0.0,
    }
    assert _values(target)["根拠への忠実さ"] == {
        "合格": 1.0,
        "不合格": 1.0,
        "要確認": 0.0,
        "採点の失敗": 1.0,
    }
    assert (score.unsure_judgement_count, score.failed_judgement_count) == (2, 1)


def test_採点していない実行は正答率を出さない() -> None:
    values = _values(run([unanswerable("a")], [result("a", answered())]))

    assert "正答率" not in values
    assert "根拠への忠実さ" not in values


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        pytest.param("定義です。[quri:source:S1]", 1.0, id="参照番号"),
        pytest.param("定義です。[block_id:abc]", 1.0, id="ブロックIDの目印"),
        pytest.param("定義です。00000000-0000-0000-0000-0000000000ab", 1.0, id="UUIDだけ"),
        pytest.param("定義です。\n<record_answer_basis>", 1.0, id="申告のツールの名前"),
        pytest.param("定義です。\nanswer_type='grounded'", 1.0, id="申告の種類"),
        pytest.param("定義です。\nused_source_refs=['S1']", 1.0, id="申告の参照番号"),
        pytest.param("定義です。\nused_block_ids=[]", 1.0, id="申告のブロックID"),
        pytest.param(r"定義です。record\_answer\_basis()", 1.0, id="Markdownの逃がし"),
        pytest.param("<answer>\n定義です。\n</answer>", 1.0, id="回答を囲むタグ"),
        pytest.param("\n <response>定義です。", 1.0, id="空白のあとで開き閉じないタグ"),
        pytest.param("例です。\n<answer>定義</answer>", 0.0, id="途中のタグ"),
        pytest.param("```\n<response>定義</response>\n```", 0.0, id="コードの中のタグ"),
        pytest.param("<answers> と <b> は要素です。", 0.0, id="ほかのタグ"),
        pytest.param("S1 と [1] と block は、式と製品名です。", 0.0, id="似た文字"),
        pytest.param("for block_idx in num_block_ids: answer_types", 0.0, id="似た識別子"),
    ],
)
def test_内部の文字が本文に出た回答を数える(answer: str, expected: float) -> None:
    values = _values(run([unanswerable("a")], [result("a", answered(answer=answer))]))

    assert values["内部の文字が出た回答の割合"] == {"a": expected}
