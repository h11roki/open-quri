"""表の書式のテスト"""

from datetime import UTC, datetime, timedelta

import pytest

from evaluation.comparison import compare_runs
from evaluation.lines import AcceptanceLines, check_lines, measure_side
from evaluation.metrics import score_run
from evaluation.report import (
    format_breakdown_table,
    format_comparison_table,
    format_lines_table,
    format_question_changes,
    format_run_table,
)
from evaluation.run_store import Failed, Grade, Run
from tests.evaluation.conftest import (
    answerable,
    answered,
    judgement,
    result,
    run,
    unanswerable,
)


def test_平均と中央値と95パーセンタイルを単位つきで並べる() -> None:
    times = [1.0, 2.0, 6.0]
    target = run(
        [unanswerable(str(time)) for time in times],
        [result(str(time), answered(completed_s=time)) for time in times],
    )

    table = format_run_table(target, score_run(target))

    assert "| 完了まで | 3.00 秒 | 2.00 秒 | 6.00 秒 | 3 |" in table
    assert "| 1 質問あたりの費用 | $0.00008400 | $0.00008400 | $0.00008400 | 3 |" in table
    assert "| 根拠の再現率 | - | - | - | 0 |" in table
    assert "評価セット: 3 件（教材に答えが無い 3）" in table


def test_最後の検索のあとに本文が無い質問の件数を出す() -> None:
    target = run(
        [unanswerable("a"), unanswerable("b"), unanswerable("c")],
        [
            result("a", answered(text_after_last_search=False)),
            result("b", answered()),
            result("c", Failed(reason="", request_count=1, failed_search_count=0)),
        ],
    )

    table = format_run_table(target, score_run(target))

    assert "| 最後の検索のあとに本文が無い質問 | 1 件 |" in table


def test_未コミットの変更がある実行を表で見分けられる() -> None:
    target = run([unanswerable("a")], [result("a", answered())], uncommitted_changes=True)

    assert "0123456（未コミットの変更あり）" in format_run_table(target, score_run(target))


def test_比較の表は差に符号を付け割合の差はポイントで出す() -> None:
    cases = [answerable("a", {1}), answerable("b", {1})]
    before = run(
        cases,
        [result(case.id, answered(searches=[[1]], completed_s=3.0)) for case in cases],
        started_at=datetime(2026, 12, 22, 9, tzinfo=UTC),
    )
    after = run(
        cases,
        [
            result("a", answered(searches=[[2]], completed_s=2.5, text_after_last_search=False)),
            result("b", answered(searches=[[2]], completed_s=2.5)),
        ],
        started_at=datetime(2026, 12, 22, 10, tzinfo=UTC),
    )

    table = format_comparison_table(compare_runs(before=[before], after=[after]))

    assert (
        "評価セット: 2 件、うち前後のすべての回で回答できた質問: 2 件（判定には、各行の「質問の数」が 30 件以上必要）"
        in table
    )
    ratio_change = "-100.0 ポイント"
    assert (
        f"| 根拠の再現率 | 100.0% | 0.0% | {ratio_change} | {ratio_change} 〜 {ratio_change} | 2 "
        "| 対象外 |" in table
    )
    assert (
        "| 完了まで | 3.00 秒 | 2.50 秒 | -0.50 秒 | -0.50 秒 〜 -0.50 秒 | 2 | 対象外 |" in table
    )
    assert (
        "| 回答の最初の文字まで | 2.00 秒 | 2.00 秒 | +0.00 秒 | +0.00 秒 〜 +0.00 秒 | 2 "
        "| 判定できない |" in table
    )
    assert "| 出典の適合率 | - | - | - | - | 0 | 対象外 |" in table
    assert "| 最後の検索のあとに本文が無い質問 | 0 件 | 1 件 |" in table


def test_採点した実行は採点器と採点の費用と要確認の件数を出す() -> None:
    target = run(
        [unanswerable("a"), unanswerable("b")],
        [result("a", answered()), result("b", answered())],
        judgement=judgement({"a": (Grade.PASS, Grade.UNSURE), "b": (Grade.FAIL, None)}),
    )

    table = format_run_table(target, score_run(target))

    assert "採点: bedrock:us.amazon.nova-micro-v1:0（採点の指示の版 0123456789ab）" in table
    assert "採点の費用: $0.03500000" in table
    assert "| 正答率 | 50.0% |" in table
    assert "| 要確認の採点（不合格に数えた） | 1 件 |" in table
    assert "| 採点できなかった回答 | 1 件 |" in table


def test_採点していない実行は採点なしと出す() -> None:
    target = run([unanswerable("a")], [result("a", answered())])

    assert "採点: なし" in format_run_table(target, score_run(target))


def test_採点した比較は品質を保ったかと採点の件数を出す() -> None:
    before, after = (
        run(
            [unanswerable("a")],
            [result("a", answered())],
            judgement=judgement({"a": grades}),
            started_at=datetime(2026, 12, 22, hour, tzinfo=UTC),
        )
        for hour, grades in ((9, (Grade.PASS, Grade.PASS)), (10, (Grade.UNSURE, None)))
    )

    table = format_comparison_table(compare_runs(before=[before], after=[after]))

    assert "採点: bedrock:us.amazon.nova-micro-v1:0" in table
    assert "品質（正答率の差の 95% 区間の下限が -10 ポイントより上か）: 判定できない" in table
    assert "agreement の基準に届いた採点器" in table
    assert "| 要確認の採点（不合格に数えた） | 0 件 | 1 件 |" in table
    assert "| 採点できなかった回答 | 0 件 | 1 件 |" in table


FAILED = Failed(reason="", request_count=1, failed_search_count=0)


def _graded_runs(first: int, *grades_by_run: tuple[Grade | Failed | None, ...]) -> list[Run]:
    """答えがある質問 a、b と、答えが無い質問 c の、正答の採点を決めた実行。検索は根拠を返す"""
    cases = [answerable("a", {1}), answerable("b", {1}, {2}), unanswerable("c")]
    return [
        run(
            cases,
            [
                result(
                    case.id,
                    grade
                    if isinstance(grade, Failed)
                    else answered(searches=[[1]], cited=[1] if case.id == "c" else []),
                )
                for case, grade in zip(cases, grades, strict=True)
            ],
            judgement=judgement(
                {
                    case.id: (grade, Grade.PASS)
                    for case, grade in zip(cases, grades, strict=True)
                    if not isinstance(grade, Failed)
                }
            ),
            started_at=datetime(2026, 12, 22, tzinfo=UTC) + timedelta(hours=first + position),
        )
        for position, grades in enumerate(grades_by_run)
    ]


def test_内訳の表は数え方と回答の数を添えて前後を並べる() -> None:
    ok, ng = Grade.PASS, Grade.FAIL
    comparison = compare_runs(
        before=_graded_runs(0, (ok, ng, ng), (ok, ok, ng)),
        after=_graded_runs(2, (ok, ng, ok), (FAILED, ng, ok)),
    )

    table = format_breakdown_table(comparison)

    assert "正答率の行と同じ質問 3 件" in table
    assert "回答の失敗は不合格に数える" in table
    assert "| 全体 | 50.0%（3/6 回答） | 50.0%（3/6 回答） |" in table
    assert "| 回ごとの標準偏差 | 23.6 ポイント | 23.6 ポイント |" in table
    assert "| すべての回で合格した質問 | 1/3 問 | 1/3 問 |" in table
    assert "| 答えがある質問 | 75.0%（3/4 回答） | 25.0%（1/4 回答） |" in table
    assert "| 答えが無い質問 | 0.0%（0/2 回答） | 100.0%（2/2 回答） |" in table
    assert "| 1 か所で答えられる | 100.0%（2/2 回答） | 50.0%（1/2 回答） |" in table
    assert "| 根拠がそろった・合格 | 2 件 | 1 件 |" in table
    assert "| 根拠が欠けた・不合格 | 1 件 | 2 件 |" in table
    assert "| 回答の失敗 | 0 件 | 1 件 |" in table
    assert "| 出典を付けた質問 | 1/1 問 | 1/1 問 |" in table
    assert "| 出典を付けた回答 | 2/2 件 | 2/2 件 |" in table


def test_悪化した質問に合格した回数と失敗した回数の変化を添える() -> None:
    ok, ng = Grade.PASS, Grade.FAIL
    comparison = compare_runs(
        before=_graded_runs(0, (ok, ng, ok), (ok, ng, ok), (ok, ng, ok)),
        after=_graded_runs(3, (ok, ok, ng), (FAILED, ok, ng), (ng, ok, ng)),
    )

    text = format_question_changes(comparison)

    assert "| 悪化した質問 | 2 件 | a(3→1、失敗 0→1)、c(3→0) |" in text
    assert "| 直った質問 | 1 件 | b(0→3) |" in text
    assert "見分けられる差の下限" in text


def test_採点できずに外した質問のIDを内訳に出す() -> None:
    comparison = compare_runs(
        before=_graded_runs(0, (Grade.PASS, None, Grade.PASS)),
        after=_graded_runs(1, (Grade.PASS, Grade.PASS, Grade.PASS)),
    )

    table = format_breakdown_table(comparison)

    assert "正答率の行と同じ質問 2 件" in table
    assert "採点できなかった回があり外した質問: b" in table
    assert "| 回ごとの標準偏差 | - | - |" in table


def test_採点していない比較の内訳は出典の件数だけを出す() -> None:
    before, after = (
        run(
            [unanswerable("c")],
            [result("c", answered(cited=cited))],
            started_at=datetime(2026, 12, 22, hour, tzinfo=UTC),
        )
        for hour, cited in ((9, []), (10, [1]))
    )

    comparison = compare_runs(before=[before], after=[after])

    assert "全体" not in format_breakdown_table(comparison)
    assert "| 出典を付けた質問 | 0/1 問 | 1/1 問 |" in format_breakdown_table(comparison)
    assert format_question_changes(comparison) == ""


@pytest.mark.parametrize(
    ("temperature", "expected"),
    [({}, "記録なし"), ({"temperature": 0.0}, "0"), ({"temperature": "指定なし"}, "指定なし")],
)
def test_内訳に前後の温度を出し記録が無い実行と区別する(
    temperature: dict[str, object], expected: str
) -> None:
    before, after = (
        run(
            [unanswerable("c")],
            [result("c", answered())],
            started_at=datetime(2026, 12, 22, hour, tzinfo=UTC),
            **conditions,
        )
        for hour, conditions in ((9, {}), (10, temperature))
    )

    table = format_breakdown_table(compare_runs(before=[before], after=[after]))

    assert f"回答のモデルの温度: 前 記録なし、後 {expected}" in table


def test_前後で回の数が違うときは合格した回数に回の数を添える() -> None:
    ok, ng = Grade.PASS, Grade.FAIL
    comparison = compare_runs(
        before=_graded_runs(0, (ok, ok, ok)),
        after=_graded_runs(1, (ok, ok, ok), (ng, ok, ok), (FAILED, ok, ok)),
    )

    assert "| a(1/1→1/3、失敗 0/1→1/3) |" in format_question_changes(comparison)


def _lines_table(**overrides: object) -> str:
    runs = [
        run(
            [unanswerable("c")],
            [result("c", answered(completed_s=10.003))],
            started_at=datetime(2026, 12, 22, hour, tzinfo=UTC),
            **overrides,
        )
        for hour in range(3)
    ]
    lines = AcceptanceLines(
        answerable_pass_rate=0.7,
        unanswerable_pass_rate=0.8,
        cited_without_answer_questions=0,
        completed_p95_s=10,
        mean_cost_usd=0.001,
    )
    side = measure_side(runs)
    return format_lines_table(side, check_lines(side, lines, is_judge_usable=False))


def test_丸めると線と同じに見える値は丸めずに出す() -> None:
    assert "| 10.003 秒（" in _lines_table()


def test_単価が無いモデルでは費用を判定できない理由を出す() -> None:
    assert "単価の表に無いモデル" in _lines_table(model_name="unknown")
