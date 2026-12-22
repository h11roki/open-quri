"""表の書式のテスト"""

from datetime import UTC, datetime

from evaluation.comparison import compare_runs
from evaluation.metrics import score_run
from evaluation.report import format_comparison_table, format_run_table, percentile_95
from evaluation.run_store import Failed
from tests.evaluation.conftest import answerable, answered, result, run, unanswerable


def test_95パーセンタイルは最近順位法で測った値のどれかを返す() -> None:
    assert percentile_95([float(value) for value in range(20, 0, -1)]) == 19.0
    assert percentile_95([4.0]) == 4.0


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
        "評価セット: 2 件、うち前後のすべての回で回答できた質問: 2 件（判定には 30 件以上が必要）"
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
