"""表の書式のテスト"""

from evaluation.metrics import score_run
from evaluation.report import format_run_table, percentile_95
from evaluation.run_store import Failed
from tests.evaluation.conftest import answered, result, run, unanswerable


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
    assert "| 1 質問あたりの費用 | $0.000084 | $0.000084 | $0.000084 | 3 |" in table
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
