"""ばらつきの見積もりのテスト"""

import pytest

from evaluation.estimates import Interval, bootstrap_mean, percentile_95


def test_ブートストラップの区間は平均を挟む() -> None:
    values = [float(value) for value in range(-10, 31)]

    interval = bootstrap_mean(values)

    assert interval.lower == pytest.approx(10 - 1.96 * 11.83 / 41**0.5, abs=0.4)
    assert interval.upper == pytest.approx(10 + 1.96 * 11.83 / 41**0.5, abs=0.4)


def test_ブートストラップの区間は前に出した表と同じ値になる() -> None:
    interval = bootstrap_mean([float(value) for value in range(-10, 31)])

    assert (interval.lower, interval.upper) == pytest.approx((263 / 41, 559 / 41))


def test_95パーセンタイルは最近順位法で測った値のどれかを返す() -> None:
    assert percentile_95([float(value) for value in range(20, 0, -1)]) == 19.0
    assert percentile_95([4.0]) == 4.0


def test_区間の半分の幅を出す() -> None:
    assert Interval(lower=-0.1, upper=0.3).half_width == pytest.approx(0.2)
