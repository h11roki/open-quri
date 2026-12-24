"""測った値から、ばらつきの幅と位置を見積もる"""

import math
import random
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

_RESAMPLE_COUNT = 10_000
_RANDOM_SEED = 0
_Z_95 = 1.96


@dataclass(frozen=True)
class Interval:
    lower: float
    upper: float

    @property
    def half_width(self) -> float:
        return (self.upper - self.lower) / 2


def bootstrap_mean(values: Sequence[float]) -> Interval:
    """質問を選び直して、質問ごとの値の平均の 95% 区間を出す。同じ入力には同じ区間を返す"""
    generator = random.Random(_RANDOM_SEED)
    means = sorted(
        statistics.fmean(generator.choices(values, k=len(values))) for _ in range(_RESAMPLE_COUNT)
    )
    tail = round(_RESAMPLE_COUNT * 0.025)
    return Interval(lower=means[tail], upper=means[-tail - 1])


def percentile_95(values: Sequence[float]) -> float:
    """95 パーセンタイル（最近順位法。実際に測った値のどれかになる）"""
    return sorted(values)[math.ceil(len(values) * 0.95) - 1]


def wilson_interval(success_count: int, total: int) -> Interval:
    """割合の 95% 区間（ウィルソンの方法。件数が少なくても 0 と 1 を超えない）"""
    rate = success_count / total
    scale = 1 + _Z_95**2 / total
    center = (rate + _Z_95**2 / (2 * total)) / scale
    margin = _Z_95 * math.sqrt(rate * (1 - rate) / total + _Z_95**2 / (4 * total**2)) / scale
    return Interval(lower=max(0.0, center - margin), upper=min(1.0, center + margin))
