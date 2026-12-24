"""測った値から、ばらつきの幅と位置を見積もる"""

import math
import random
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

_RESAMPLE_COUNT = 10_000
_RANDOM_SEED = 0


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
