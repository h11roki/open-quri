"""品質ゲートの退行ケースの一覧と、緩みの検査。選ぶ条件は docs/adr/0007-quality-gate.md"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Self

from pydantic import Field, ValidationError, model_validator

from evaluation.cases import EvalCase, FrozenModel
from evaluation.lines import LINE_GOALS
from evaluation.metrics import Goal


class PolicyError(Exception):
    """退行ケースの一覧を読めない、または評価セットと合わない"""


class GatePolicy(FrozenModel):
    """cases_sha256 と case_count は、調整用の評価セット全体のもの"""

    cases_sha256: str = Field(min_length=1)
    case_count: int = Field(gt=0)
    regression_case_ids: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _ensure_distinct_subset(self) -> Self:
        if len(set(self.regression_case_ids)) < len(self.regression_case_ids):
            raise ValueError("退行ケースの ID が重複しています")
        if len(self.regression_case_ids) > self.case_count:
            raise ValueError("退行ケースが、調整用の件数より多くあります")
        return self

    def select_regression_cases(
        self, cases: Sequence[EvalCase], *, cases_sha256: str
    ) -> tuple[EvalCase, ...]:
        """
        Raises:
            PolicyError: 一覧を決めたときと違う評価セット、または評価セットに無い退行ケースがある
        """
        missing = set(self.regression_case_ids) - {case.id for case in cases}
        if missing:
            raise PolicyError(f"退行ケースが評価セットにありません: {'、'.join(sorted(missing))}")
        if cases_sha256 != self.cases_sha256:
            raise PolicyError("退行ケースの一覧を決めたときと違う評価セットです")
        return tuple(case for case in cases if case.id in self.regression_case_ids)


def load_policy(path: Path) -> GatePolicy:
    """
    Raises:
        PolicyError: ファイルを読めない、形が違う
    """
    try:
        return GatePolicy.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValidationError) as e:
        raise PolicyError(f"退行ケースの一覧を読めません: {path}: {e}") from e


def find_loosened_policy(base: Mapping[str, Any], head: Mapping[str, Any]) -> list[str]:
    """型に通さず値で比べる。項目を足す変更で、古い側を読めなくしないため"""
    loosened = []
    kept = head.get("regression_case_ids")
    kept_ids = kept if isinstance(kept, list) else []
    removed = [case_id for case_id in base["regression_case_ids"] if case_id not in kept_ids]
    if removed:
        loosened.append(f"退行ケースが減った: {'、'.join(removed)}")
    count = head.get("case_count")
    if not _is_number(count) or not count >= base["case_count"]:
        loosened.append(f"調整用の件数が減った: {base['case_count']} → {count}")
    return loosened


def find_loosened_lines(base: Mapping[str, Any], head: Mapping[str, Any]) -> list[str]:
    """型に通さず値で比べる。向きは LINE_GOALS が決める"""
    loosened = []
    for name, goal in LINE_GOALS.items():
        if name not in base:
            continue
        if name not in head:
            loosened.append(f"線が消えた: {name}")
            continue
        before, after = base[name], head[name]
        is_kept = _is_number(after) and (
            after >= before if goal is Goal.INCREASE else after <= before
        )
        if not is_kept:
            loosened.append(f"線を緩めた: {name} {before} → {after}")
    return loosened


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)
