"""PR の変更と品質ゲートの記録の照合。LLM は呼ばない。決まりは docs/adr/0007-quality-gate.md

CI では、マージ先のこのコードを動かす。PR の中身は git からデータとして読むだけで、実行しない。
"""

import hashlib
import json
import subprocess
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from enum import Enum
from functools import cached_property
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from evaluation.gate import (
    Finding,
    GateDecision,
    Severity,
    Stage,
    decide_gate,
    find_judge_problem,
    is_judge_confirmed,
)
from evaluation.gate_policy import GatePolicy, find_loosened_lines, find_loosened_policy
from evaluation.gate_record import (
    GateRecord,
    GateRecordError,
    measured_conditions,
    parse_gate_record,
)
from evaluation.judge import identify_judge
from evaluation.lines import AcceptanceLines
from evaluation.record import ComparisonRecord
from evaluation.run_store import Judge

_ANSWER_PATHS = ("packages/chat-core/src/", "apps/demo-api/src/")
_DEPENDENCY_PATHS = (
    "uv.lock",
    "packages/chat-core/pyproject.toml",
    "apps/demo-api/pyproject.toml",
)
_UNMEASURED_PATH = "apps/demo-api/src/presentation/"
_EVALUATION_PATH = "apps/demo-api/evaluation/"
RECORD_PATH = f"{_EVALUATION_PATH}gate_record.json"
_POLICY_PATH = f"{_EVALUATION_PATH}gate_policy.json"
_FLOOR_PATH = f"{_EVALUATION_PATH}floor_lines.json"
_RULER_PATHS = (_EVALUATION_PATH, ".github/workflows/quality-gate.yml")
_NOT_RULER_PATHS = frozenset({RECORD_PATH, f"{_EVALUATION_PATH}README.md"})


@dataclass(frozen=True)
class _GuardedFile:
    """緩める変更と、読めなくなる変更を止めるファイル"""

    model: type[BaseModel]
    find_loosened: Callable[[Mapping[str, Any], Mapping[str, Any]], list[str]]

    def is_valid(self, values: Mapping[str, Any]) -> bool:
        """知らない項目は見ない。項目を足す変更を、足す前のコードで止めないため"""
        known = {name: values[name] for name in self.model.model_fields if name in values}
        try:
            self.model.model_validate(known)
        except ValidationError:
            return False
        return True


_GUARDED_FILES = {
    _POLICY_PATH: _GuardedFile(GatePolicy, find_loosened_policy),
    _FLOOR_PATH: _GuardedFile(AcceptanceLines, find_loosened_lines),
    f"{_EVALUATION_PATH}acceptance_lines.json": _GuardedFile(AcceptanceLines, find_loosened_lines),
}


class GateCheckError(Exception):
    """git から変更を読めない"""


@dataclass(frozen=True)
class CheckedChange:
    """record は、合否に使った記録。照合に使わなかったか、読めなければ None"""

    record: GateRecord | None
    decision: GateDecision


@dataclass(frozen=True)
class _Snapshot:
    """1 つのコミットの中身。作業中のファイルは見ない"""

    repo: Path
    commit: str

    @cached_property
    def entries(self) -> dict[str, str]:
        """リポジトリの根からのパスごとの、種類と権限とハッシュ"""
        output = _git(self.repo, "ls-tree", "-r", "-z", "--full-tree", self.commit)
        lines = (line.split("\t", 1) for line in output.split("\0") if line)
        return {path: entry for entry, path in lines}

    @cached_property
    def fingerprint(self) -> str:
        answer_entries = {
            path: entry
            for path, entry in self.entries.items()
            if path.startswith(_ANSWER_PATHS) and not path.startswith(_UNMEASURED_PATH)
        }
        return hashlib.sha256(json.dumps(answer_entries, sort_keys=True).encode()).hexdigest()

    @cached_property
    def ruler_entries(self) -> dict[str, str]:
        return {
            path: entry
            for path, entry in self.entries.items()
            if path.startswith(_RULER_PATHS) and path not in _NOT_RULER_PATHS
        }

    def read(self, path: str) -> str | None:
        """ファイルの中身。無ければ None"""
        if path not in self.entries:
            return None
        return _git(self.repo, "show", f"{self.commit}:{path}")


def answer_fingerprint(repo: Path, commit: str) -> str:
    """答えを決めるコードの指紋。コミットの中身だけで決まる

    Raises:
        GateCheckError: コミットが無い、git を実行できない
    """
    return _Snapshot(repo, commit).fingerprint


def check_change(repo: Path, *, base: str, head: str) -> CheckedChange:
    """
    Args:
        base: マージ先のコミット。退行ケースの一覧と下限は、こちらのものを使う
        head: PR のコミット

    Raises:
        GateCheckError: コミットが無い、git を実行できない、履歴が途中までしか無い
    """
    if _git(repo, "rev-parse", "--is-shallow-repository").strip() == "true":
        raise GateCheckError(
            "履歴が途中までしか無く、main から戻された変更を見分けられません。"
            "全部の履歴を取ってから照合してください（git fetch --unshallow）"
        )
    before, after = _Snapshot(repo, base), _Snapshot(repo, head)
    if _git(repo, "rev-list", "--max-count=1", base, f"^{head}"):
        return _stopped(
            "マージ先の最新を取り込んでいない。マージ後のコードを、測ったものと比べられない"
        )
    is_answer_changed = before.fingerprint != after.fingerprint
    findings = [
        *(_check_ruler_separated(before, after) if is_answer_changed else ()),
        *_check_guarded_files(before, after),
        *_check_dependencies(before, after),
    ]
    is_record_changed = before.entries.get(RECORD_PATH) != after.entries.get(RECORD_PATH)
    if not is_answer_changed and not is_record_changed:
        return CheckedChange(record=None, decision=GateDecision(findings=tuple(findings)))
    match _find_past_state(before, after):
        case _PastState.PASSED:
            restored = _caution(
                "main で前に、退行ケースと線を満たした状態へ戻す変更なので、測り直しを求めない。"
                "戻した変更の入れ直しなら、測り直す"
            )
            findings += [*_find_judge_changes_by_restoring(before, after), restored]
            return CheckedChange(record=None, decision=GateDecision(findings=tuple(findings)))
        case _PastState.REVERTED:
            findings.append(
                _stop("main から戻された変更を、同じ記録のまま入れ直している。測り直す")
            )
    checked = _check_record(before, after)
    return CheckedChange(
        record=checked.record,
        decision=GateDecision(
            findings=(*findings, *checked.decision.findings),
            floor_results=checked.decision.floor_results,
        ),
    )


def _find_judge_changes_by_restoring(before: _Snapshot, after: _Snapshot) -> Iterator[Finding]:
    """止めない。止めると、記録だけの正しい revert が赤になる"""
    current, restored = _read_record(before), _read_record(after)
    if not (current and current.full_set and restored and restored.full_set):
        return
    current_comparison = current.full_set.comparison
    restored_comparison = restored.full_set.comparison
    if restored_comparison.after.judge != current_comparison.after.judge:
        yield _judge_changed(current_comparison.after.judge, restored_comparison.after.judge)
    if current_comparison.agreement and restored_comparison.agreement is None:
        yield _caution(
            "人との一致の記録が消える。次に答えを変える PR では、--agreement を付けて記録を書く"
        )
    elif is_judge_confirmed(current_comparison) and (
        judge_problem := find_judge_problem(restored_comparison)
    ):
        yield _caution(f"戻す先の記録では、採点器を人と照合できていない。{judge_problem}")


def _read_record(snapshot: _Snapshot) -> GateRecord | None:
    """無いか読めなければ None"""
    try:
        return parse_gate_record(snapshot.read(RECORD_PATH) or "")
    except GateRecordError:
        return None


def _check_record(before: _Snapshot, after: _Snapshot) -> CheckedChange:
    text = after.read(RECORD_PATH)
    if text is None:
        return _stopped("ゲートの記録（gate_record.json）が無い。段階 1 と 2 を測っていない")
    try:
        record = parse_gate_record(text)
    except GateRecordError as e:
        return _stopped(str(e))
    if record.regression.fingerprint != after.fingerprint:
        return _stopped(
            "答えを決めるコードが記録と違う。段階 1 と 2 を測っていない: "
            f"記録の指紋 {record.regression.fingerprint[:12]}、"
            f"この変更の指紋 {after.fingerprint[:12]}"
        )
    try:
        decision = _decide_with_lines_of(before, record)
    except ValidationError as e:
        return _stopped(f"マージ先の gate_policy.json か floor_lines.json を読めない: {e}")
    return CheckedChange(
        record=record,
        decision=GateDecision(
            findings=(*_check_with_base(record, before), *decision.findings),
            floor_results=decision.floor_results,
        ),
    )


def _check_with_base(record: GateRecord, before: _Snapshot) -> Iterator[Finding]:
    """マージ先と違う条件で測った記録。CI ではこのコードがマージ先のものなので、採点器の版を比べられる"""
    if record.full_set is None:
        return
    comparison = record.full_set.comparison
    if record.full_set.before_fingerprint != before.fingerprint:
        yield _stop("変更前の測定が、マージ先のコードのものではない。マージ先を取り込んで測り直す")
    judge = comparison.after.judge
    if judge and judge != identify_judge(provider=judge.provider, model_name=judge.model_name):
        yield _stop("採点器の版が、マージ先のものと違う。採点し直す")
    base_record = _read_record(before)
    if base_record is None:
        return
    if measured_conditions(record.regression.side) != measured_conditions(
        base_record.regression.side
    ):
        yield _caution(
            "マージ先の記録と、モデル、温度、埋め込み、索引のどれかが違う。"
            "マージ先と同じ条件で下がらないかは、この記録では分からない"
        )
    if base_record.full_set:
        yield from _compare_judges(
            comparison,
            base_record.full_set.comparison,
            is_answer_changed=record.full_set.after_fingerprint != before.fingerprint,
        )


def _compare_judges(
    comparison: ComparisonRecord, base: ComparisonRecord, *, is_answer_changed: bool
) -> Iterator[Finding]:
    judge, base_judge = comparison.after.judge, base.after.judge
    if judge != base_judge and is_answer_changed:
        yield _stop(
            "採点器が、マージ先の記録のものと違う。"
            "先に、main を今の採点器で採点した、記録だけの PR を入れる"
        )
    elif judge != base_judge:
        yield _judge_changed(base_judge, judge)
    judge_problem = find_judge_problem(comparison)
    if judge_problem and is_judge_confirmed(base):
        yield _stop(f"マージ先では採点器を人と照合できていたが、{judge_problem}")


def _judge_changed(before: Judge | None, after: Judge | None) -> Finding:
    return _caution(f"採点器を替えた: {_describe_judge(before)} → {_describe_judge(after)}")


def _describe_judge(judge: Judge | None) -> str:
    if judge is None:
        return "採点なし"
    return f"{judge.provider}:{judge.model_name}（版 {judge.prompt_sha256[:12]}）"


def _decide_with_lines_of(snapshot: _Snapshot, record: GateRecord) -> GateDecision:
    return decide_gate(
        record,
        policy=GatePolicy.model_validate_json(snapshot.read(_POLICY_PATH) or ""),
        floor=AcceptanceLines.model_validate_json(snapshot.read(_FLOOR_PATH) or ""),
    )


def _stopped(message: str) -> CheckedChange:
    return CheckedChange(record=None, decision=GateDecision(findings=(_stop(message),)))


def _stop(message: str) -> Finding:
    return Finding(Severity.STOP, Stage.CHECK, message)


def _caution(message: str) -> Finding:
    return Finding(Severity.CAUTION, Stage.CHECK, message)


def _check_ruler_separated(before: _Snapshot, after: _Snapshot) -> list[Finding]:
    changed = sorted(
        path
        for path in before.ruler_entries.keys() | after.ruler_entries.keys()
        if before.ruler_entries.get(path) != after.ruler_entries.get(path)
    )
    if not changed:
        return []
    return [_stop(f"答えを決めるコードと物差しを、同じ PR で変えている: {'、'.join(changed)}")]


def _check_guarded_files(before: _Snapshot, after: _Snapshot) -> Iterator[Finding]:
    for path, guarded in _GUARDED_FILES.items():
        if before.entries.get(path) == after.entries.get(path):
            continue
        base_values = _parse_values(before.read(path))
        head_values = _parse_values(after.read(path))
        if head_values is None:
            yield _stop(f"{path}: ファイルが無いか、JSON として読めない")
            continue
        can_compare = base_values is not None and guarded.is_valid(base_values)
        loosened = guarded.find_loosened(base_values, head_values) if can_compare else []
        for message in loosened:
            yield _stop(f"{path}: {message}")
        if not loosened and not guarded.is_valid(head_values):
            yield _stop(f"{path}: 値が正しくない。このままマージすると、以後の記録を判定できない")
        unknown = sorted(head_values.keys() - guarded.model.model_fields.keys())
        if unknown:
            yield _caution(
                f"{path}: マージ先のコードが知らない項目がある: {'、'.join(unknown)}。"
                "読むコードも足していなければ、以後の記録を判定できない"
            )


def _parse_values(text: str | None) -> dict[str, Any] | None:
    try:
        values = json.loads(text or "")
    except json.JSONDecodeError:
        return None
    return values if isinstance(values, dict) else None


def _check_dependencies(before: _Snapshot, after: _Snapshot) -> list[Finding]:
    changed = [
        path for path in _DEPENDENCY_PATHS if before.entries.get(path) != after.entries.get(path)
    ]
    if not changed:
        return []
    return [
        _caution(f"依存を変えている。答えが変わりうるが、照合では分からない: {'、'.join(changed)}")
    ]


class _PastState(Enum):
    PASSED = "前に線を満たした"
    REVERTED = "main から戻された"


def _find_past_state(before: _Snapshot, after: _Snapshot) -> _PastState | None:
    """記録とコードの組が、マージ先に前にあったか。ブランチの途中のコミットは数えない

    そのコードが最初に入ったときより前のコードへ、あとで戻っていれば、戻された変更とみなす。通ったかは、
    そのときの線で判定する。今の線で判定すると、線を上げたあとに戻せなくなる。
    """
    paths = [f":/{path}" for path in (RECORD_PATH, *_ANSWER_PATHS)]
    commits = _git(before.repo, "rev-list", "--first-parent", before.commit, "--", *paths).split()
    snapshots = [_Snapshot(before.repo, commit) for commit in commits]
    states = [(one.entries.get(RECORD_PATH), one.fingerprint) for one in snapshots]
    fingerprints = [one.fingerprint for one in snapshots]
    target = (after.entries.get(RECORD_PATH), after.fingerprint)
    if target not in states:
        return None
    newer = fingerprints[: states.index(target)]
    first_position = len(fingerprints) - fingerprints[::-1].index(after.fingerprint)
    if set(newer) & set(fingerprints[first_position:]):
        return _PastState.REVERTED
    has_passed = any(
        _passed_with_own_lines(snapshot)
        for snapshot, state in zip(snapshots, states, strict=True)
        if state == target
    )
    return _PastState.PASSED if has_passed else None


def _passed_with_own_lines(snapshot: _Snapshot) -> bool:
    try:
        record = parse_gate_record(snapshot.read(RECORD_PATH) or "")
        is_measured = record.regression.fingerprint == snapshot.fingerprint
        return is_measured and _decide_with_lines_of(snapshot, record).is_passed
    except (GateRecordError, ValidationError):
        return False


def _git(repo: Path, *args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args],
            cwd=repo,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
        ).stdout
    except subprocess.CalledProcessError as e:
        raise GateCheckError(f"git {args[0]} に失敗しました: {e.stderr.strip()}") from e
    except OSError as e:
        raise GateCheckError(f"git を実行できません: {e}") from e
