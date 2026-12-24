"""PR の変更と品質ゲートの記録の照合。LLM は呼ばない。決まりは docs/adr/0007-quality-gate.md

CI では、マージ先のこのコードを動かす。PR の中身は git からデータとして読むだけで、実行しない。
"""

import hashlib
import json
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from evaluation.gate import Finding, GateDecision, Severity, Stage, decide_gate
from evaluation.gate_policy import GatePolicy, find_loosened_lines, find_loosened_policy
from evaluation.gate_record import GateRecord, GateRecordError, parse_gate_record
from evaluation.lines import AcceptanceLines

_ANSWER_PATHS = ("packages/chat-core/src/", "apps/demo-api/src/")
_UNMEASURED_PATH = "apps/demo-api/src/presentation/"
_EVALUATION_PATH = "apps/demo-api/evaluation/"
_RECORD_PATH = f"{_EVALUATION_PATH}gate_record.json"
_POLICY_PATH = f"{_EVALUATION_PATH}gate_policy.json"
_FLOOR_PATH = f"{_EVALUATION_PATH}floor_lines.json"
_RULER_PATHS = (_EVALUATION_PATH, ".github/workflows/quality-gate.yml")
_NOT_RULER_PATHS = frozenset({_RECORD_PATH, f"{_EVALUATION_PATH}README.md"})
_LOOSENING_CHECKS: Mapping[str, Callable[[Mapping[str, Any], Mapping[str, Any]], list[str]]] = {
    _POLICY_PATH: find_loosened_policy,
    _FLOOR_PATH: find_loosened_lines,
    f"{_EVALUATION_PATH}acceptance_lines.json": find_loosened_lines,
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
        GateCheckError: コミットが無い、git を実行できない
    """
    before, after = _Snapshot(repo, base), _Snapshot(repo, head)
    is_answer_changed = before.fingerprint != after.fingerprint
    findings = [
        *(_check_ruler_separated(before, after) if is_answer_changed else ()),
        *_check_not_loosened(before, after),
    ]
    is_record_changed = before.entries.get(_RECORD_PATH) != after.entries.get(_RECORD_PATH)
    if not is_answer_changed and not is_record_changed:
        return CheckedChange(record=None, decision=GateDecision(findings=tuple(findings)))
    if _was_on_base(before, after):
        findings.append(
            Finding(
                Severity.CAUTION,
                Stage.CHECK,
                "main に前にあった状態へ戻す変更なので、測り直しを求めない",
            )
        )
        return CheckedChange(record=None, decision=GateDecision(findings=tuple(findings)))
    checked = _check_record(before, after)
    return CheckedChange(
        record=checked.record,
        decision=GateDecision(
            findings=(*findings, *checked.decision.findings),
            floor_results=checked.decision.floor_results,
        ),
    )


def _check_record(before: _Snapshot, after: _Snapshot) -> CheckedChange:
    text = after.read(_RECORD_PATH)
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
        policy = GatePolicy.model_validate_json(before.read(_POLICY_PATH) or "")
        floor = AcceptanceLines.model_validate_json(before.read(_FLOOR_PATH) or "")
    except ValidationError as e:
        return _stopped(f"マージ先の gate_policy.json か floor_lines.json を読めない: {e}")
    decision = decide_gate(record, policy=policy, floor=floor)
    if record.full_set and record.full_set.before_fingerprint != before.fingerprint:
        stale = Finding(
            Severity.STOP,
            Stage.CHECK,
            "変更前の測定が、マージ先のコードのものではない。マージ先を取り込んで測り直す",
        )
        decision = GateDecision(
            findings=(stale, *decision.findings), floor_results=decision.floor_results
        )
    return CheckedChange(record=record, decision=decision)


def _stopped(message: str) -> CheckedChange:
    finding = Finding(Severity.STOP, Stage.CHECK, message)
    return CheckedChange(record=None, decision=GateDecision(findings=(finding,)))


def _check_ruler_separated(before: _Snapshot, after: _Snapshot) -> list[Finding]:
    changed = sorted(
        path
        for path in before.ruler_entries.keys() | after.ruler_entries.keys()
        if before.ruler_entries.get(path) != after.ruler_entries.get(path)
    )
    if not changed:
        return []
    return [
        Finding(
            Severity.STOP,
            Stage.CHECK,
            f"答えを決めるコードと物差しを、同じ PR で変えている: {'、'.join(changed)}",
        )
    ]


def _check_not_loosened(before: _Snapshot, after: _Snapshot) -> list[Finding]:
    findings = []
    for path, find_loosened in _LOOSENING_CHECKS.items():
        base_text = before.read(path)
        if base_text is None or before.entries[path] == after.entries.get(path):
            continue
        base_values = json.loads(base_text)
        head_values = _parse_values(after.read(path))
        loosened = (
            ["ファイルが無いか、JSON として読めない"]
            if head_values is None
            else find_loosened(base_values, head_values)
        )
        findings.extend(
            Finding(Severity.STOP, Stage.CHECK, f"{path}: {message}") for message in loosened
        )
    return findings


def _parse_values(text: str | None) -> dict[str, Any] | None:
    try:
        values = json.loads(text or "")
    except json.JSONDecodeError:
        return None
    return values if isinstance(values, dict) else None


def _was_on_base(before: _Snapshot, after: _Snapshot) -> bool:
    """記録とコードの組が、マージ先に前にあったか。ブランチの途中のコミットは数えない"""
    record = after.entries.get(_RECORD_PATH)
    if record is None:
        return False
    commits = _git(
        before.repo, "rev-list", "--first-parent", before.commit, "--", f":/{_RECORD_PATH}"
    ).split()
    return any(
        past.entries.get(_RECORD_PATH) == record and past.fingerprint == after.fingerprint
        for past in (_Snapshot(before.repo, commit) for commit in commits)
    )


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
