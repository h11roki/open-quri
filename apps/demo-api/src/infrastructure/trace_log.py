"""回答までの流れ（トレース）を、ターミナルと JSONL のファイルに書き出す

受講生が、講座の `--trace` と同じ読み方でツールの呼び出しと根拠の申告をターミナルで読み、
同じ中身を JSONL で分類・集計できるようにする。QURI_TRACE=1 のときだけ使う。

記録はエンジン（chat-core）が組み立てて trace_sink に渡す。エンジンは会話を保存する前に
答え終えるため、保存した会話のスレッドとシーケンスの ID は、保存のあとで足して書き出す。
記録と保存した会話を結びつけるのに ContextVar を使う。1 回の質問はリクエストごとの 1 つの
タスクの中で、begin → receive（エンジン）→ complete（保存のあと）の順に進むため、並んで
答えている別の質問の記録とは混ざらない。
"""

import json
import logging
import unicodedata
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

from quri_chat_core.domain.value_objects.sequence_id import SequenceId
from quri_chat_core.domain.value_objects.thread_id import ThreadId
from quri_chat_core.infrastructure.agent_run_state import RejectionReason
from quri_chat_core.infrastructure.trace_record import TraceRecord

logger = logging.getLogger(__name__)

_LABEL_WIDTH = 13
_INDENT = " " * (_LABEL_WIDTH + 1)
_SHORT_ID_CHARS = 8
_TITLE_WIDTH = 20
_EXCERPT_CHARS = 40

_REJECTION_LABELS: dict[RejectionReason, str] = {
    "not_returned": "検索で返っていない ID",
    "not_visible": "表示可（visible）でない ID",
}


@dataclass(frozen=True)
class IndexVersion:
    """回答に使った教材索引。modified_at はファイルが見つからなければ None"""

    path: str
    modified_at: datetime | None

    @classmethod
    def of(cls, path: Path) -> "IndexVersion":
        try:
            modified_at = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
        except FileNotFoundError:
            modified_at = None
        return cls(path=str(path), modified_at=modified_at)


def _local_time(value: datetime) -> str:
    return value.astimezone().isoformat(timespec="seconds")


def format_trace_json(
    record: TraceRecord,
    *,
    thread_id: ThreadId,
    sequence_id: SequenceId,
    index: IndexVersion,
) -> dict[str, Any]:
    """記録を JSONL の 1 行ぶんにする。jq で 1 行ずつ読めるよう、入れ子は浅く保つ"""
    basis = record.answer_basis
    return {
        "ts": _local_time(record.started_at),
        "thread_id": str(thread_id.value),
        "sequence_id": str(sequence_id.value),
        "question": record.question,
        "versions": {
            "model": record.model,
            "system_prompt_sha256": record.system_prompt_sha256,
            "index": {
                "path": index.path,
                "modified_at": _local_time(index.modified_at) if index.modified_at else None,
            },
        },
        "tool_calls": [
            {
                "name": call.name,
                "args": dict(call.args),
                "results": [
                    {
                        "block_id": str(result.block_id),
                        "title": result.title,
                        "retrieval_source": result.retrieval_source,
                        "score": result.score,
                        "visible": result.visible,
                        "excerpt": result.excerpt,
                    }
                    for result in call.results
                ],
            }
            for call in record.tool_calls
        ],
        "answer_basis": (
            {
                "declared": True,
                "answer_type": basis.answer_type,
                "declared_ids": list(basis.declared_ids),
                "accepted_ids": [str(block_id) for block_id in basis.accepted_ids],
                "rejected": [
                    {"id": rejected.block_id, "reason": rejected.reason}
                    for rejected in basis.rejected
                ],
            }
            if basis is not None
            else {"declared": False}
        ),
        "citations": [
            {"block_id": str(citation.block_id), "title": citation.title}
            for citation in record.citations
        ],
        "answer": record.answer,
        "answer_chars": len(record.answer),
        "elapsed_s": round(record.elapsed_s, 1),
        "usage": {"input_tokens": record.input_tokens, "output_tokens": record.output_tokens},
    }


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _pad(text: str, width: int) -> str:
    """全角を 2 桁と数えて、ターミナルで width 桁になるまで空白を足す"""
    used = sum(2 if unicodedata.east_asian_width(char) in "WF" else 1 for char in text)
    return text + " " * max(width - used, 0)


def _line(label: str, body: str) -> str:
    return f"{label:<{_LABEL_WIDTH}} {body}"


def format_trace_text(record: TraceRecord) -> str:
    """記録を、講座の --trace と同じ形のターミナル向けの文にする

    回答の本文とシステムプロンプトの全文は出さない（画面と JSONL で読める）。
    """
    lines = ["--- trace ---", _line("[question]", _one_line(record.question))]
    for call in record.tool_calls:
        args = ", ".join(
            f"{name}={json.dumps(value, ensure_ascii=False)}" for name, value in call.args.items()
        )
        lines.append(_line("[tool call]", f"{call.name}({args})"))
        lines.append(_line("[tool return]", f"{len(call.results)}件"))
        for result in call.results:
            excerpt = _one_line(result.excerpt)
            if len(excerpt) > _EXCERPT_CHARS:
                excerpt = f"{excerpt[:_EXCERPT_CHARS]} …"
            lines.append(
                f"{_INDENT}{str(result.block_id)[:_SHORT_ID_CHARS]} "
                f"{_pad(result.title, _TITLE_WIDTH)} "
                f"{result.retrieval_source} {result.score:.2f}  {excerpt}"
            )
    basis = record.answer_basis
    if basis is None:
        lines.append(_line("[answer basis]", "申告なし（record_answer_basis が呼ばれていない）"))
    else:
        lines.append(
            _line(
                "[answer basis]",
                f"{basis.answer_type}  申告 {len(basis.declared_ids)} / "
                f"採用 {len(basis.accepted_ids)} / 外した {len(basis.rejected)}",
            )
        )
        lines.extend(
            f"{_INDENT}{rejected.block_id}  {_REJECTION_LABELS[rejected.reason]}"
            for rejected in basis.rejected
        )
    citations = " / ".join(citation.title for citation in record.citations)
    lines.append(_line("[citations]", citations or "なし"))
    lines.append(
        _line(
            "[answer]",
            f"{len(record.answer):,}字  {record.elapsed_s:.1f}秒  "
            f"入力 {record.input_tokens:,} / 出力 {record.output_tokens:,} トークン",
        )
    )
    lines.append(_line("[versions]", f"model={record.model}  prompt={record.system_prompt_sha256}"))
    lines.append("--- end trace ---")
    return "\n".join(lines) + "\n"


class TraceLog:
    """エンジンから受け取った記録に会話の ID を足して、ターミナルと JSONL に書き出す

    システムプロンプトの全文は、同じハッシュで初めて出たときだけ、JSONL と同じディレクトリの
    prompts/<hash>.txt に書く。
    """

    def __init__(self, *, trace_file: Path, index: IndexVersion, out: TextIO):
        self._trace_file = trace_file
        self._prompts_dir = trace_file.parent / "prompts"
        self._index = index
        self._out = out
        self._pending: ContextVar[list[TraceRecord] | None] = ContextVar(
            "pending_trace_records", default=None
        )

    def begin(self) -> None:
        """この質問の記録を受け取る準備をする"""
        self._pending.set([])

    def receive(self, record: TraceRecord) -> None:
        """エンジンの trace_sink。記録を、保存した会話の ID がそろうまで預かる"""
        pending = self._pending.get()
        if pending is None:
            logger.warning("トレースを受け取る準備の前に記録が届いたため捨てます")
            return
        pending.append(record)

    def complete(self, *, thread_id: ThreadId, sequence_id: SequenceId) -> None:
        """預かった記録に会話の ID を足して書き出す"""
        records = self._pending.get() or []
        self._pending.set(None)
        for record in records:
            try:
                self._write(record, thread_id=thread_id, sequence_id=sequence_id)
            except OSError:
                # トレースを書けなくても、受講生への回答は止めない
                logger.exception("トレースを書き出せませんでした: %s", self._trace_file)

    def _write(self, record: TraceRecord, *, thread_id: ThreadId, sequence_id: SequenceId) -> None:
        self._out.write(format_trace_text(record))
        self._out.flush()
        line = format_trace_json(
            record, thread_id=thread_id, sequence_id=sequence_id, index=self._index
        )
        self._trace_file.parent.mkdir(parents=True, exist_ok=True)
        with self._trace_file.open("a", encoding="utf-8") as file:
            file.write(json.dumps(line, ensure_ascii=False) + "\n")
        prompt_file = self._prompts_dir / f"{record.system_prompt_sha256}.txt"
        if not prompt_file.exists():
            self._prompts_dir.mkdir(parents=True, exist_ok=True)
            prompt_file.write_text(record.system_prompt, encoding="utf-8")
