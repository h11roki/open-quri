"""回答までの流れ（トレース）の書き出しのテスト"""

import asyncio
import io
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import cast
from uuid import UUID, uuid4

from quri_chat_core.application.chat_engine import ChatEngine
from quri_chat_core.application.chat_engine_event import TextDelta
from quri_chat_core.application.chat_stream_event import StreamCompleted, ThreadConfirmed
from quri_chat_core.domain.value_objects.message_id import MessageId
from quri_chat_core.domain.value_objects.sequence_id import SequenceId
from quri_chat_core.domain.value_objects.thread_id import ThreadId
from quri_chat_core.domain.value_objects.user_id import UserId
from quri_chat_core.infrastructure.agent_run_state import RejectedBlockId
from quri_chat_core.infrastructure.trace_record import (
    DeclaredAnswerBasis,
    TraceCitation,
    TraceRecord,
    TraceToolCall,
    TraceToolResult,
)

from src.application.catalog import ScopeResolver
from src.application.chat import ChatInput, ChatUseCase
from src.infrastructure.chat_db import init_chat_db
from src.infrastructure.repositories.thread_repository import SqliteThreadRepository
from src.infrastructure.trace_log import (
    IndexVersion,
    TraceLog,
    format_trace_json,
    format_trace_text,
)

CITED_ID = UUID("c51d5265-0000-4000-8000-000000000001")
UNRETURNED_ID = "S2"
THREAD_ID = ThreadId(value=UUID("aaaaaaaa-0000-4000-8000-000000000001"))
SEQUENCE_ID = SequenceId(value=UUID("bbbbbbbb-0000-4000-8000-000000000001"))
INDEX_MODIFIED_AT = datetime(2026, 12, 10, 0, 0, tzinfo=UTC)
INDEX = IndexVersion(path="data/index.sqlite", modified_at=INDEX_MODIFIED_AT)


def _record(**kwargs: object) -> TraceRecord:
    defaults: dict = {
        "question": "演習用のブランチを作り直したいときのコマンドを教えてください。",
        "model": "gpt-5.4",
        "system_prompt": "You are an educational assistant.",
        "started_at": datetime(2026, 12, 14, 1, 3, 12, tzinfo=UTC),
        "elapsed_s": 12.34,
        "tool_calls": (
            TraceToolCall(
                name="keyword_search",
                args={"query": "ブランチ 作り直す lec08"},
                results=(
                    TraceToolResult(
                        block_id=CITED_ID,
                        title="第8回_演習資料",
                        retrieval_source="keyword",
                        score=1.0,
                        visible=True,
                        excerpt="準備：lec08 ブランチを作る\n" + "あ" * 50,
                    ),
                ),
            ),
        ),
        "answer_basis": DeclaredAnswerBasis(
            answer_type="grounded",
            declared_ids=(str(CITED_ID), UNRETURNED_ID),
            accepted_ids=(CITED_ID,),
            rejected=(RejectedBlockId(block_id=UNRETURNED_ID, reason="not_returned"),),
        ),
        "citations": (TraceCitation(block_id=CITED_ID, title="第8回_演習資料"),),
        "answer": "あ" * 1234,
        "input_tokens": 8123,
        "output_tokens": 912,
    }
    return TraceRecord(**(defaults | kwargs))


class TestFormatTraceJson:
    def test_1回の質問を平らなJSONの1行ぶんにする(self) -> None:
        record = _record()

        line = format_trace_json(record, thread_id=THREAD_ID, sequence_id=SEQUENCE_ID, index=INDEX)

        assert line == {
            "ts": record.started_at.astimezone().isoformat(timespec="seconds"),
            "thread_id": str(THREAD_ID.value),
            "sequence_id": str(SEQUENCE_ID.value),
            "question": record.question,
            "versions": {
                "model": "gpt-5.4",
                "system_prompt_sha256": record.system_prompt_sha256,
                "index": {
                    "path": "data/index.sqlite",
                    "modified_at": INDEX_MODIFIED_AT.astimezone().isoformat(timespec="seconds"),
                },
            },
            "tool_calls": [
                {
                    "name": "keyword_search",
                    "args": {"query": "ブランチ 作り直す lec08"},
                    "results": [
                        {
                            "block_id": str(CITED_ID),
                            "title": "第8回_演習資料",
                            "retrieval_source": "keyword",
                            "score": 1.0,
                            "visible": True,
                            "excerpt": "準備：lec08 ブランチを作る\n" + "あ" * 50,
                        }
                    ],
                }
            ],
            "answer_basis": {
                "declared": True,
                "answer_type": "grounded",
                "declared_ids": [str(CITED_ID), UNRETURNED_ID],
                "accepted_ids": [str(CITED_ID)],
                "rejected": [{"id": UNRETURNED_ID, "reason": "not_returned"}],
            },
            "citations": [{"block_id": str(CITED_ID), "title": "第8回_演習資料"}],
            "answer": record.answer,
            "answer_chars": 1234,
            "elapsed_s": 12.3,
            "usage": {"input_tokens": 8123, "output_tokens": 912},
        }

    def test_申告がなかった回答はdeclaredをfalseにする(self) -> None:
        line = format_trace_json(
            _record(answer_basis=None, citations=()),
            thread_id=THREAD_ID,
            sequence_id=SEQUENCE_ID,
            index=INDEX,
        )

        assert line["answer_basis"] == {"declared": False}

    def test_索引の更新日時が分からなければnullにする(self) -> None:
        line = format_trace_json(
            _record(),
            thread_id=THREAD_ID,
            sequence_id=SEQUENCE_ID,
            index=IndexVersion(path="data/index.sqlite", modified_at=None),
        )

        assert line["versions"]["index"] == {"path": "data/index.sqlite", "modified_at": None}


class TestFormatTraceText:
    def test_1回の質問ぶんを区切りの中にまとめる(self) -> None:
        record = _record()

        text = format_trace_text(record)

        assert text == (
            "--- trace ---\n"
            "[question]    演習用のブランチを作り直したいときのコマンドを教えてください。\n"
            '[tool call]   keyword_search(query="ブランチ 作り直す lec08")\n'
            "[tool return] 1件\n"
            "              c51d5265 第8回_演習資料       keyword 1.00  "
            "準備：lec08 ブランチを作る " + "あ" * 23 + " …\n"
            "[answer basis] grounded  申告 2 / 採用 1 / 外した 1\n"
            f"              {UNRETURNED_ID}  検索で返っていない ID\n"
            "[citations]   第8回_演習資料\n"
            "[answer]      1,234字  12.3秒  入力 8,123 / 出力 912 トークン\n"
            f"[versions]    model=gpt-5.4  prompt={record.system_prompt_sha256}\n"
            "--- end trace ---\n"
        )

    def test_申告がなかった回答はそのことを出す(self) -> None:
        text = format_trace_text(_record(answer_basis=None, citations=()))

        assert "[answer basis] 申告なし（record_answer_basis が呼ばれていない）\n" in text
        assert "[citations]   なし\n" in text

    def test_外した理由をそれぞれ言葉で出す(self) -> None:
        basis = DeclaredAnswerBasis(
            answer_type="mixed",
            declared_ids=(UNRETURNED_ID, str(CITED_ID)),
            accepted_ids=(),
            rejected=(
                RejectedBlockId(block_id=UNRETURNED_ID, reason="not_returned"),
                RejectedBlockId(block_id=str(CITED_ID), reason="not_visible"),
            ),
        )

        text = format_trace_text(_record(answer_basis=basis))

        assert f"              {UNRETURNED_ID}  検索で返っていない ID\n" in text
        assert f"              {CITED_ID}  表示可（visible）でない ID\n" in text


def _trace_log(tmp_path: Path, out: io.StringIO) -> TraceLog:
    return TraceLog(trace_file=tmp_path / "data" / "traces.jsonl", index=INDEX, out=out)


class TestTraceLog:
    def test_受け取った記録にIDを足してJSONLに1行足しターミナルに出す(self, tmp_path: Path) -> None:
        out = io.StringIO()
        trace_log = _trace_log(tmp_path, out)
        record = _record()

        trace_log.begin()
        trace_log.receive(record)
        trace_log.complete(thread_id=THREAD_ID, sequence_id=SEQUENCE_ID)

        lines = (tmp_path / "data" / "traces.jsonl").read_text(encoding="utf-8").splitlines()
        assert [json.loads(line) for line in lines] == [
            format_trace_json(record, thread_id=THREAD_ID, sequence_id=SEQUENCE_ID, index=INDEX)
        ]
        assert out.getvalue() == format_trace_text(record)

    def test_質問ごとにJSONLへ追記する(self, tmp_path: Path) -> None:
        trace_log = _trace_log(tmp_path, io.StringIO())

        for question in ("1問目", "2問目"):
            trace_log.begin()
            trace_log.receive(_record(question=question))
            trace_log.complete(thread_id=THREAD_ID, sequence_id=SEQUENCE_ID)

        lines = (tmp_path / "data" / "traces.jsonl").read_text(encoding="utf-8").splitlines()
        assert [json.loads(line)["question"] for line in lines] == ["1問目", "2問目"]

    def test_システムプロンプトの全文は同じハッシュで初めて出たときだけ書く(
        self, tmp_path: Path
    ) -> None:
        trace_log = _trace_log(tmp_path, io.StringIO())
        before = _record(system_prompt="丁寧に答えてください。")
        after = _record(system_prompt="簡潔に答えてください。")
        prompts_dir = tmp_path / "data" / "prompts"

        for record in (before, after):
            trace_log.begin()
            trace_log.receive(record)
            trace_log.complete(thread_id=THREAD_ID, sequence_id=SEQUENCE_ID)
        (prompts_dir / f"{before.system_prompt_sha256}.txt").write_text("書き換えない")
        trace_log.begin()
        trace_log.receive(before)
        trace_log.complete(thread_id=THREAD_ID, sequence_id=SEQUENCE_ID)

        assert sorted(path.name for path in prompts_dir.iterdir()) == sorted(
            [f"{before.system_prompt_sha256}.txt", f"{after.system_prompt_sha256}.txt"]
        )
        assert (prompts_dir / f"{after.system_prompt_sha256}.txt").read_text(
            encoding="utf-8"
        ) == "簡潔に答えてください。"
        assert (prompts_dir / f"{before.system_prompt_sha256}.txt").read_text() == "書き換えない"

    def test_記録を受け取っていなければ何も書かない(self, tmp_path: Path) -> None:
        out = io.StringIO()
        trace_log = _trace_log(tmp_path, out)

        trace_log.begin()
        trace_log.complete(thread_id=THREAD_ID, sequence_id=SEQUENCE_ID)

        assert not (tmp_path / "data" / "traces.jsonl").exists()
        assert out.getvalue() == ""


class _TracingEngine:
    """答えるたびに、質問を入れた記録を trace_sink に渡すフェイクエンジン"""

    def __init__(self, trace_log: TraceLog):
        self._trace_log = trace_log

    async def stream_response(
        self, message: str, *_args: object, **_kwargs: object
    ) -> AsyncIterator[TextDelta]:
        yield TextDelta(content="考え中")
        # 並んで答えている別の質問に記録が混ざらないことを確かめるため、ここで処理を譲る
        await asyncio.sleep(0)
        self._trace_log.receive(_record(question=message))
        yield TextDelta(content="回答")


class TestChatUseCaseTrace:
    async def test_保存した会話のスレッドとシーケンスのIDを記録に足す(self, tmp_path: Path) -> None:
        trace_log = _trace_log(tmp_path, io.StringIO())
        use_case = ChatUseCase(
            SqliteThreadRepository(init_chat_db(tmp_path / "chat.sqlite")),
            cast(ChatEngine, _TracingEngine(trace_log)),
            scope_resolver=cast(ScopeResolver, object()),
            trace_recorder=trace_log,
        )

        async def ask(question: str) -> tuple[str, ThreadId, SequenceId]:
            thread_id: ThreadId | None = None
            sequence_id: SequenceId | None = None
            async for event in use_case.execute(
                ChatInput(user_sub=UserId(value="local-user"), thread_id=None, message=question),
                assistant_message_id=MessageId(value=uuid4()),
            ):
                if isinstance(event, ThreadConfirmed):
                    thread_id = event.thread_id
                if isinstance(event, StreamCompleted):
                    sequence_id = event.sequence_id
            assert thread_id is not None
            assert sequence_id is not None
            return question, thread_id, sequence_id

        # HTTP のリクエストと同じく、質問ごとに別のタスクで並べて答えさせる
        asked = await asyncio.gather(
            asyncio.create_task(ask("1問目")), asyncio.create_task(ask("2問目"))
        )

        lines = (tmp_path / "data" / "traces.jsonl").read_text(encoding="utf-8").splitlines()
        written = sorted(
            (line["question"], line["thread_id"], line["sequence_id"])
            for line in map(json.loads, lines)
        )
        assert written == sorted(
            (question, str(thread_id.value), str(sequence_id.value))
            for question, thread_id, sequence_id in asked
        )
