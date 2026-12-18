"""回答の版ごとの配信完了を確認して、未完了のメモリ更新を処理する。"""

import asyncio
import logging
import os
import sqlite3
from collections.abc import Awaitable, Callable
from contextlib import closing
from contextvars import ContextVar
from pathlib import Path
from uuid import UUID

from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger(__name__)
_deliveries: ContextVar[list[tuple[UUID, UUID]] | None] = ContextVar(
    "memory_deliveries", default=None
)

_READY = """SELECT p.thread_id, p.revision FROM memory_pending p
JOIN threads t ON t.external_id=p.thread_id
WHERE t.current_leaf_sequence_id=p.delivered_sequence_id"""


def record_delivery(thread_id: UUID, sequence_id: UUID) -> None:
    """保存完了イベントと、それを配信するHTTP応答を対応させる。"""
    if (deliveries := _deliveries.get()) is not None:
        deliveries.append((thread_id, sequence_id))


class MemoryJobs:
    def __init__(self, path: Path, *, process: Callable[[UUID, int], Awaitable[bool]]) -> None:
        self.path, self.process = path, process
        self.task: asyncio.Task[None] | None = None
        self.requested = False
        descriptor = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        os.close(descriptor)
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS memory_pending (thread_id TEXT PRIMARY KEY, revision INTEGER NOT NULL, delivered_sequence_id INTEGER)"
            )
            conn.execute("SELECT delivered_sequence_id FROM memory_pending LIMIT 0")

    def watch_threads(self) -> None:
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.executescript("""
                CREATE TRIGGER IF NOT EXISTS memory_thread_changed
                AFTER UPDATE OF current_leaf_sequence_id, title ON threads
                WHEN NEW.current_leaf_sequence_id IS NOT OLD.current_leaf_sequence_id
                     OR NEW.title IS NOT OLD.title
                BEGIN
                    INSERT INTO memory_pending (thread_id, revision) VALUES (NEW.external_id, 1)
                    ON CONFLICT(thread_id) DO UPDATE SET revision=revision+1;
                END;
            """)

    def delivered(self, deliveries: list[tuple[UUID, UUID]]) -> None:
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.executemany(
                """
                UPDATE memory_pending SET delivered_sequence_id=s.id
                FROM sequences s JOIN threads t ON t.current_leaf_sequence_id=s.id
                WHERE memory_pending.thread_id=t.external_id AND t.external_id=? AND s.external_id=?
            """,
                [(str(t), str(s)) for t, s in deliveries],
            )

    def current(self, thread_id: UUID, revision: int) -> bool:
        with closing(sqlite3.connect(self.path)) as conn:
            return bool(
                conn.execute(
                    _READY + " AND p.thread_id=? AND p.revision=?", (str(thread_id), revision)
                ).fetchone()
            )

    def start(self) -> None:
        self.requested = True
        if self.task is None or self.task.done():
            self.task = asyncio.create_task(self._drain())

    async def _drain(self) -> None:
        while self.requested:
            self.requested = False
            with closing(sqlite3.connect(self.path)) as conn:
                pending = conn.execute(_READY + " ORDER BY p.rowid").fetchall()
            for thread_id, revision in pending:
                try:
                    if await self.process(UUID(thread_id), revision):
                        with closing(sqlite3.connect(self.path)) as conn, conn:
                            conn.execute(
                                "DELETE FROM memory_pending WHERE thread_id=? AND revision=?",
                                (thread_id, revision),
                            )
                except Exception:
                    logger.exception(
                        "メモリ更新に失敗しました。仕事を残して次の契機で再試行します。"
                    )


class MemoryAfterResponse:
    def __init__(self, app: ASGIApp, *, jobs: MemoryJobs) -> None:
        self.app, self.jobs = app, jobs

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        deliveries: list[tuple[UUID, UUID]] = []
        token = _deliveries.set(deliveries)
        finished = False

        async def sent(message: Message) -> None:
            nonlocal finished
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                finished = True

        try:
            await self.app(scope, receive, sent)
        finally:
            _deliveries.reset(token)
            if finished:
                try:
                    self.jobs.delivered(deliveries)
                    self.jobs.start()
                except Exception:
                    logger.exception("配信済み回答のメモリ更新を起動できませんでした。")
