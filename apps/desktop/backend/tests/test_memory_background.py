"""配信した版だけを処理し、未完了の仕事と生成中の追記を失わない。"""

import asyncio
import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from quri_desktop_backend.local_api import create_local_api, init_chat_db
from quri_desktop_backend.memory_background import MemoryAfterResponse, MemoryJobs, record_delivery


def _jobs(tmp_path, process):
    path = tmp_path / "chat.sqlite"
    init_chat_db(path).close()
    jobs = MemoryJobs(path, process=process)
    jobs.watch_threads()
    return jobs


def _save(jobs, thread_id=None, *, delivered=True):
    thread_id = UUID(int=1) if thread_id is None else thread_id
    sequence_id = uuid4()
    with closing(sqlite3.connect(jobs.path)) as conn, conn:
        conn.execute(
            "INSERT INTO threads (external_id, created_at, updated_at) VALUES (?, '2026-01-01', '2026-01-01') ON CONFLICT DO NOTHING",
            (str(thread_id),),
        )
        thread = conn.execute(
            "SELECT id FROM threads WHERE external_id=?", (str(thread_id),)
        ).fetchone()[0]
        seq = conn.execute(
            "INSERT INTO sequences (external_id, thread_id, created_at) VALUES (?, ?, '2026-01-01')",
            (str(sequence_id), thread),
        ).lastrowid
        conn.execute("UPDATE threads SET current_leaf_sequence_id=? WHERE id=?", (seq, thread))
    if delivered:
        jobs.delivered([(thread_id, sequence_id)])
    return sequence_id


def test_失敗した仕事を再起動後に再試行し_成功した仕事は繰り返さない(tmp_path):
    async def run():
        seen = []

        async def fail(thread_id, revision):
            raise ValueError("合成のモデル失敗")

        jobs = _jobs(tmp_path, fail)
        _save(jobs)
        jobs.start()
        await jobs.task

        async def succeed(thread_id, revision):
            seen.append(thread_id)
            return True

        restarted = MemoryJobs(jobs.path, process=succeed)
        for _ in range(2):
            restarted.start()
            await restarted.task
        assert seen == [UUID(int=1)]

    asyncio.run(run())


@pytest.mark.parametrize("append", [False, True])
def test_キャンセルと生成中の追記で仕事を失わない(tmp_path, append):
    async def run():
        started = asyncio.Event()
        seen = []

        async def block(thread_id, revision):
            started.set()
            await asyncio.Event().wait()

        jobs = _jobs(tmp_path, block)
        _save(jobs)
        jobs.start()
        await started.wait()
        if append:
            _save(jobs)
        jobs.task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await jobs.task

        async def succeed(thread_id, revision):
            seen.append(thread_id)
            if len(seen) == 1:
                _save(restarted)
                assert not restarted.current(thread_id, revision)
                restarted.start()
            return True

        restarted = MemoryJobs(jobs.path, process=succeed)
        restarted.start()
        await restarted.task
        assert seen == [UUID(int=1), UUID(int=1)]

    asyncio.run(run())


@pytest.mark.parametrize("other_chat, send_fails", [(False, False), (True, False), (False, True)])
def test_別リクエストの完了では配信中の回答を取り込まない(tmp_path, other_chat, send_fails):
    async def run():
        waiting, release = asyncio.Event(), asyncio.Event()
        seen = []

        async def process(thread_id, revision):
            seen.append(thread_id)
            return True

        jobs = _jobs(tmp_path, process)

        async def app(scope, receive, send):
            if scope["path"] == "/v1/chat":
                thread_id = UUID(int=scope["thread"])
                sequence_id = _save(jobs, thread_id, delivered=False)
                record_delivery(thread_id, sequence_id)
            await send({"type": "http.response.body", "body": b"done", "more_body": False})

        async def send(message):
            pass

        async def chat_send(message):
            waiting.set()
            await release.wait()
            if send_fails:
                raise OSError("合成の配信失敗")

        middleware = MemoryAfterResponse(app, jobs=jobs)
        chat = asyncio.create_task(
            middleware({"type": "http", "path": "/v1/chat", "thread": 1}, None, chat_send)
        )
        await waiting.wait()
        await middleware(
            {"type": "http", "path": "/v1/chat" if other_chat else "/v1/threads", "thread": 2},
            None,
            send,
        )
        await jobs.task
        assert UUID(int=1) not in seen
        release.set()
        if send_fails:
            with pytest.raises(OSError, match="配信失敗"):
                await chat
            jobs.start()
        else:
            await chat
        await jobs.task
        assert seen.count(UUID(int=1)) == (0 if send_fails else 1)

    asyncio.run(run())


def test_新しい版を先に配信しても古い応答の完了で未配信扱いへ戻さない(tmp_path):
    async def process(thread_id, revision):
        return True

    jobs = _jobs(tmp_path, process)
    old = _save(jobs, delivered=False)
    latest = _save(jobs, delivered=False)
    assert not jobs.current(UUID(int=1), 2)
    jobs.delivered([(UUID(int=1), latest), (UUID(int=1), old)])
    assert jobs.current(UUID(int=1), 2)


@pytest.mark.parametrize("changed_during_read", [False, True])
def test_配信済みの現在の版だけを更新し_失敗しても回答は保持する(
    tmp_path, monkeypatch, changed_during_read
):
    from httpx import ASGITransport, AsyncClient
    from quri_chat_core.application.chat_engine_event import TextDelta

    from quri_desktop_backend import local_api

    class Engine:
        async def stream_response(self, message, history, **kwargs):
            yield TextDelta("合成の回答")

    async def empty(*args):
        return None

    monkeypatch.setattr(local_api, "create_chat_engine", lambda *a, **kw: Engine())
    monkeypatch.setattr(local_api, "OpenAIResponsesModel", lambda *a, **kw: None)
    monkeypatch.setattr(local_api, "OpenAIChatGPTProvider", lambda **kw: None)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    seen = []

    async def fail(conversations, **kwargs):
        seen.extend(conversations)
        raise RuntimeError("合成のモデル障害")

    monkeypatch.setattr(local_api, "update_memory", fail)
    read = local_api.read_repository

    async def changed_read(*args, **kwargs):
        conversations = await read(*args, **kwargs)
        with closing(sqlite3.connect(tmp_path / "chat.sqlite")) as conn, conn:
            conn.execute("UPDATE threads SET title='取得中に変わった合成の題名'")
        return conversations

    if changed_during_read:
        monkeypatch.setattr(local_api, "read_repository", changed_read)

    async def run():
        app = create_local_api(
            data_dir=tmp_path,
            cloud_get=empty,
            slide_check=empty,
            html_check=empty,
            memory_destination=tmp_path / "memory",
        )
        async with AsyncClient(transport=ASGITransport(app), base_url="http://test") as client:
            response = await client.post(
                "/v1/chat", json={"message": "合成の質問", "request_token": str(UUID(int=1))}
            )
            assert response.status_code == 200
            assert "合成の回答" in response.text and "[DONE]" in response.text
            await app.state.memory_jobs.task
            if changed_during_read:
                assert seen == []
                monkeypatch.setattr(local_api, "read_repository", read)
                await client.get("/v1/threads")
                await app.state.memory_jobs.task
                assert seen[0].title == "取得中に変わった合成の題名"
            assert len(seen) == 1
            assert [m.content for m in seen[0].messages] == ["合成の質問", "合成の回答"]

    asyncio.run(run())


def test_会話更新と仕事の登録を同じトランザクションで確定する(tmp_path):
    async def process(thread_id, revision):
        return True

    jobs = _jobs(tmp_path, process)
    sequence_id = _save(jobs, delivered=False)
    with closing(sqlite3.connect(jobs.path)) as conn, conn:
        conn.execute("DELETE FROM memory_pending")
        conn.commit()
        conn.execute("UPDATE threads SET title='合成の訂正'")
        assert conn.execute("SELECT COUNT(*) FROM memory_pending").fetchone()[0] == 1
        conn.rollback()
        assert conn.execute("SELECT COUNT(*) FROM memory_pending").fetchone()[0] == 0
        conn.execute("UPDATE threads SET title='合成の確定'")
    restarted = MemoryJobs(jobs.path, process=process)
    restarted.watch_threads()
    assert not restarted.current(UUID(int=1), 1)
    restarted.delivered([(UUID(int=1), sequence_id)])
    assert restarted.current(UUID(int=1), 1)
