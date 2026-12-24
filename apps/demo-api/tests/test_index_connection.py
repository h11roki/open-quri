"""教材索引の 1 本の接続を、検索とカタログが同時に使うときのテスト"""

import asyncio
import sqlite3
from array import array
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from threading import Event, Lock
from typing import Any

import pytest

from src.infrastructure.catalog_query_service import CatalogQueryService
from src.infrastructure.index_db import IndexConnection, connect_index
from src.infrastructure.retrieval import sqlite_retriever
from src.infrastructure.retrieval.sqlite_retriever import (
    SqliteKeywordRetriever,
    SqliteVectorRetriever,
)
from tests.conftest import FakeEmbedder


class ReadOverlapDetector:
    """読み取りの途中で、別の読み取りが始まったかを調べる。

    最初の読み取りを、行を取り出す前に待たせる。守られていなければ、その間に次の読み取りが
    必ず始まる。守られていれば、待ち時間が過ぎてから先へ進む。
    """

    _WAIT_SECONDS = 0.5

    def __init__(self) -> None:
        self.overlapped = Event()
        self.read_count = 0
        self._open_reads = 0
        self._lock = Lock()

    def start_read(self) -> None:
        with self._lock:
            self.read_count += 1
            self._open_reads += 1
            is_first = self.read_count == 1
            if self._open_reads > 1:
                self.overlapped.set()
        if is_first:
            self.overlapped.wait(self._WAIT_SECONDS)

    def finish_read(self) -> None:
        with self._lock:
            self._open_reads -= 1


def _observed_cursor(detector: ReadOverlapDetector) -> type[sqlite3.Cursor]:
    class ObservedCursor(sqlite3.Cursor):
        def execute(self, *args: Any) -> sqlite3.Cursor:
            super().execute(*args)
            detector.start_read()
            return self

        def fetchall(self) -> list[Any]:
            rows = super().fetchall()
            detector.finish_read()
            return rows

    return ObservedCursor


@pytest.fixture
def detector() -> ReadOverlapDetector:
    return ReadOverlapDetector()


@pytest.fixture
def observed_index(
    index_path: Path, detector: ReadOverlapDetector, monkeypatch: pytest.MonkeyPatch
) -> Iterator[IndexConnection]:
    """接続したあとの読み取りだけを detector で見る索引の接続"""
    observing = Event()
    cursor_type = _observed_cursor(detector)

    class ObservedConnection(sqlite3.Connection):
        def execute(self, *args: Any) -> sqlite3.Cursor:
            if not observing.is_set():
                return super().execute(*args)
            return self.cursor(cursor_type).execute(*args)

    connect = sqlite3.connect
    monkeypatch.setattr(
        sqlite3, "connect", lambda *a, **k: connect(*a, **{**k, "factory": ObservedConnection})
    )
    conn = connect_index(index_path)
    observing.set()
    yield conn
    conn.close()


def _keyword_search(conn: IndexConnection) -> Awaitable[Any]:
    return SqliteKeywordRetriever(conn).search("パーセプトロン")


def _other_keyword_search(conn: IndexConnection) -> Awaitable[Any]:
    return SqliteKeywordRetriever(conn).search("画像認識")


def _vector_search(conn: IndexConnection) -> Awaitable[Any]:
    return SqliteVectorRetriever(conn, FakeEmbedder()).search("ベイズの定理")


def _list_courses(conn: IndexConnection) -> Awaitable[Any]:
    return CatalogQueryService(conn, public_base_url="http://testserver").get_courses()


@pytest.mark.parametrize(
    ("first", "second"),
    [
        pytest.param(_keyword_search, _other_keyword_search, id="キーワード同士"),
        pytest.param(_keyword_search, _vector_search, id="キーワードとベクトル"),
        pytest.param(_vector_search, _list_courses, id="ベクトルとカタログ"),
        pytest.param(_keyword_search, _list_courses, id="キーワードとカタログ"),
    ],
)
async def test_同時に頼んでも索引の読み取りは重ならない(
    first: Callable[[IndexConnection], Awaitable[Any]],
    second: Callable[[IndexConnection], Awaitable[Any]],
    observed_index: IndexConnection,
    detector: ReadOverlapDetector,
) -> None:
    results = await asyncio.gather(
        first(observed_index), second(observed_index), return_exceptions=True
    )

    assert detector.read_count >= 2, "前提: どちらの読み取りも見えていること"
    assert not detector.overlapped.is_set()
    assert all(isinstance(result, list) and result for result in results)


async def test_ベクトル検索の類似度を計算している間も別の検索ができる(
    index_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calculating = Event()
    other_search_finished = Event()
    finished_while_calculating: list[bool] = []

    def wait_for_other_search(_query: list[float], _target: array) -> float:
        if not calculating.is_set():
            calculating.set()
            finished_while_calculating.append(other_search_finished.wait(5))
        return 0.0

    monkeypatch.setattr(sqlite_retriever, "_cosine_similarity", wait_for_other_search)
    conn = connect_index(index_path)
    try:
        vector_search = asyncio.create_task(
            SqliteVectorRetriever(conn, FakeEmbedder()).search("ベイズの定理")
        )
        assert await asyncio.to_thread(calculating.wait, 5)
        await SqliteKeywordRetriever(conn).search("パーセプトロン")
        other_search_finished.set()
        await vector_search
    finally:
        conn.close()

    assert finished_while_calculating == [True]
