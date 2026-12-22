"""index_reembedder のテスト"""

import sqlite3
from pathlib import Path

import pytest

from src.infrastructure.index_builder import build_index
from src.infrastructure.index_db import (
    EmbeddingModel,
    IndexNotFoundError,
    connect_index,
    ensure_index_embedding_model,
)
from src.infrastructure.index_reembedder import ReembedError, reembed_index
from src.infrastructure.retrieval.sqlite_retriever import SqliteVectorRetriever
from tests.conftest import NN_TEXT, FakeEmbedder

_NEW_MODEL = EmbeddingModel(name="fake-new", dimensions=48)


class RecordingEmbedder(FakeEmbedder):
    """埋め込んだ文を記録し、fail_after 件を超える呼び出しで失敗する"""

    def __init__(self, model: EmbeddingModel = _NEW_MODEL, *, fail_after: int | None = None):
        super().__init__(model)
        self.embedded: list[str] = []
        self._fail_after = fail_after

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if self._fail_after is not None and len(self.embedded) + len(texts) > self._fail_after:
            raise ConnectionError("途中で切れた")
        self.embedded += texts
        return await super().embed_batch(texts)


def _rows(path: Path, sql: str) -> list[tuple]:
    conn = sqlite3.connect(path)
    try:
        return conn.execute(sql).fetchall()
    finally:
        conn.close()


_CONTENT_QUERIES = [
    "SELECT * FROM courses",
    "SELECT * FROM lectures",
    "SELECT * FROM materials",
    "SELECT * FROM blocks",
    "SELECT id, block_id, chunk_idx, chunk_text FROM chunks",
]


@pytest.fixture
async def large_index_path(materials_dir: Path, tmp_path: Path) -> Path:
    """1 回の保存の単位（100 件）を超えるチャンクを持つ索引"""
    (materials_dir / "nn.txt").write_text(NN_TEXT * 60, encoding="utf-8")
    path = tmp_path / "large.sqlite"
    await build_index(materials_dir, path, FakeEmbedder())
    assert _rows(path, "SELECT count(*) FROM chunks")[0][0] > 200
    return path


@pytest.fixture
def output(tmp_path: Path) -> Path:
    return tmp_path / "new.sqlite"


@pytest.fixture
def partial(tmp_path: Path) -> Path:
    return tmp_path / "new.sqlite.partial"


class TestReembedIndex:
    async def test_埋め込み以外は元の索引と一致し元の索引は変わらない(
        self, large_index_path: Path, output: Path, partial: Path
    ) -> None:
        source_bytes = large_index_path.read_bytes()

        chunk_count = await reembed_index(large_index_path, output, RecordingEmbedder())

        for sql in _CONTENT_QUERIES:
            assert _rows(output, sql) == _rows(large_index_path, sql)
        assert chunk_count == _rows(output, "SELECT count(*) FROM chunks")[0][0]
        assert large_index_path.read_bytes() == source_bytes
        assert not partial.exists()

    async def test_新しい索引は新しい埋め込みモデルで検索できる(
        self, index_path: Path, output: Path
    ) -> None:
        await reembed_index(index_path, output, RecordingEmbedder())

        conn = connect_index(output)
        try:
            ensure_index_embedding_model(conn, _NEW_MODEL)
            blocks = await SqliteVectorRetriever(conn, FakeEmbedder(_NEW_MODEL)).search(
                "ベイズの定理は事前確率と尤度から事後確率を計算する"
            )
        finally:
            conn.close()
        assert "ベイズの定理" in blocks[0].content

    async def test_途中で失敗しても続きから始めて同じ索引ができる(
        self, large_index_path: Path, output: Path, partial: Path, tmp_path: Path
    ) -> None:
        interrupted = RecordingEmbedder(fail_after=150)
        with pytest.raises(ConnectionError):
            await reembed_index(large_index_path, output, interrupted)
        assert partial.exists()
        assert not output.exists()

        resumed = RecordingEmbedder()
        await reembed_index(large_index_path, output, resumed)

        uninterrupted = tmp_path / "uninterrupted.sqlite"
        await reembed_index(large_index_path, uninterrupted, RecordingEmbedder())
        all_chunks = "SELECT * FROM chunks"
        assert _rows(output, all_chunks) == _rows(uninterrupted, all_chunks)
        assert interrupted.embedded + resumed.embedded == [
            text for (text,) in _rows(large_index_path, "SELECT chunk_text FROM chunks ORDER BY id")
        ]

    async def test_途中のファイルが別の埋め込みモデルのものなら止める(
        self, large_index_path: Path, output: Path, partial: Path
    ) -> None:
        with pytest.raises(ConnectionError):
            await reembed_index(large_index_path, output, RecordingEmbedder(fail_after=150))
        before = partial.read_bytes()

        with pytest.raises(ReembedError, match=r"new\.sqlite\.partial"):
            await reembed_index(large_index_path, output, RecordingEmbedder(EmbeddingModel("x", 8)))

        assert partial.read_bytes() == before

    @pytest.mark.parametrize(
        "change",
        [
            "UPDATE chunks SET chunk_text = '別の文' WHERE id = 1",
            "UPDATE blocks SET content = '別の文'",
        ],
        ids=["チャンク", "ブロック"],
    )
    async def test_途中のファイルが別の索引のものなら止める(
        self, large_index_path: Path, output: Path, partial: Path, change: str
    ) -> None:
        with pytest.raises(ConnectionError):
            await reembed_index(large_index_path, output, RecordingEmbedder(fail_after=150))
        with sqlite3.connect(partial) as conn:
            conn.execute(change)
        conn.close()

        with pytest.raises(ReembedError, match=r"new\.sqlite\.partial"):
            await reembed_index(large_index_path, output, RecordingEmbedder())

    async def test_途中のファイルが索引でなければ止める(
        self, index_path: Path, output: Path, partial: Path
    ) -> None:
        partial.write_text("索引ではないファイル", encoding="utf-8")

        with pytest.raises(ReembedError, match=r"new\.sqlite\.partial"):
            await reembed_index(index_path, output, RecordingEmbedder())

    async def test_出力が既にあれば上書きせずに止める(self, index_path: Path, output: Path) -> None:
        output.write_text("前に作った索引", encoding="utf-8")

        with pytest.raises(ReembedError, match=r"new\.sqlite"):
            await reembed_index(index_path, output, RecordingEmbedder())

        assert output.read_text(encoding="utf-8") == "前に作った索引"

    async def test_出力に元の索引を指定すると止める(self, index_path: Path) -> None:
        before = index_path.read_bytes()

        with pytest.raises(ReembedError):
            await reembed_index(index_path, index_path, RecordingEmbedder())

        assert index_path.read_bytes() == before

    async def test_元の索引がなければ何も作らない(
        self, tmp_path: Path, output: Path, partial: Path
    ) -> None:
        with pytest.raises(IndexNotFoundError):
            await reembed_index(tmp_path / "missing.sqlite", output, RecordingEmbedder())

        assert not partial.exists()

    async def test_出力のフォルダがなければ止める(self, index_path: Path, tmp_path: Path) -> None:
        with pytest.raises(ReembedError, match="missing-dir"):
            await reembed_index(
                index_path, tmp_path / "missing-dir/new.sqlite", RecordingEmbedder()
            )

    async def test_写している途中で止まっても同じコマンドでやり直せる(
        self, index_path: Path, output: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def interrupt(*_args: object) -> None:
            raise KeyboardInterrupt

        with monkeypatch.context() as patched:
            patched.setattr("src.infrastructure.index_reembedder._copy_table", interrupt)
            with pytest.raises(KeyboardInterrupt):
                await reembed_index(index_path, output, RecordingEmbedder())

        await reembed_index(index_path, output, RecordingEmbedder())

        assert _rows(output, "SELECT * FROM blocks") == _rows(index_path, "SELECT * FROM blocks")

    async def test_作っている間に出力ができたら上書きせずに止める(
        self, index_path: Path, output: Path, partial: Path
    ) -> None:
        class OutputCreatingEmbedder(RecordingEmbedder):
            async def embed_batch(self, texts: list[str]) -> list[list[float]]:
                output.write_text("別の処理が作った索引", encoding="utf-8")
                return await super().embed_batch(texts)

        with pytest.raises(ReembedError, match=r"new\.sqlite"):
            await reembed_index(index_path, output, OutputCreatingEmbedder())

        assert output.read_text(encoding="utf-8") == "別の処理が作った索引"
        assert partial.exists()

    async def test_次元数の違う埋め込みは保存せずに止める(
        self, index_path: Path, output: Path, partial: Path
    ) -> None:
        class EmptyVectorEmbedder(RecordingEmbedder):
            async def embed_batch(self, texts: list[str]) -> list[list[float]]:
                return [*(await super().embed_batch(texts))[:-1], []]

        with pytest.raises(ReembedError, match="次元"):
            await reembed_index(index_path, output, EmptyVectorEmbedder())

        assert _rows(partial, "SELECT count(*) FROM chunks") == [(0,)]

    async def test_元の索引に余分な列があっても必要な列だけを写す(
        self, index_path: Path, output: Path
    ) -> None:
        with sqlite3.connect(index_path) as conn:
            conn.execute("ALTER TABLE materials ADD COLUMN note TEXT")
        conn.close()

        await reembed_index(index_path, output, RecordingEmbedder())

        titles = "SELECT id, title, file_name FROM materials"
        assert _rows(output, titles) == _rows(index_path, titles)

    async def test_途中のファイルが使用中なら合わないとは言わずに元のエラーを上げる(
        self, large_index_path: Path, output: Path, partial: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(ConnectionError):
            await reembed_index(large_index_path, output, RecordingEmbedder(fail_after=150))
        connect = sqlite3.connect
        monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: connect(*a, **{"timeout": 0, **k}))
        lock = connect(partial)
        lock.execute("BEGIN EXCLUSIVE")
        try:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                await reembed_index(large_index_path, output, RecordingEmbedder())
        finally:
            lock.close()
