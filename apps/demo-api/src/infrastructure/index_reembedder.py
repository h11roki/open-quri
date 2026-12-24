"""既存の索引から、埋め込みだけを作り直した索引を作る処理

教材ファイルを使わず、索引にあるチャンクの文をそのまま埋め直す。
判断の理由は docs/adr/0004-reembed-index-without-rechunking.md。
"""

import sqlite3
from pathlib import Path

from src.infrastructure.embeddings import Embedder
from src.infrastructure.index_db import (
    EmbeddingModel,
    IndexConnection,
    IndexEmbeddingModelMismatchError,
    connect_index,
    create_index_schema,
    ensure_index_embedding_model,
)
from src.infrastructure.retrieval.sqlite_retriever import embedding_to_blob

_COPIED_TABLES = ("courses", "lectures", "materials", "blocks")
_SELECT_CHUNKS = "SELECT id, block_id, chunk_idx, chunk_text FROM chunks ORDER BY id"
_SAVE_BATCH_SIZE = 100
_NOT_AN_INDEX_ERRORS = (sqlite3.SQLITE_NOTADB, sqlite3.SQLITE_ERROR)


class ReembedError(Exception):
    """索引の埋め込みを作り直せない"""


async def reembed_index(source_path: Path, output_path: Path, embedder: Embedder) -> int:
    """source_path の索引のチャンクを embedder で埋め直し、output_path に新しい索引を作る。

    途中で止まると `<output_path>.partial` が残り、次の実行はその続きから始める。

    Returns:
        新しい索引のチャンクの件数

    Raises:
        IndexNotFoundError: 元の索引が存在しない
        IndexSchemaMismatchError: 元の索引のスキーマバージョンが一致しない
        ReembedError: 出力が既にある、出力のフォルダがない、途中のファイルが元の索引か
            埋め込みモデルと合わない、または埋め込みの次元数がモデルと違う
    """
    _ensure_output_is_free(output_path)
    if not output_path.parent.is_dir():
        raise ReembedError(f"出力のフォルダがありません: {output_path.parent}")
    partial_path = output_path.with_name(f"{output_path.name}.partial")
    source = connect_index(source_path)
    try:
        if not partial_path.exists():
            _create_partial_index(source, partial_path, embedder.model)
        chunk_count = await _embed_remaining_chunks(source, partial_path, embedder)
    finally:
        source.close()
    _ensure_output_is_free(output_path)
    partial_path.rename(output_path)
    return chunk_count


def _ensure_output_is_free(output_path: Path) -> None:
    if output_path.exists():
        raise ReembedError(f"出力のファイルが既にあります: {output_path}")


def _create_partial_index(
    source: IndexConnection, partial_path: Path, embedding_model: EmbeddingModel
) -> None:
    """途中のファイルを作る。写し終える前に止まったものを続きと取り違えないよう、最後に名前を付ける"""
    unfinished_path = partial_path.with_name(f"{partial_path.name}.unfinished")
    unfinished_path.unlink(missing_ok=True)
    unfinished = sqlite3.connect(unfinished_path)
    try:
        create_index_schema(unfinished, embedding_model=embedding_model)
        for table in _COPIED_TABLES:
            _copy_table(source, unfinished, table)
        unfinished.commit()
    finally:
        unfinished.close()
    unfinished_path.rename(partial_path)


def _copy_table(source: IndexConnection, target: sqlite3.Connection, table: str) -> None:
    columns = _column_names(target, table)
    target.executemany(
        f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({', '.join('?' * len(columns))})",
        _table_rows(source, table, columns),
    )


async def _embed_remaining_chunks(
    source: IndexConnection, partial_path: Path, embedder: Embedder
) -> int:
    chunks = [tuple(row) for row in source.execute(_SELECT_CHUNKS)]
    partial = sqlite3.connect(partial_path)
    partial.row_factory = sqlite3.Row
    try:
        saved_count = _count_saved_chunks(source, partial, partial_path, chunks, embedder.model)
        for start in range(saved_count, len(chunks), _SAVE_BATCH_SIZE):
            batch = chunks[start : start + _SAVE_BATCH_SIZE]
            embeddings = await embedder.embed_batch([text for *_, text in batch])
            if any(len(embedding) != embedder.model.dimensions for embedding in embeddings):
                raise ReembedError(
                    f"{embedder.model.name} が {embedder.model.dimensions} 次元でない埋め込みを"
                    "返しました。同じコマンドを実行すると続きから始まります。"
                )
            partial.executemany(
                "INSERT INTO chunks (id, block_id, chunk_idx, chunk_text, embedding) "
                "VALUES (?, ?, ?, ?, ?)",
                [
                    (*chunk, embedding_to_blob(embedding))
                    for chunk, embedding in zip(batch, embeddings, strict=True)
                ],
            )
            partial.commit()
    finally:
        partial.close()
    return len(chunks)


def _count_saved_chunks(
    source: IndexConnection,
    partial: sqlite3.Connection,
    partial_path: Path,
    chunks: list[tuple],
    embedding_model: EmbeddingModel,
) -> int:
    """途中のファイルがこの作り直しの続きであることを確かめ、保存済みのチャンクの件数を返す"""
    try:
        ensure_index_embedding_model(partial, embedding_model)
        saved_chunks = [tuple(row) for row in partial.execute(_SELECT_CHUNKS)]
        belongs_to_source = saved_chunks == chunks[: len(saved_chunks)] and all(
            _table_rows(partial, table, columns) == _table_rows(source, table, columns)
            for table in _COPIED_TABLES
            for columns in [_column_names(partial, table)]
        )
    except IndexEmbeddingModelMismatchError as e:
        raise _partial_mismatch(partial_path) from e
    except sqlite3.DatabaseError as e:
        if e.sqlite_errorcode not in _NOT_AN_INDEX_ERRORS:
            raise
        raise _partial_mismatch(partial_path) from e
    if not belongs_to_source:
        raise _partial_mismatch(partial_path)
    return len(saved_chunks)


def _column_names(conn: sqlite3.Connection, table: str) -> list[str]:
    return [name for _, name, *_ in conn.execute(f"PRAGMA table_info({table})")]


def _table_rows(
    conn: IndexConnection | sqlite3.Connection, table: str, columns: list[str]
) -> list[tuple]:
    rows = conn.execute(f"SELECT {', '.join(columns)} FROM {table} ORDER BY rowid")
    return [tuple(row) for row in rows]


def _partial_mismatch(partial_path: Path) -> ReembedError:
    return ReembedError(
        f"途中まで作ったファイルが、元の索引か埋め込みモデルと合いません: {partial_path}\n"
        "前と同じ元の索引と LLM_PROVIDER で実行するか、最初から作り直すならこのファイルを"
        "削除してください。"
    )
