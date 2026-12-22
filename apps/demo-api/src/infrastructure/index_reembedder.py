"""既存の索引から、埋め込みだけを作り直した索引を作る処理

教材ファイルを使わず、索引にあるチャンクの文をそのまま埋め直す。
判断の理由は docs/adr/0004-reembed-index-without-rechunking.md。
"""

import sqlite3
from pathlib import Path

from src.infrastructure.embeddings import Embedder
from src.infrastructure.index_db import (
    EmbeddingModel,
    IndexEmbeddingModelMismatchError,
    connect_index,
    create_index_schema,
    ensure_index_embedding_model,
)
from src.infrastructure.retrieval.sqlite_retriever import embedding_to_blob

_COPIED_TABLES = ("courses", "lectures", "materials", "blocks")
_SELECT_CHUNKS = "SELECT id, block_id, chunk_idx, chunk_text FROM chunks ORDER BY id"
_SAVE_BATCH_SIZE = 100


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
        ReembedError: 出力が既にある、または途中のファイルが元の索引か埋め込みモデルと合わない
    """
    if output_path.exists():
        raise ReembedError(f"出力のファイルが既にあります: {output_path}")
    partial_path = output_path.with_name(f"{output_path.name}.partial")
    source = connect_index(source_path)
    try:
        if not partial_path.exists():
            _create_partial_index(source, partial_path, embedder.model)
        chunk_count = await _embed_remaining_chunks(source, partial_path, embedder)
    finally:
        source.close()
    partial_path.rename(output_path)
    return chunk_count


def _create_partial_index(
    source: sqlite3.Connection, partial_path: Path, embedding_model: EmbeddingModel
) -> None:
    partial = sqlite3.connect(partial_path)
    try:
        create_index_schema(partial, embedding_model=embedding_model)
        for table in _COPIED_TABLES:
            rows = _table_rows(source, table)
            if rows:
                placeholders = ", ".join("?" * len(rows[0]))
                partial.executemany(f"INSERT INTO {table} VALUES ({placeholders})", rows)
        partial.commit()
    finally:
        partial.close()


async def _embed_remaining_chunks(
    source: sqlite3.Connection, partial_path: Path, embedder: Embedder
) -> int:
    chunks = [tuple(row) for row in source.execute(_SELECT_CHUNKS)]
    partial = sqlite3.connect(partial_path)
    partial.row_factory = sqlite3.Row
    try:
        saved_count = _count_saved_chunks(source, partial, partial_path, chunks, embedder.model)
        for start in range(saved_count, len(chunks), _SAVE_BATCH_SIZE):
            batch = chunks[start : start + _SAVE_BATCH_SIZE]
            embeddings = await embedder.embed_batch([text for *_, text in batch])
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
    source: sqlite3.Connection,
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
            _table_rows(partial, table) == _table_rows(source, table) for table in _COPIED_TABLES
        )
    except (IndexEmbeddingModelMismatchError, sqlite3.DatabaseError) as e:
        raise _partial_mismatch(partial_path) from e
    if not belongs_to_source:
        raise _partial_mismatch(partial_path)
    return len(saved_chunks)


def _table_rows(conn: sqlite3.Connection, table: str) -> list[tuple]:
    return [tuple(row) for row in conn.execute(f"SELECT * FROM {table} ORDER BY rowid")]


def _partial_mismatch(partial_path: Path) -> ReembedError:
    return ReembedError(
        f"途中まで作ったファイルが、元の索引か埋め込みモデルと合いません: {partial_path}\n"
        "前と同じ元の索引と LLM_PROVIDER で実行するか、最初から作り直すならこのファイルを"
        "削除してください。"
    )
