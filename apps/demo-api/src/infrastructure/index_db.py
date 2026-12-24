"""index.sqlite - 事前索引データベース

教材メタデータ（courses / lectures / materials）、検索対象ブロック、
埋め込みチャンクを格納する読み取り専用の事前索引。

スキーマは migration を持たない（壊れたら削除して再生成する使い捨て設計）。
スキーマを変更したら SCHEMA_VERSION を上げ、索引を作り直すこと。
"""

import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

SCHEMA_VERSION = "2"


@dataclass(frozen=True)
class EmbeddingModel:
    """埋め込みの種類。索引を作ったときと検索するときで同じでなければ、類似度に意味がない。"""

    name: str
    dimensions: int


_SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS index_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS courses (
    slug     TEXT PRIMARY KEY,
    title    TEXT NOT NULL,
    position INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS lectures (
    course_slug TEXT NOT NULL REFERENCES courses(slug),
    slug        TEXT NOT NULL,
    title       TEXT NOT NULL,
    position    INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (course_slug, slug)
);

CREATE TABLE IF NOT EXISTS materials (
    id           TEXT PRIMARY KEY,
    course_slug  TEXT NOT NULL,
    lecture_slug TEXT NOT NULL,
    title        TEXT NOT NULL,
    file_name    TEXT NOT NULL,
    visible      INTEGER NOT NULL DEFAULT 1,
    position     INTEGER NOT NULL DEFAULT 0,
    google_drive_file_id TEXT,
    FOREIGN KEY (course_slug, lecture_slug) REFERENCES lectures(course_slug, slug)
);

CREATE TABLE IF NOT EXISTS blocks (
    id           TEXT PRIMARY KEY,
    material_id  TEXT NOT NULL REFERENCES materials(id),
    block_number INTEGER NOT NULL,
    content      TEXT NOT NULL,
    page_number  INTEGER
);
CREATE INDEX IF NOT EXISTS blocks_material_id_idx ON blocks(material_id);

CREATE TABLE IF NOT EXISTS chunks (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    block_id   TEXT NOT NULL REFERENCES blocks(id),
    chunk_idx  INTEGER NOT NULL,
    chunk_text TEXT NOT NULL,
    embedding  BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_block_id_idx ON chunks(block_id);
"""


class IndexNotFoundError(Exception):
    """index.sqlite が存在しない"""

    def __init__(self, path: Path):
        self.path = path
        super().__init__(
            f"教材索引が見つかりません: {path}\n"
            "apps/demo-api/scripts/build_index.py で索引を生成するか、"
            "生成済みの index.sqlite を配置してください。"
            "手順は apps/demo-api/README.md を参照してください。"
        )


class IndexSchemaMismatchError(Exception):
    """index.sqlite のスキーマバージョンが一致しない"""

    def __init__(self, path: Path, found: str | None):
        self.path = path
        super().__init__(
            f"教材索引のスキーマバージョンが一致しません: {path} "
            f"(found={found!r}, expected={SCHEMA_VERSION!r})\n"
            "索引を build_index.py で作り直してください。"
        )


class IndexEmbeddingModelMismatchError(Exception):
    """index.sqlite を作った埋め込みモデルが、検索に使う埋め込みモデルと一致しない"""

    def __init__(self, found: EmbeddingModel | None, expected: EmbeddingModel):
        self.found = found
        self.expected = expected
        found_text = f"{found.name}（{found.dimensions} 次元）" if found else "記録なし"
        super().__init__(
            "教材索引の埋め込みモデルが、検索に使う埋め込みモデルと一致しません。\n"
            f"  索引を作ったモデル: {found_text}\n"
            f"  検索に使うモデル:   {expected.name}（{expected.dimensions} 次元）\n"
            "索引を作った埋め込みの提供元を EMBEDDING_PROVIDER に指定して起動するか"
            "（書かなければ LLM_PROVIDER と同じ）、いまの設定で build_index.py を実行して索引を作り直してください。"
            "教材ファイルがなければ、reembed_index.py で既存の索引から作り直せます。"
            "手順は apps/demo-api/README.md を参照してください。"
        )


class IndexConnection:
    """複数のスレッドで共有できる、読み取り専用の index.sqlite への接続。

    1 本の sqlite3 の接続で読み取りが重なると、例外になるか、別の読み取りの行が混ざる。
    行を取り出し終えるまでが 1 つの読み取りなので、カーソルも元の接続も外に出さない。
    """

    def __init__(self, path: Path):
        self._conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = Lock()

    def execute(self, sql: str, params: Sequence[str | int] = ()) -> list[sqlite3.Row]:
        """SQL を実行し、すべての行を返す。ほかの読み取りの途中なら、終わるまで待つ"""
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def execute_one(self, sql: str, params: Sequence[str | int] = ()) -> sqlite3.Row | None:
        """SQL を実行し、最初の行を返す。行が無ければ None"""
        return next(iter(self.execute(sql, params)), None)

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def create_index_schema(conn: sqlite3.Connection, *, embedding_model: EmbeddingModel) -> None:
    """索引スキーマを作成し、メタ情報を記録する（ビルド時に使用）"""
    conn.executescript(_SCHEMA_DDL)
    meta = {
        "schema_version": SCHEMA_VERSION,
        "embedding_model": embedding_model.name,
        "embedding_dimensions": str(embedding_model.dimensions),
    }
    for key, value in meta.items():
        conn.execute(
            "INSERT INTO index_meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )


def connect_index(path: Path) -> IndexConnection:
    """index.sqlite に読み取り専用で接続する。

    Raises:
        IndexNotFoundError: ファイルが存在しない
        IndexSchemaMismatchError: スキーマバージョンが一致しない
    """
    if not path.exists():
        raise IndexNotFoundError(path)
    conn = IndexConnection(path)

    try:
        found = get_index_meta(conn, "schema_version")
    except sqlite3.DatabaseError:
        conn.close()
        raise IndexSchemaMismatchError(path, None) from None
    if found != SCHEMA_VERSION:
        conn.close()
        raise IndexSchemaMismatchError(path, found)
    return conn


def get_index_meta(conn: IndexConnection | sqlite3.Connection, key: str) -> str | None:
    """index_meta から値を取得する"""
    row = next(iter(conn.execute("SELECT value FROM index_meta WHERE key = ?", (key,))), None)
    return row["value"] if row else None


def ensure_index_embedding_model(
    conn: IndexConnection | sqlite3.Connection, expected: EmbeddingModel
) -> None:
    """索引が、検索に使う埋め込みモデルで作られていることを確かめる。

    モデルが違うと検索は失敗せずに的外れな結果を返し、次元数が違うと質問のたびに検索が
    失敗する。どちらも原因が見えにくいため、起動時に止める。

    Raises:
        IndexEmbeddingModelMismatchError: 索引のモデル名か次元数が expected と違う
    """
    name = get_index_meta(conn, "embedding_model")
    dimensions = get_index_meta(conn, "embedding_dimensions")
    found = (
        EmbeddingModel(name=name, dimensions=int(dimensions))
        if name is not None and dimensions is not None
        else None
    )
    if found != expected:
        raise IndexEmbeddingModelMismatchError(found, expected)
