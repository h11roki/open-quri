"""教材索引（index.sqlite）のビルド処理

manifest.json で記述された教材ディレクトリから index.sqlite を生成する。
対象はテキスト教材（.txt / .md）のみ。PDF / ipynb の索引化は
VLM OCR に依存するため未対応。

ブロック化は matsuolab/quri の pipeline の TextProcessor（句点分割 + トークングルーピング、
chunk_size=512 / o200k_base）、チャンク化は chunk_text（max_tokens=150 /
overlap=20 / cl100k_base）の仕様に合わせている。

ID は manifest の構造から決定論的に導出する（uuid5）。同じ教材からは
常に同じ索引が生成され、再ビルドで ID が変わらない。
"""

import json
import sqlite3
import uuid
from dataclasses import dataclass
from pathlib import Path

import tiktoken

from src.infrastructure.chunking import chunk_text
from src.infrastructure.embeddings import Embedder
from src.infrastructure.index_db import create_index_schema
from src.infrastructure.retrieval.sqlite_retriever import embedding_to_blob

_UUID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "open-quri/index")
_TEXT_SUFFIXES = {".txt", ".md"}
_BLOCK_CHUNK_SIZE = 512
_BLOCK_ENCODING = "o200k_base"
_EMBED_BATCH_SIZE = 100


class ManifestError(Exception):
    """manifest.json が不正"""


@dataclass(frozen=True)
class MaterialSpec:
    course_slug: str
    course_title: str
    course_position: int
    lecture_slug: str
    lecture_title: str
    lecture_position: int
    title: str
    file_name: str
    visible: bool
    position: int
    # ノートブック教材に紐づく Google ドライブのファイル ID（manifest に任意指定。Colab 連携用）
    google_drive_file_id: str | None = None


def material_uuid(course_slug: str, lecture_slug: str, file_name: str) -> uuid.UUID:
    """教材 ID を manifest 構造から決定論的に導出する"""
    return uuid.uuid5(_UUID_NAMESPACE, f"material:{course_slug}/{lecture_slug}/{file_name}")


def block_uuid(material_id: uuid.UUID, block_number: int) -> uuid.UUID:
    """ブロック ID を教材 ID とブロック番号から決定論的に導出する"""
    return uuid.uuid5(_UUID_NAMESPACE, f"block:{material_id}:{block_number}")


def load_manifest(materials_dir: Path) -> list[MaterialSpec]:
    """manifest.json を読み込んで教材リストに変換する

    Raises:
        ManifestError: manifest.json が存在しない・必須キーがない・
            教材ファイルが存在しない・対応していない拡張子
    """
    manifest_path = materials_dir / "manifest.json"
    if not manifest_path.exists():
        raise ManifestError(f"manifest.json が見つかりません: {manifest_path}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ManifestError(f"manifest.json の JSON が不正です: {e}") from e

    specs: list[MaterialSpec] = []
    try:
        for course_pos, course in enumerate(manifest["courses"]):
            for lecture_pos, lecture in enumerate(course["lectures"]):
                for material_pos, material in enumerate(lecture["materials"]):
                    file_name = material["file"]
                    specs.append(
                        MaterialSpec(
                            course_slug=course["slug"],
                            course_title=course["title"],
                            course_position=course_pos,
                            lecture_slug=lecture["slug"],
                            lecture_title=lecture["title"],
                            lecture_position=lecture_pos,
                            title=material["title"],
                            file_name=file_name,
                            visible=bool(material.get("visible", True)),
                            position=material_pos,
                            google_drive_file_id=material.get("google_drive_file_id"),
                        )
                    )
    except (KeyError, TypeError) as e:
        raise ManifestError(f"manifest.json に必須キーがありません: {e}") from e

    for spec in specs:
        file_path = materials_dir / spec.file_name
        if not file_path.exists():
            raise ManifestError(f"教材ファイルが見つかりません: {file_path}")
        if file_path.suffix.lower() not in _TEXT_SUFFIXES:
            raise ManifestError(
                f"対応していない教材形式です: {spec.file_name} "
                f"（対応形式: {', '.join(sorted(_TEXT_SUFFIXES))}。"
                "PDF / ipynb の索引化は未対応）"
            )
    return specs


def split_text_into_blocks(text: str) -> list[str]:
    """テキストを検索ブロックに分割する

    matsuolab/quri の pipeline TextProcessor の仕様: 句点（。）で文を分割し、
    トークン数（o200k_base、512）でグルーピングする。
    """
    enc = tiktoken.get_encoding(_BLOCK_ENCODING)
    text = text.replace("\xa0", " ").replace("\n", " ")

    sentences = text.split("。")
    groups: list[str] = []
    current: list[str] = []
    current_tokens = 0

    for sentence in sentences:
        if not sentence.strip():
            continue
        token_count = len(enc.encode(sentence, disallowed_special=()))
        if current_tokens + token_count > _BLOCK_CHUNK_SIZE and current:
            groups.append("。".join(current) + "。")
            current = [sentence]
            current_tokens = token_count
        else:
            current.append(sentence)
            current_tokens += token_count

    if current:
        groups.append("。".join(current) + "。")
    return groups


async def build_index(
    materials_dir: Path,
    output_path: Path,
    embedder: Embedder,
) -> dict[str, int]:
    """教材ディレクトリから index.sqlite を生成する

    Args:
        materials_dir: manifest.json と教材ファイルを含むディレクトリ
        output_path: 生成する index.sqlite のパス（既存の場合は作り直す）
        embedder: チャンク埋め込みの生成に使う Embedder。その埋め込みモデルを index_meta に記録する

    Returns:
        生成件数のサマリ（materials / blocks / chunks）
    """
    specs = load_manifest(materials_dir)

    if output_path.exists():
        output_path.unlink()
    conn = sqlite3.connect(output_path)
    try:
        create_index_schema(conn, embedding_model=embedder.model)

        seen_courses: set[str] = set()
        seen_lectures: set[tuple[str, str]] = set()
        block_count = 0
        chunk_count = 0

        for spec in specs:
            if spec.course_slug not in seen_courses:
                conn.execute(
                    "INSERT INTO courses (slug, title, position) VALUES (?, ?, ?)",
                    (spec.course_slug, spec.course_title, spec.course_position),
                )
                seen_courses.add(spec.course_slug)
            lecture_key = (spec.course_slug, spec.lecture_slug)
            if lecture_key not in seen_lectures:
                conn.execute(
                    "INSERT INTO lectures (course_slug, slug, title, position) VALUES (?, ?, ?, ?)",
                    (
                        spec.course_slug,
                        spec.lecture_slug,
                        spec.lecture_title,
                        spec.lecture_position,
                    ),
                )
                seen_lectures.add(lecture_key)

            material_id = material_uuid(spec.course_slug, spec.lecture_slug, spec.file_name)
            conn.execute(
                "INSERT INTO materials "
                "(id, course_slug, lecture_slug, title, file_name, visible, position, "
                "google_drive_file_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    str(material_id),
                    spec.course_slug,
                    spec.lecture_slug,
                    spec.title,
                    spec.file_name,
                    1 if spec.visible else 0,
                    spec.position,
                    spec.google_drive_file_id,
                ),
            )

            text = (materials_dir / spec.file_name).read_text(encoding="utf-8")
            blocks = split_text_into_blocks(text)

            pending_chunks: list[tuple[str, int, str]] = []  # (block_id, chunk_idx, chunk_text)
            for block_number, content in enumerate(blocks, start=1):
                block_id = block_uuid(material_id, block_number)
                conn.execute(
                    "INSERT INTO blocks (id, material_id, block_number, content, page_number) "
                    "VALUES (?, ?, ?, ?, NULL)",
                    (str(block_id), str(material_id), block_number, content),
                )
                block_count += 1
                for chunk in chunk_text(content):
                    pending_chunks.append((str(block_id), chunk.chunk_idx, chunk.chunk_text))

            for batch_start in range(0, len(pending_chunks), _EMBED_BATCH_SIZE):
                batch = pending_chunks[batch_start : batch_start + _EMBED_BATCH_SIZE]
                embeddings = await embedder.embed_batch(
                    [chunk_text_ for _, _, chunk_text_ in batch]
                )
                for (block_id, chunk_idx, chunk_text_), embedding in zip(
                    batch, embeddings, strict=True
                ):
                    conn.execute(
                        "INSERT INTO chunks (block_id, chunk_idx, chunk_text, embedding) "
                        "VALUES (?, ?, ?, ?)",
                        (block_id, chunk_idx, chunk_text_, embedding_to_blob(embedding)),
                    )
                    chunk_count += 1

        conn.commit()
        return {"materials": len(specs), "blocks": block_count, "chunks": chunk_count}
    finally:
        conn.close()
