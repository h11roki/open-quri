"""CatalogQueryService - index.sqlite からカタログ情報を読み取るサービス"""

import asyncio
import sqlite3
from datetime import UTC, datetime
from os.path import normpath
from uuid import UUID

from py_models import (
    CourseDetail,
    CourseWithLectures,
    LectureDetail,
    LectureListItem,
    MaterialDetail,
    MaterialListItem,
)
from py_models.generated.models import DocumentType, FileType, IndexingStatus
from quri_chat_core.domain.errors import ScopeResolutionError
from quri_chat_core.domain.value_objects.resolved_scope import ResolvedScope
from quri_chat_core.domain.value_objects.scope import CourseScope, LectureScope, Scope

from src.infrastructure.index_db import IndexConnection

# 教材の改訂日時プレースホルダー（index.sqlite は改訂日を持たない）
_FIXED_REVISED_AT = datetime(2024, 1, 1, tzinfo=UTC)

_EXT_TO_FILE_TYPE: dict[str, FileType] = {
    ".pdf": FileType.pdf,
    ".ipynb": FileType.ipynb,
    ".txt": FileType.txt,
}


def _file_type_from_name(file_name: str) -> FileType | None:
    """ファイル名から FileType を導出する"""
    for ext, ft in _EXT_TO_FILE_TYPE.items():
        if file_name.lower().endswith(ext):
            return ft
    return None


class CatalogQueryService:
    """index.sqlite からカタログ情報（コース・講義・教材）を読み取るサービス。

    app/catalog.py の CatalogService / ScopeResolver Protocol を実装する。
    すべての公開メソッドは asyncio.to_thread 経由で同期 SQLite を呼び出す。
    """

    def __init__(self, conn: IndexConnection, *, public_base_url: str):
        self._conn = conn
        self._public_base_url = public_base_url.rstrip("/")

    def _content_url(self, file_name: str) -> str:
        """教材の静的コンテンツ URL を生成する"""
        return f"{self._public_base_url}/static/materials/{file_name}"

    # ──────────────────────────────────────────────────────
    # Public async API
    # ──────────────────────────────────────────────────────

    async def get_courses(self) -> list[CourseWithLectures]:
        return await asyncio.to_thread(self._get_courses_sync)

    async def get_course(self, slug: str) -> CourseDetail | None:
        return await asyncio.to_thread(self._get_course_sync, slug)

    async def get_lectures(self, course_slug: str) -> list[LectureListItem] | None:
        """講義一覧を返す。course_slug が存在しない場合は None。"""
        return await asyncio.to_thread(self._get_lectures_sync, course_slug)

    async def get_lecture(self, course_slug: str, lecture_slug: str) -> LectureDetail | None:
        return await asyncio.to_thread(self._get_lecture_sync, course_slug, lecture_slug)

    async def get_materials_by_course(self, course_slug: str) -> list[MaterialListItem] | None:
        """コースの教材一覧を返す。course_slug が存在しない場合は None。"""
        return await asyncio.to_thread(self._get_materials_by_course_sync, course_slug)

    async def get_materials_by_lecture(
        self, course_slug: str, lecture_slug: str
    ) -> list[MaterialListItem] | None:
        return await asyncio.to_thread(
            self._get_materials_by_lecture_sync, course_slug, lecture_slug
        )

    async def get_material(self, material_id: UUID) -> MaterialDetail | None:
        return await asyncio.to_thread(self._get_material_sync, material_id)

    async def is_visible_file(self, file_name: str) -> bool:
        rows = await asyncio.to_thread(
            self._conn.execute, "SELECT file_name FROM materials WHERE visible = 1"
        )
        requested = normpath(file_name)
        return any(normpath(row["file_name"]) == requested for row in rows)

    async def resolve_scope(self, scope: Scope | None) -> ResolvedScope | None:
        """スコープ slug を人間が読める名前に解決する。

        Raises:
            ScopeResolutionError: course/lecture が存在しない
        """
        if scope is None:
            return None
        return await asyncio.to_thread(self._resolve_scope_sync, scope)

    # ──────────────────────────────────────────────────────
    # Sync implementation
    # ──────────────────────────────────────────────────────

    def _get_courses_sync(self) -> list[CourseWithLectures]:
        courses = self._conn.execute("SELECT slug, title FROM courses ORDER BY position ASC")
        result: list[CourseWithLectures] = []
        for c in courses:
            lectures = self._conn.execute(
                "SELECT slug, title FROM lectures WHERE course_slug = ? ORDER BY position ASC",
                (c["slug"],),
            )
            result.append(
                CourseWithLectures(
                    slug=c["slug"],
                    title=c["title"],
                    start_date=None,
                    lectures=[
                        LectureListItem(slug=lec["slug"], title=lec["title"], scheduled_at=None)
                        for lec in lectures
                    ],
                )
            )
        return result

    def _get_course_sync(self, slug: str) -> CourseDetail | None:
        row = self._conn.execute_one("SELECT slug, title FROM courses WHERE slug = ?", (slug,))
        if row is None:
            return None
        return CourseDetail(
            slug=row["slug"],
            title=row["title"],
            start_date=None,
            # リファレンス実装の agent は講師への質問機能を持たないため常に無効。
            instructor_question_enabled=False,
            # リファレンス実装はクイズ出題機能を持たない（quiz API は 422 スタブ）ため常に無効。
            quiz_disabled=True,
        )

    def _get_lectures_sync(self, course_slug: str) -> list[LectureListItem] | None:
        # コースが存在するか確認
        if not self._conn.execute_one("SELECT 1 FROM courses WHERE slug = ?", (course_slug,)):
            return None
        rows = self._conn.execute(
            "SELECT slug, title FROM lectures WHERE course_slug = ? ORDER BY position ASC",
            (course_slug,),
        )
        return [LectureListItem(slug=r["slug"], title=r["title"], scheduled_at=None) for r in rows]

    def _get_lecture_sync(self, course_slug: str, lecture_slug: str) -> LectureDetail | None:
        row = self._conn.execute_one(
            "SELECT slug, title FROM lectures WHERE course_slug = ? AND slug = ?",
            (course_slug, lecture_slug),
        )
        if row is None:
            return None
        return LectureDetail(
            slug=row["slug"],
            title=row["title"],
            scheduled_at=None,
            topics=[],  # type: ignore[arg-type]  # index.sqlite にトピック情報なし
            is_quiz_available=False,
        )

    def _material_list_item_from_row(
        self, row: sqlite3.Row, course_title: str | None, lecture_title: str | None
    ) -> MaterialListItem:
        file_type = _file_type_from_name(row["file_name"])
        return MaterialListItem(
            id=UUID(row["id"]),
            title=row["title"],
            document_type=DocumentType.file,
            indexing_status=IndexingStatus.indexed,
            revised_at=_FIXED_REVISED_AT,
            visible=bool(row["visible"]),
            downloadable=False,
            revision_date_display_enabled=False,
            display_order=row["position"],
            course_title=course_title,
            external_url=None,
            file_type=file_type,
            google_drive_file_id=row["google_drive_file_id"],
            lecture_title=lecture_title,
        )

    def _get_materials_by_course_sync(self, course_slug: str) -> list[MaterialListItem] | None:
        if not self._conn.execute_one("SELECT 1 FROM courses WHERE slug = ?", (course_slug,)):
            return None
        course_row = self._conn.execute_one(
            "SELECT title FROM courses WHERE slug = ?", (course_slug,)
        )
        course_title = course_row["title"] if course_row else None
        rows = self._conn.execute(
            """
            SELECT m.id, m.title, m.file_name, m.visible, m.position,
                   m.google_drive_file_id,
                   l.title AS lecture_title
            FROM materials m
            JOIN lectures l ON l.course_slug = m.course_slug AND l.slug = m.lecture_slug
            WHERE m.course_slug = ? AND m.visible = 1
            ORDER BY m.position ASC
            """,
            (course_slug,),
        )
        return [
            self._material_list_item_from_row(r, course_title, r["lecture_title"]) for r in rows
        ]

    def _get_materials_by_lecture_sync(
        self, course_slug: str, lecture_slug: str
    ) -> list[MaterialListItem] | None:
        lec_row = self._conn.execute_one(
            "SELECT title FROM lectures WHERE course_slug = ? AND slug = ?",
            (course_slug, lecture_slug),
        )
        if lec_row is None:
            return None
        course_row = self._conn.execute_one(
            "SELECT title FROM courses WHERE slug = ?", (course_slug,)
        )
        course_title = course_row["title"] if course_row else None
        rows = self._conn.execute(
            """
            SELECT id, title, file_name, visible, position, google_drive_file_id
            FROM materials
            WHERE course_slug = ? AND lecture_slug = ? AND visible = 1
            ORDER BY position ASC
            """,
            (course_slug, lecture_slug),
        )
        return [self._material_list_item_from_row(r, course_title, lec_row["title"]) for r in rows]

    def _get_material_sync(self, material_id: UUID) -> MaterialDetail | None:
        row = self._conn.execute_one(
            """
            SELECT m.id, m.title, m.file_name, m.visible, m.position,
                   m.course_slug, m.lecture_slug, m.google_drive_file_id
            FROM materials m
            WHERE m.id = ? AND m.visible = 1
            """,
            (str(material_id),),
        )
        if row is None:
            return None
        content_url = self._content_url(row["file_name"])
        return MaterialDetail(
            id=UUID(row["id"]),
            title=row["title"],
            document_type=DocumentType.file,
            indexing_status=IndexingStatus.indexed,
            revised_at=_FIXED_REVISED_AT,
            visible=bool(row["visible"]),
            downloadable=False,
            revision_date_display_enabled=False,
            display_order=row["position"],
            source_uri=None,
            file_type=_file_type_from_name(row["file_name"]),
            course_slug=row["course_slug"],
            lecture_slug=row["lecture_slug"],
            content_url=content_url,  # type: ignore[arg-type]
            content_url_expires_in=None,
            google_drive_file_id=row["google_drive_file_id"],
        )

    def _resolve_scope_sync(self, scope: Scope) -> ResolvedScope:
        """同期スコープ解決"""
        course_row = self._conn.execute_one(
            "SELECT title FROM courses WHERE slug = ?", (scope.course_slug,)
        )
        if course_row is None:
            raise ScopeResolutionError("コース", scope.course_slug)

        if isinstance(scope, CourseScope):
            return ResolvedScope(
                course_slug=scope.course_slug,
                course_name=course_row["title"],
            )

        # LectureScope
        lec_scope: LectureScope = scope  # type: ignore[assignment]
        lec_row = self._conn.execute_one(
            "SELECT title FROM lectures WHERE course_slug = ? AND slug = ?",
            (lec_scope.course_slug, lec_scope.lecture_slug),
        )
        if lec_row is None:
            raise ScopeResolutionError("講義", lec_scope.lecture_slug)

        return ResolvedScope(
            course_slug=lec_scope.course_slug,
            course_name=course_row["title"],
            lecture_slug=lec_scope.lecture_slug,
            lecture_name=lec_row["title"],
        )
