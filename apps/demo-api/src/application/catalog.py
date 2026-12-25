"""CatalogService / ScopeResolver Protocol — カタログサービスの抽象インターフェース"""

from typing import Protocol
from uuid import UUID

from py_models import (
    CourseDetail,
    CourseWithLectures,
    LectureDetail,
    LectureListItem,
    MaterialDetail,
    MaterialListItem,
)
from quri_chat_core.domain.value_objects.resolved_scope import ResolvedScope
from quri_chat_core.domain.value_objects.scope import Scope


class ScopeResolver(Protocol):
    """スコープ解決 Protocol

    course/lecture slug を人間が読める名前に解決する。
    ChatUseCase がスコープ検証と title 解決に使用する。
    """

    async def resolve_scope(self, scope: Scope | None) -> ResolvedScope | None:
        """スコープを解決する

        Raises:
            ScopeResolutionError: course/lecture が存在しない
        """
        ...


class CatalogService(Protocol):
    """カタログ読み取り Protocol

    index.sqlite のコース・講義・教材情報を返す。
    プレゼンテーション層がカタログ系エンドポイントで使用する。
    """

    async def get_courses(self) -> list[CourseWithLectures]: ...

    async def get_course(self, slug: str) -> CourseDetail | None: ...

    async def get_lectures(self, course_slug: str) -> list[LectureListItem] | None:
        """講義一覧を返す。course_slug が存在しない場合は None。"""
        ...

    async def get_lecture(self, course_slug: str, lecture_slug: str) -> LectureDetail | None: ...

    async def get_materials_by_course(self, course_slug: str) -> list[MaterialListItem] | None:
        """コースの教材一覧を返す。course_slug が存在しない場合は None。"""
        ...

    async def get_materials_by_lecture(
        self, course_slug: str, lecture_slug: str
    ) -> list[MaterialListItem] | None:
        """講義の教材一覧を返す。course_slug/lecture_slug が存在しない場合は None。"""
        ...

    async def get_material(self, material_id: UUID) -> MaterialDetail | None: ...

    async def is_visible_file(self, file_name: str) -> bool:
        """公開の教材のファイルかどうかを返す"""
        ...

    async def resolve_scope(self, scope: Scope | None) -> ResolvedScope | None: ...
