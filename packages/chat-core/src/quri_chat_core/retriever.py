"""Retriever - 検索コンポーネントの公開境界

外部のコントリビューターが pydantic-ai の内部を知らなくても検索処理を
差し替えられるよう、ライブラリ非依存の `Retriever` Protocol を公開する。
`build_retrieval_tool_factory` が Retriever を pydantic-ai のツールファクトリ
（`RetrievalToolFactory`）に変換する。

ツールがモデルへ返す文字列の形式・空結果/エラー時のメッセージは、
matsuolab/quri の検索ツール（keyword_search / vector_search）と同一に保つ。
"""

import logging
from typing import Literal, Protocol

from pydantic_ai import RunContext

from quri_chat_core.domain.retrieval import RetrievedBlock
from quri_chat_core.domain.value_objects.resolved_scope import ResolvedScope
from quri_chat_core.infrastructure.agent_run_state import (
    AgentRunState,
    RetrievalTool,
    RetrievalToolFactory,
)

logger = logging.getLogger(__name__)

# エンジンの _USER_VISIBLE_TOOLS と一致させる。ここにない名前のツールは
# UI にツールイベントが表示されない。
RetrievalToolName = Literal["keyword_search", "vector_search"]

_EMPTY_RESULT_MESSAGE = "（関連する教材が見つかりませんでした）"
_ERROR_MESSAGE = "（教材検索でエラーが発生しました）"


class Retriever(Protocol):
    """教材検索コンポーネントの Protocol

    実装は sqlite / Postgres / 外部検索エンジン等、任意のバックエンドでよい。
    scope ヒット 0 件のとき scope なしで再検索してはならない
    （認可境界を越えた漏洩を防ぐためのポリシー）。
    """

    async def search(
        self,
        query: str,
        course_slug: str | None = None,
        lecture_slug: str | None = None,
    ) -> list[RetrievedBlock]:
        """クエリに関連する教材ブロックを検索する

        Args:
            query: 検索クエリ文字列
            course_slug: コーススコープフィルタ（None でフィルタなし）
            lecture_slug: 講義スコープフィルタ（None でフィルタなし）

        Returns:
            RetrievedBlock のリスト（スコア降順）
        """
        ...


def build_retrieval_tool_factory(
    retriever: Retriever,
    *,
    tool_name: RetrievalToolName,
    description: str,
) -> RetrievalToolFactory:
    """Retriever を pydantic-ai のツールファクトリに変換する

    Args:
        retriever: 検索コンポーネント
        tool_name: モデルに公開するツール名（UI のツールイベント名にもなる）
        description: モデルに公開するツール説明（docstring 形式。
            `Args:` セクションで query パラメータの説明を書ける）

    Returns:
        スコープを受け取り、スコープ固定の検索ツールを返すファクトリ
    """

    def factory(scope: ResolvedScope | None) -> RetrievalTool:
        course_slug = scope.course_slug if scope else None
        lecture_slug = scope.lecture_slug if scope else None

        async def retrieval_tool(ctx: RunContext[AgentRunState], query: str) -> str:
            try:
                blocks = await retriever.search(
                    query, course_slug=course_slug, lecture_slug=lecture_slug
                )
                if not blocks:
                    return _EMPTY_RESULT_MESSAGE
                refs = ctx.deps.add_returned_blocks(ctx.tool_call_id or "", blocks)
                return "\n\n".join(
                    f"[source:{ref}]\n[{b.title}]\n{b.content}"
                    for ref, b in zip(refs, blocks, strict=True)
                )
            except Exception:
                logger.exception("%s 例外", tool_name)
                return _ERROR_MESSAGE

        retrieval_tool.__name__ = tool_name
        retrieval_tool.__qualname__ = tool_name
        retrieval_tool.__doc__ = description
        return retrieval_tool

    return factory
