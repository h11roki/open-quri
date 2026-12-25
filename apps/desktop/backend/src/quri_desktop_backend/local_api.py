"""ローカルで処理する API（チャット・スレッド・メッセージ）を、ポートを開かずに処理する

open-quri の demo-api のルーター（learning-app の契約どおりのチャット・スレッド・フィードバック）と
SQLite のスレッド保存をそのまま使い、回答のモデルだけを ChatGPT のプランに差し替える。
Electron のメインプロセスが app:// で受けた要求を標準入出力で渡し、この FastAPI に ASGI で直接流す。

講座・講義の名前（回答の前提として AI に伝える）はクラウドの Quri にあるため、メインプロセスにクラウドへの GET を
頼んで取得する（クラウドのトークンはメインプロセスだけが持つ）。教材検索は、クラウドに検索の API がまだないので使わない。
"""

import os
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIResponsesModel
from pydantic_ai.providers.openai_chatgpt import OpenAIChatGPTProvider
from pydantic_ai.usage import UsageLimits
from quri_chat_core.domain.errors import ScopeResolutionError
from quri_chat_core.domain.value_objects.resolved_scope import ResolvedScope
from quri_chat_core.domain.value_objects.scope import LectureScope, Scope
from quri_chat_core.infrastructure.pydantic_ai_engine import PydanticAIChatEngine

from quri_desktop_backend.artifacts import (
    HTML,
    MARKDOWN,
    SLIDES,
    ArtifactReader,
    ArtifactRepository,
    artifacts_router,
)
from quri_desktop_backend.engine import credential_store, model_name
from quri_desktop_backend.html.tools import HTML_INSTRUCTIONS, VISIBLE_HTML_TOOLS, html_tools
from quri_desktop_backend.markdown.tools import (
    MARKDOWN_INSTRUCTIONS,
    VISIBLE_MARKDOWN_TOOLS,
    markdown_tools,
)
from quri_desktop_backend.slides.tools import (
    SLIDES_INSTRUCTIONS,
    VISIBLE_SLIDE_TOOLS,
    Check,
    slide_tools,
)

# demo-api はパッケージとしてインストールできない（uv の package = false、モジュール名 src）ため、
# 検証ではパスを通して読み込む。配布用のアプリでは同梱した場所を QURI_DESKTOP_DEMO_API_DIR で受け取る
_DEMO_API_DIR = Path(
    os.environ.get("QURI_DESKTOP_DEMO_API_DIR") or Path(__file__).resolve().parents[4] / "demo-api"
)
if str(_DEMO_API_DIR) not in sys.path:
    sys.path.insert(0, str(_DEMO_API_DIR))

from src.application.chat import ChatUseCase
from src.infrastructure.chat_db import init_chat_db
from src.infrastructure.repositories.thread_repository import SqliteThreadRepository
from src.presentation.rest.messages import router as messages_router
from src.presentation.rest.threads import router as threads_router
from src.presentation.streaming.chat import router as chat_router

# メインプロセスにクラウドへの GET を頼む関数。パスを渡すと JSON（見つからなければ None）を返す
CloudGet = Callable[[str], Awaitable[dict[str, Any] | None]]


class CloudScopeResolver:
    """講座・講義の slug を、クラウドの Quri の名前に解決する（demo-api の ScopeResolver）"""

    def __init__(self, cloud_get: CloudGet) -> None:
        self._cloud_get = cloud_get

    async def resolve_scope(self, scope: Scope | None) -> ResolvedScope | None:
        if scope is None:
            return None
        course = await self._cloud_get(f"/v1/courses/{scope.course_slug}")
        if course is None:
            raise ScopeResolutionError("コース", scope.course_slug)
        if not isinstance(scope, LectureScope):
            return ResolvedScope(course_slug=scope.course_slug, course_name=course["title"])
        lecture = await self._cloud_get(
            f"/v1/courses/{scope.course_slug}/lectures/{scope.lecture_slug}"
        )
        if lecture is None:
            raise ScopeResolutionError("講義", scope.lecture_slug)
        return ResolvedScope(
            course_slug=scope.course_slug,
            course_name=course["title"],
            lecture_slug=scope.lecture_slug,
            lecture_name=lecture["title"],
        )


# スライドは 1 回の返事でツールを何度も使い、Web 版の上限（ツール 5 回）では書いてから問題を直す途中で止まる
USAGE_LIMITS = UsageLimits(request_limit=30, tool_calls_limit=24)


def create_chat_engine(
    model: Model,
    *,
    slide_artifact_repo: ArtifactRepository,
    slide_check: Check,
    html_artifact_repo: ArtifactRepository,
    html_check: Check,
    markdown_artifact_repo: ArtifactRepository,
) -> PydanticAIChatEngine:
    return PydanticAIChatEngine(
        model=model,
        usage_limits=USAGE_LIMITS,
        extra_tools=[
            *slide_tools(repo=slide_artifact_repo, check=slide_check),
            *html_tools(repo=html_artifact_repo, check=html_check),
            *markdown_tools(repo=markdown_artifact_repo),
        ],
        visible_tool_names=(*VISIBLE_SLIDE_TOOLS, *VISIBLE_HTML_TOOLS, *VISIBLE_MARKDOWN_TOOLS),
        extra_instructions=f"{SLIDES_INSTRUCTIONS}\n{HTML_INSTRUCTIONS}\n{MARKDOWN_INSTRUCTIONS}",
        # スライドとテキスト教材の図の種類の書き方。Web 版の回答の図と同じものを、使う種類だけ読み込ませる
        figure_kinds_enabled=True,
    )


def create_local_api(
    *, data_dir: Path, cloud_get: CloudGet, slide_check: Check, html_check: Check
) -> FastAPI:
    data_dir.mkdir(parents=True, exist_ok=True)
    thread_repo = SqliteThreadRepository(init_chat_db(data_dir / "chat.sqlite"))
    # 読む API はすべての種類を読み、AI のツールは種類ごとに読み書きする
    artifact_reader = ArtifactReader(data_dir / "artifacts")
    model = OpenAIResponsesModel(
        model_name(), provider=OpenAIChatGPTProvider(credential_source=credential_store())
    )
    engine = create_chat_engine(
        model,
        slide_artifact_repo=artifact_reader.of(SLIDES),
        slide_check=slide_check,
        html_artifact_repo=artifact_reader.of(HTML),
        html_check=html_check,
        markdown_artifact_repo=artifact_reader.of(MARKDOWN),
    )

    app = FastAPI(title="Quri Desktop local API")

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        detail = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors()
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, content={"detail": detail}
        )

    app.state.thread_repo = thread_repo
    app.state.chat_use_case = ChatUseCase(thread_repo, engine, CloudScopeResolver(cloud_get))
    app.include_router(threads_router)
    app.include_router(messages_router)
    app.include_router(chat_router)
    app.state.artifact_reader = artifact_reader
    app.include_router(artifacts_router)
    return app
