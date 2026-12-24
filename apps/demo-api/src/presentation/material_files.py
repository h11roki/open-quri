"""教材ファイルの配信"""

from pathlib import Path
from typing import override

from fastapi import HTTPException, status
from fastapi.staticfiles import StaticFiles
from starlette.responses import Response
from starlette.types import Scope

from src.application.catalog import CatalogService


class MaterialFiles(StaticFiles):
    """教材のディレクトリのうち、公開の教材のファイルだけを配る"""

    def __init__(self, *, directory: Path, catalog: CatalogService):
        super().__init__(directory=directory)
        self._catalog = catalog

    @override
    async def get_response(self, path: str, scope: Scope) -> Response:
        if not await self._catalog.is_visible_file(path):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
        return await super().get_response(path, scope)
