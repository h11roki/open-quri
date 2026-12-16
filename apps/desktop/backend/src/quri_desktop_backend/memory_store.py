"""生成済みファイルを初回保存する。既存メモリの更新は別の実装で扱う。"""

import os
import re
import tempfile
from pathlib import Path

from quri_desktop_backend.confined_path import resolve_within


def save_memory(destination: Path, files: dict[str, str], *, base: Path) -> None:
    """全ファイルの書き込み完了後に、同じファイルシステム内でまとめて公開する。

    destinationは利用者のCLI指定または既定の~/.quri/で、base配下に限定する。
    モデルから来るのはfilesの相対名と本文だけで、相対名は下記の許可形式に限定する。
    """
    destination = resolve_within(destination, base)
    if destination.exists():
        raise FileExistsError(
            "保存先が存在します。初回生成は新しいディレクトリを指定してください。"
        )
    if any(not re.fullmatch(r"memory\.md|details/[a-z0-9]+(?:-[a-z0-9]+)*\.md", n) for n in files):
        raise ValueError("メモリの保存パスが不正です。")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".memory-") as temporary:
        staged = Path(temporary) / "memory"
        staged.mkdir(mode=0o700)
        for name, text in files.items():
            path = staged / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            path.chmod(0o600)
        os.rename(staged, destination)
