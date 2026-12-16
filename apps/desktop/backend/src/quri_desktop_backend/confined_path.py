"""CLI引数のファイルパスを、許可した基準ディレクトリ配下に限定する。"""

import os
from pathlib import Path


def resolve_within(path: Path, base: Path) -> Path:
    """pathの実体がbase配下にあるときだけ、その絶対パスを返す。

    コマンドはエージェントからも実行されうるため、引数のパスをそのまま読み書きしない。
    `..`やシンボリックリンクを解決してから比較し、末尾に区切り文字を付けて
    `home-other`のような名前の前方一致を配下と誤認しないようにする。
    """
    base_dir = os.path.realpath(base)
    resolved = os.path.realpath(path)
    if not resolved.startswith(base_dir.rstrip(os.sep) + os.sep):
        raise ValueError(f"{base_dir}の外のパスは指定できません: {path}")
    return Path(resolved)
