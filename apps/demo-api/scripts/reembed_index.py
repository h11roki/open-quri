"""既存の教材索引から、埋め込みだけを作り直した索引を作る CLI

使い方（apps/demo-api から）:

    uv run python scripts/reembed_index.py \\
        --source data/index.sqlite --output data/index-new.sqlite

教材ファイルは要らない。埋め込みの提供元は EMBEDDING_PROVIDER（無ければ LLM_PROVIDER）で決まる。
認証の設定と合わせて、サーバと同じく環境変数か .env から読む。
元の索引は読むだけで変えない。途中で止まったら、同じコマンドで続きから始まる。
"""

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import AgentSettings
from src.infrastructure.index_db import (
    IndexNotFoundError,
    IndexSchemaMismatchError,
)
from src.infrastructure.index_reembedder import ReembedError, reembed_index
from src.infrastructure.llm_provider import create_embedder


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="既存の索引から、埋め込みだけを作り直す")
    parser.add_argument("--source", type=Path, required=True, help="元の index.sqlite のパス")
    parser.add_argument("--output", type=Path, required=True, help="新しく作る索引のパス")
    args = parser.parse_args(argv)

    try:
        embedder = create_embedder(AgentSettings())
    except RuntimeError as e:
        print(
            f"エラー: {e}\nチャンクの埋め込みの生成に、"
            "EMBEDDING_PROVIDER（無ければ LLM_PROVIDER）の認証が必要です。",
            file=sys.stderr,
        )
        return 1

    try:
        chunk_count = asyncio.run(reembed_index(args.source, args.output, embedder))
    except (IndexNotFoundError, IndexSchemaMismatchError, ReembedError) as e:
        print(f"エラー: {e}", file=sys.stderr)
        return 1
    except Exception:
        print("途中で失敗しました。同じコマンドを実行すると続きから始まります。", file=sys.stderr)
        raise

    print(
        f"索引を生成しました: {args.output}\n"
        f"  埋め込み: {embedder.model.name}（{embedder.model.dimensions} 次元）\n"
        f"  chunks:   {chunk_count}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
