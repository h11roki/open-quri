"""教材索引（index.sqlite）ビルド CLI

使い方（apps/demo-api から）:

    EMBEDDING_PROVIDER=openai OPENAI_API_KEY=sk-... uv run python scripts/build_index.py \\
        --materials-dir data/materials --output data/index.sqlite

    # Gemini の埋め込み（gemini-embedding-001）で作る場合
    EMBEDDING_PROVIDER=gemini GEMINI_API_KEY=... uv run python scripts/build_index.py \\
        --materials-dir data/materials --output data/index.sqlite

    # Bedrock の埋め込み（Titan Text Embeddings V2）で作る場合
    EMBEDDING_PROVIDER=bedrock AWS_PROFILE=... uv run python scripts/build_index.py \\
        --materials-dir data/materials --output data/index.sqlite

埋め込みの提供元は EMBEDDING_PROVIDER（無ければ LLM_PROVIDER）で決まる。認証の設定と合わせて、
サーバと同じく環境変数か .env から読む。索引には使った埋め込みモデルが記録され、サーバは起動時に、
検索に使う埋め込みモデルと同じかを確かめる。
教材ディレクトリの形式は apps/demo-api/README.md を参照。
"""

import argparse
import asyncio
import sys
from pathlib import Path

# scripts/ から直接実行できるよう、apps/demo-api をパスに追加する
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import AgentSettings  # noqa: E402
from src.infrastructure.index_builder import ManifestError, build_index  # noqa: E402
from src.infrastructure.llm_provider import create_embedder  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="教材ディレクトリから index.sqlite を生成する")
    parser.add_argument(
        "--materials-dir",
        type=Path,
        required=True,
        help="manifest.json と教材ファイル（.txt / .md）を含むディレクトリ",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="生成する index.sqlite のパス",
    )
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
        summary = asyncio.run(build_index(args.materials_dir, args.output, embedder))
    except ManifestError as e:
        print(f"エラー: {e}", file=sys.stderr)
        return 1

    print(
        f"索引を生成しました: {args.output}\n"
        f"  埋め込み:  {embedder.model.name}（{embedder.model.dimensions} 次元）\n"
        f"  materials: {summary['materials']}\n"
        f"  blocks:    {summary['blocks']}\n"
        f"  chunks:    {summary['chunks']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
