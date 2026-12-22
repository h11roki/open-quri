"""評価のコマンド。使い方は evaluation/README.md"""

import argparse
import asyncio
import hashlib
import sqlite3
import subprocess
import sys
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

from pydantic import ValidationError

from evaluation.cases import CasesError, EvalCase, find_citable_evidence, load_cases
from evaluation.comparison import ComparisonError, compare_runs
from evaluation.measurement import (
    RequestCounter,
    RequestCountingLlmProvider,
    measure_chat,
    measure_retrieval,
)
from evaluation.metrics import DIRECT_SEARCH_TOP_K, score_run
from evaluation.report import format_comparison_table, format_run_table
from evaluation.run_store import (
    CaseResult,
    RunManifest,
    RunStoreError,
    append_result,
    create_run,
    load_run,
)
from src.config import AgentSettings
from src.infrastructure.index_db import (
    IndexEmbeddingModelMismatchError,
    IndexNotFoundError,
    IndexSchemaMismatchError,
    connect_index,
    ensure_index_embedding_model,
)
from src.infrastructure.llm_provider import LlmProvider, create_llm_provider
from src.infrastructure.retrieval.sqlite_retriever import (
    SqliteKeywordRetriever,
    SqliteVectorRetriever,
)
from src.main import create_app, validate_settings

_RUNS_DIR = Path("data/eval/runs")


def main(
    argv: list[str] | None = None,
    *,
    settings: AgentSettings | None = None,
    llm_provider: LlmProvider | None = None,
) -> int:
    """
    Args:
        settings: テスト用の設定。None なら環境変数と .env から読む
        llm_provider: テスト用の LlmProvider。None なら設定から作る
    """
    parser = argparse.ArgumentParser(prog="python -m evaluation", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="評価セットを 1 周測って保存し、表を出す")
    run_parser.add_argument("--cases", type=Path, required=True, help="評価セット（JSONL）")
    run_parser.add_argument(
        "--output-dir",
        type=Path,
        help=f"結果を置く新しいディレクトリ（既定: {_RUNS_DIR}/<日時>）",
    )
    compare_parser = commands.add_parser("compare", help="保存した実行を前後で比べ、差の表を出す")
    for side, description in (("before", "変更前"), ("after", "変更後")):
        compare_parser.add_argument(
            f"--{side}",
            type=Path,
            nargs="+",
            required=True,
            metavar="RUN_DIR",
            help=f"{description}の実行のディレクトリ（同じ設定で測ったもの）",
        )
    args = parser.parse_args(argv)
    if args.command == "compare":
        return _compare(args.before, args.after)

    try:
        settings = settings or AgentSettings()
        validate_settings(settings)
        llm_provider = llm_provider or create_llm_provider(settings)
    except (RuntimeError, ValidationError) as e:
        print(f"エラー: {e}", file=sys.stderr)
        return 1

    try:
        return _run(
            args.cases,
            args.output_dir or _RUNS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}",
            settings=settings,
            llm_provider=llm_provider,
        )
    except (
        CasesError,
        RunStoreError,
        IndexNotFoundError,
        IndexSchemaMismatchError,
        IndexEmbeddingModelMismatchError,
    ) as e:
        print(f"エラー: {e}", file=sys.stderr)
        return 1


def _run(
    cases_path: Path, run_dir: Path, *, settings: AgentSettings, llm_provider: LlmProvider
) -> int:
    cases = load_cases(cases_path)
    index_path = Path(settings.index_db_path)
    uncommitted_changes = bool(_git("status", "--porcelain"))
    if uncommitted_changes:
        print(
            "注意: 未コミットの変更があります。この実行は、ほかの回と並べて compare に渡せません",
            file=sys.stderr,
        )
    index_conn = connect_index(index_path)
    try:
        embedding_model = llm_provider.create_embedder().model
        ensure_index_embedding_model(index_conn, embedding_model)
        create_run(
            run_dir,
            RunManifest(
                started_at=datetime.now().astimezone(),
                git_commit=_git("rev-parse", "HEAD"),
                uncommitted_changes=uncommitted_changes,
                llm_provider=settings.llm_provider,
                model_name=settings.answer_agent_model_name,
                embedding_model=f"{embedding_model.name}({embedding_model.dimensions})",
                index_sha256=_sha256(index_path),
                cases_sha256=_sha256(cases_path),
                citable_evidence=find_citable_evidence(cases, index_conn),
            ),
            cases,
        )
        asyncio.run(
            _measure_cases(
                cases,
                run_dir,
                settings=settings,
                llm_provider=llm_provider,
                index_conn=index_conn,
            )
        )
    finally:
        index_conn.close()

    run = load_run(run_dir)
    score = score_run(run)
    print(format_run_table(run, score))
    print(f"\n保存先: {run_dir}")
    return 1 if score.failed_question_count or score.failed_search_count else 0


def _compare(before_dirs: list[Path], after_dirs: list[Path]) -> int:
    try:
        comparison = compare_runs(
            before=[load_run(run_dir) for run_dir in before_dirs],
            after=[load_run(run_dir) for run_dir in after_dirs],
        )
    except (CasesError, RunStoreError, ComparisonError) as e:
        print(f"エラー: {e}", file=sys.stderr)
        return 1
    print(format_comparison_table(comparison))
    sides = (comparison.before, comparison.after)
    return 1 if any(side.failed_question_count or side.failed_search_count for side in sides) else 0


async def _measure_cases(
    cases: tuple[EvalCase, ...],
    run_dir: Path,
    *,
    settings: AgentSettings,
    llm_provider: LlmProvider,
    index_conn: sqlite3.Connection,
) -> None:
    """1 件ずつ順に測る。並べて送ると、互いの待ち時間が測定に混ざる"""
    counter = RequestCounter()
    trace_file = run_dir / "traces.jsonl"
    run_settings = settings.model_copy(
        update={
            "chat_db_path": str(run_dir / "chat.sqlite"),
            "quri_trace": True,
            "quri_trace_file": str(trace_file),
        }
    )
    retrievers = {
        "keyword": SqliteKeywordRetriever(index_conn, top_k=DIRECT_SEARCH_TOP_K),
        "vector": SqliteVectorRetriever(
            index_conn, llm_provider.create_embedder(), top_k=DIRECT_SEARCH_TOP_K
        ),
    }
    with (run_dir / "trace.log").open("w", encoding="utf-8") as trace_log:
        # create_app が作る TraceLog は、そのときの標準出力に質問ごとのトレースを書き続ける
        with redirect_stdout(trace_log):
            app = create_app(
                run_settings,
                index_conn=index_conn,
                llm_provider=RequestCountingLlmProvider(llm_provider, counter),
            )
        try:
            for position, case in enumerate(cases, start=1):
                chat = await measure_chat(
                    case,
                    use_case=app.state.chat_use_case,
                    counter=counter,
                    trace_file=trace_file,
                )
                append_result(
                    run_dir,
                    CaseResult(
                        case_id=case.id,
                        chat=chat,
                        direct_searches=await measure_retrieval(case, retrievers),
                    ),
                )
                print(f"{position}/{len(cases)} {case.id}: {chat.type}", file=sys.stderr)
        finally:
            app.state.chat_conn.close()


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=Path(__file__).parent, capture_output=True, text=True, check=True
    ).stdout.strip()


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
