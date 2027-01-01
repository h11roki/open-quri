"""評価のコマンド。使い方は evaluation/README.md"""

import argparse
import asyncio
import hashlib
import sqlite3
import subprocess
import sys
from contextlib import redirect_stdout
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import get_args

from pydantic import ValidationError
from pydantic_ai.models import Model

from evaluation.agreement import AgreementError, load_labels, measure_agreement
from evaluation.cases import CasesError, EvalCase, find_citable_evidence, load_cases
from evaluation.comparison import ComparisonError, compare_runs
from evaluation.gate import decide_gate
from evaluation.gate_check import RECORD_PATH, GateCheckError, answer_fingerprint, check_change
from evaluation.gate_policy import GatePolicy, PolicyError, load_policy
from evaluation.gate_record import (
    FullSetRecord,
    GateError,
    GateRecord,
    GateRecordError,
    save_gate_record,
)
from evaluation.gate_report import format_gate_report
from evaluation.judge import JudgeError, identify_judge, judge_run, read_searched_blocks
from evaluation.lines import LineOutcome, LinesError, check_lines, load_lines, measure_side
from evaluation.measurement import (
    RequestCounter,
    RequestCountingLlmProvider,
    measure_chat,
    measure_retrieval,
)
from evaluation.metrics import DIRECT_SEARCH_TOP_K, score_run
from evaluation.record import (
    AgreementRecord,
    ComparisonRecord,
    RecordError,
    load_agreement_record,
    save_record,
)
from evaluation.regression import record_regression
from evaluation.report import (
    format_agreement_summary,
    format_agreement_table,
    format_breakdown_table,
    format_comparison_table,
    format_lines_table,
    format_question_changes,
    format_run_table,
)
from evaluation.run_store import (
    CaseResult,
    Judge,
    Run,
    RunManifest,
    RunStoreError,
    append_result,
    create_run,
    load_measured_run,
    load_run,
    save_judgement,
)
from src.config import AgentSettings, LlmProviderName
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
_EVALUATION_DIR = Path(__file__).parent
_POLICY_PATH = _EVALUATION_DIR / "gate_policy.json"
_JUDGE_HELP = "採点に使うモデル（提供元:モデル。例: bedrock:us.amazon.nova-lite-v1:0）"


def main(
    argv: list[str] | None = None,
    *,
    settings: AgentSettings | None = None,
    llm_provider: LlmProvider | None = None,
    judge_llm_provider: LlmProvider | None = None,
) -> int:
    """
    Args:
        settings: テスト用の設定。None なら環境変数と .env から読む
        llm_provider: テスト用の LlmProvider。None なら設定から作る
        judge_llm_provider: テスト用の、採点に使う LlmProvider。None なら --judge と設定から作る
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
    run_parser.add_argument(
        "--judge", type=_parse_judge, help=f"測ったあとに採点する。{_JUDGE_HELP}"
    )
    run_parser.add_argument(
        "--regression", action="store_true", help="品質ゲートの退行ケースだけを測る"
    )
    _add_policy_option(run_parser)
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
    compare_parser.add_argument(
        "--agreement", type=Path, metavar="FILE", help="agreement の --json で書いた一致の記録"
    )
    compare_parser.add_argument(
        "--lines",
        type=Path,
        metavar="FILE",
        help="合格ライン（JSON）。後の実行が全部の線を満たせば 0、それ以外は 1 で終わる",
    )
    compare_parser.add_argument(
        "--json", type=Path, metavar="FILE", help="数字、ID、ハッシュ、判定だけの記録を書く"
    )
    judge_parser = commands.add_parser("judge", help="保存した回答を採点し、表を出す")
    judge_parser.add_argument("run_dirs", type=Path, nargs="+", metavar="RUN_DIR")
    judge_parser.add_argument("--judge", type=_parse_judge, required=True, help=_JUDGE_HELP)
    agreement_parser = commands.add_parser("agreement", help="採点器と人の判定の一致を出す")
    agreement_parser.add_argument(
        "--run", type=Path, nargs="+", required=True, metavar="RUN_DIR", help="採点した実行"
    )
    agreement_parser.add_argument("--labels", type=Path, required=True, help="人の判定（JSONL）")
    agreement_parser.add_argument(
        "--json", type=Path, metavar="FILE", help="compare の --agreement に渡す記録を書く"
    )
    gate_parser = commands.add_parser(
        "gate", help="測った実行から品質ゲートの合否を出し、コミットする記録を書く"
    )
    for option, description, is_required in (
        ("--regression", "退行ケースの実行（段階 1）", True),
        ("--before", "調整用の全件の、変更前の実行（段階 2）", False),
        ("--after", "調整用の全件の、変更後の実行（段階 2）", False),
    ):
        gate_parser.add_argument(
            option, type=Path, nargs="+", required=is_required, metavar="RUN_DIR", help=description
        )
    _add_policy_option(gate_parser)
    gate_parser.add_argument(
        "--floor",
        type=Path,
        default=_EVALUATION_DIR / "floor_lines.json",
        metavar="FILE",
        help="絶対の下限（JSON）",
    )
    gate_parser.add_argument(
        "--agreement", type=Path, metavar="FILE", help="agreement の --json で書いた一致の記録"
    )
    gate_parser.add_argument(
        "--record",
        type=Path,
        default=_EVALUATION_DIR / "gate_record.json",
        metavar="FILE",
        help="書き出す記録",
    )
    gate_check_parser = commands.add_parser(
        "gate-check", help="変更と、コミットした記録を照合する。LLM は呼ばない"
    )
    gate_check_parser.add_argument("--base", required=True, metavar="COMMIT", help="マージ先")
    gate_check_parser.add_argument("--head", required=True, metavar="COMMIT", help="変更の側")
    gate_check_parser.add_argument(
        "--repo", type=Path, default=_EVALUATION_DIR, help="両方のコミットがあるリポジトリ"
    )
    args = parser.parse_args(argv)
    if args.command == "gate" and bool(args.before) is not bool(args.after):
        gate_parser.error("--before と --after は両方渡してください")

    try:
        match args.command:
            case "compare":
                return _compare(
                    args.before,
                    args.after,
                    agreement_path=args.agreement,
                    lines_path=args.lines,
                    json_path=args.json,
                )
            case "agreement":
                return _agreement(args.run, args.labels, json_path=args.json)
            case "gate":
                return _gate(
                    args.regression,
                    args.before,
                    args.after,
                    policy_path=args.policy,
                    floor_path=args.floor,
                    agreement_path=args.agreement,
                    record_path=args.record,
                )
            case "gate-check":
                checked = check_change(args.repo, base=args.base, head=args.head)
                print(format_gate_report(checked.record, checked.decision))
                return int(not checked.decision.is_passed)
            case "judge":
                settings = settings or _load_settings()
                return _judge(
                    args.run_dirs,
                    _prepare_judge(args.judge, settings, judge_llm_provider),
                    index_path=Path(settings.index_db_path),
                )
            case _:
                settings = settings or _load_settings()
                return _run(
                    args.cases,
                    args.output_dir or _RUNS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}",
                    settings=settings,
                    llm_provider=llm_provider or _create_chat_provider(settings),
                    ready_judge=_prepare_judge(args.judge, settings, judge_llm_provider)
                    if args.judge
                    else None,
                    policy=load_policy(args.policy) if args.regression else None,
                )
    except (
        SettingsError,
        CasesError,
        RunStoreError,
        ComparisonError,
        JudgeError,
        AgreementError,
        LinesError,
        RecordError,
        PolicyError,
        GateError,
        GateRecordError,
        GateCheckError,
        IndexNotFoundError,
        IndexSchemaMismatchError,
        IndexEmbeddingModelMismatchError,
    ) as e:
        print(f"エラー: {e}", file=sys.stderr)
        return 1


class SettingsError(Exception):
    """設定か認証情報が足りない"""


@dataclass(frozen=True)
class _ReadyJudge:
    """採点器と、それを呼ぶモデル"""

    identity: Judge
    model: Model


def _add_policy_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--policy", type=Path, default=_POLICY_PATH, metavar="FILE", help="退行ケースの一覧（JSON）"
    )


def _parse_judge(text: str) -> Judge:
    provider, _, model_name = text.partition(":")
    if provider not in get_args(LlmProviderName) or not model_name:
        raise argparse.ArgumentTypeError(
            f"提供元:モデル の形で書いてください（提供元は {'、'.join(get_args(LlmProviderName))}）: {text}"
        )
    return identify_judge(provider=provider, model_name=model_name)


def _load_settings() -> AgentSettings:
    try:
        return AgentSettings()
    except ValidationError as e:
        raise SettingsError(str(e)) from e


def _create_chat_provider(settings: AgentSettings) -> LlmProvider:
    try:
        validate_settings(settings)
        return create_llm_provider(settings)
    except RuntimeError as e:
        raise SettingsError(str(e)) from e


def _prepare_judge(
    judge: Judge, settings: AgentSettings, llm_provider: LlmProvider | None
) -> _ReadyJudge:
    try:
        llm_provider = llm_provider or create_llm_provider(
            settings.model_copy(update={"llm_provider": judge.provider})
        )
    except RuntimeError as e:
        raise SettingsError(str(e)) from e
    return _ReadyJudge(identity=judge, model=llm_provider.create_chat_model(judge.model_name))


def _run(
    cases_path: Path,
    run_dir: Path,
    *,
    settings: AgentSettings,
    llm_provider: LlmProvider,
    ready_judge: _ReadyJudge | None,
    policy: GatePolicy | None,
) -> int:
    cases = load_cases(cases_path)
    cases_sha256 = _sha256(cases_path)
    if policy:
        cases = policy.select_regression_cases(cases, cases_sha256=cases_sha256)
    index_path = Path(settings.index_db_path)
    uncommitted_changes = has_uncommitted_changes(_EVALUATION_DIR)
    if uncommitted_changes:
        print(
            "注意: 未コミットの変更があります。この実行は、ほかの回と並べて compare に渡せません",
            file=sys.stderr,
        )
    index_conn = connect_index(index_path)
    try:
        embedding_model = llm_provider.create_embedder().model
        answer_model = llm_provider.create_chat_model(settings.answer_agent_model_name)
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
                cases_sha256=cases_sha256,
                citable_evidence=find_citable_evidence(cases, index_conn),
                temperature=(answer_model.settings or {}).get("temperature", "指定なし"),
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
    if ready_judge:
        return _judge([run_dir], ready_judge, index_path=index_path)
    return _report(run_dir, load_measured_run(run_dir))


def _judge(run_dirs: list[Path], ready_judge: _ReadyJudge, *, index_path: Path) -> int:
    """全部の実行を採点できると確かめてから、採点して表を出す"""
    runs = {run_dir: load_measured_run(run_dir) for run_dir in run_dirs}
    index_conn = connect_index(index_path)
    try:
        index_sha256 = _sha256(index_path)
        for run_dir, run in runs.items():
            if run.manifest.index_sha256 != index_sha256:
                raise JudgeError(f"測ったときと違う索引なので採点できません: {run_dir}")
        block_texts = {
            run_dir: read_searched_blocks(run, index_conn) for run_dir, run in runs.items()
        }
    finally:
        index_conn.close()

    judged_dirs: set[Path] = set()

    async def judge_all() -> None:
        for run_dir, run in runs.items():
            print(f"採点しています: {run_dir}", file=sys.stderr)
            try:
                judgement = await judge_run(
                    run,
                    judge=ready_judge.identity,
                    model=ready_judge.model,
                    block_texts=block_texts[run_dir],
                )
            except JudgeError as e:
                print(f"エラー: {run_dir}: {e}", file=sys.stderr)
                print("続けても失敗するとみなし、残りの採点をやめます", file=sys.stderr)
                return
            save_judgement(run_dir, judgement)
            judged_dirs.add(run_dir)

    asyncio.run(judge_all())
    exit_code = max(
        _report(run_dir, load_run(run_dir) if run_dir in judged_dirs else run)
        for run_dir, run in runs.items()
    )
    return exit_code if len(judged_dirs) == len(runs) else 1


def _report(run_dir: Path, run: Run) -> int:
    score = score_run(run)
    print(format_run_table(run, score))
    print(f"\n保存先: {run_dir}")
    return int(
        any((score.failed_question_count, score.failed_search_count, score.failed_judgement_count))
    )


def _compare(
    before_dirs: list[Path],
    after_dirs: list[Path],
    *,
    agreement_path: Path | None,
    lines_path: Path | None,
    json_path: Path | None,
) -> int:
    lines = load_lines(lines_path) if lines_path else None
    agreement = load_agreement_record(agreement_path) if agreement_path else None
    before = [load_run(run_dir) for run_dir in before_dirs]
    after = [load_run(run_dir) for run_dir in after_dirs]
    comparison = compare_runs(before=before, after=after)
    judgement = after[0].judgement
    if agreement and not judgement:
        raise AgreementError("採点していない実行です。先に judge で採点してください")
    if agreement and judgement and agreement.judge != judgement.judge:
        raise AgreementError("一致の記録と実行の採点で、採点器が違います")
    side = measure_side(after)
    line_results = (
        check_lines(
            side,
            lines,
            is_judge_usable=bool(
                agreement and agreement.is_usable_for(after[0].manifest.model_name)
            ),
        )
        if lines
        else None
    )
    sections = (
        format_comparison_table(comparison),
        format_agreement_summary(agreement, model_name=after[0].manifest.model_name)
        if judgement
        else "",
        format_breakdown_table(comparison),
        format_question_changes(comparison),
        format_lines_table(side, line_results) if line_results else "",
    )
    print("\n\n".join(section for section in sections if section))
    if json_path:
        save_record(
            json_path,
            ComparisonRecord.from_comparison(
                comparison, before=before, after=after, lines=line_results, agreement=agreement
            ),
        )
    if line_results:
        return int(any(one.outcome is not LineOutcome.MET for one in line_results))
    return int(
        any(
            side.failed_question_count or side.failed_search_count or side.failed_judgement_count
            for side in (comparison.before, comparison.after)
        )
    )


def _gate(
    regression_dirs: list[Path],
    before_dirs: list[Path] | None,
    after_dirs: list[Path] | None,
    *,
    policy_path: Path,
    floor_path: Path,
    agreement_path: Path | None,
    record_path: Path,
) -> int:
    policy, floor = load_policy(policy_path), load_lines(floor_path)
    agreement = load_agreement_record(agreement_path) if agreement_path else None
    regression = [load_run(run_dir) for run_dir in regression_dirs]
    record = GateRecord(
        regression=record_regression(regression, fingerprint=_measured_fingerprint(regression)),
        full_set=_record_full_set(before_dirs, after_dirs, agreement=agreement)
        if before_dirs and after_dirs
        else None,
    )
    decision = decide_gate(record, policy=policy, floor=floor)
    print(format_gate_report(record, decision))
    save_gate_record(record_path, record)
    return int(not decision.is_passed)


def _record_full_set(
    before_dirs: list[Path], after_dirs: list[Path], *, agreement: AgreementRecord | None
) -> FullSetRecord:
    before = [load_run(run_dir) for run_dir in before_dirs]
    after = [load_run(run_dir) for run_dir in after_dirs]
    judgement = after[0].judgement
    if agreement and judgement and agreement.judge != judgement.judge:
        raise GateError("一致の記録と実行の採点で、採点器が違います")
    return FullSetRecord(
        before_fingerprint=_measured_fingerprint(before),
        after_fingerprint=_measured_fingerprint(after),
        comparison=ComparisonRecord.from_comparison(
            compare_runs(before=before, after=after),
            before=before,
            after=after,
            agreement=agreement,
        ),
        after_measurements=measure_side(after),
    )


def _measured_fingerprint(runs: list[Run]) -> str:
    if any(run.manifest.uncommitted_changes for run in runs):
        raise GateError("未コミットの変更がある実行は使えません。コミットしてから測ってください")
    return answer_fingerprint(_EVALUATION_DIR, runs[0].manifest.git_commit)


def _agreement(run_dirs: list[Path], labels_path: Path, *, json_path: Path | None) -> int:
    runs = [load_run(run_dir) for run_dir in run_dirs]
    report = measure_agreement(runs, load_labels(labels_path))
    print(format_agreement_table(report))
    if json_path:
        save_record(json_path, AgreementRecord.from_report(report))
    return 0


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


def has_uncommitted_changes(directory: Path) -> bool:
    """品質ゲートの記録は、測る内容を変えないので数えない。段階 1 の記録を書いたまま段階 2 を測れる"""
    excluded = f":(top,exclude){RECORD_PATH}"
    return bool(_git("-C", str(directory), "status", "--porcelain", "-uall", "--", ":/", excluded))


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=_EVALUATION_DIR, capture_output=True, text=True, check=True
    ).stdout.strip()


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
