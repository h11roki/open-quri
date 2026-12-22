"""1 回の実行（評価セットを 1 周測った結果）の形と、その保存と読み込み

実行のディレクトリには、質問、正解、回答の全文と、教材の抜粋を含むトレースが入る。
教材を公開しないため、リポジトリに入れない。
"""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field, ValidationError

from evaluation.cases import EvalCase, FrozenModel, load_cases

RetrieverName = Literal["keyword", "vector"]

_MANIFEST_FILE = "manifest.json"
_CASES_FILE = "cases.jsonl"
_RESULTS_FILE = "results.jsonl"


class RunStoreError(Exception):
    """実行の結果を保存できない、または読めない"""


class RunManifest(FrozenModel):
    """何を、どの条件で測ったか"""

    started_at: datetime
    git_commit: str
    uncommitted_changes: bool
    llm_provider: str
    model_name: str
    embedding_model: str
    index_sha256: str
    cases_sha256: str
    citable_evidence: frozenset[UUID]


class ChatSearch(FrozenModel):
    """チャットの中でモデルが行った検索 1 回。block_ids は返った順"""

    tool_name: str
    block_ids: tuple[UUID, ...]


class CompletedDirectSearch(FrozenModel):
    """質問文をそのまま渡した検索 1 回。block_ids は返った順"""

    type: Literal["completed"] = "completed"
    retriever: RetrieverName
    block_ids: tuple[UUID, ...]


class FailedDirectSearch(FrozenModel):
    type: Literal["failed"] = "failed"
    retriever: RetrieverName
    reason: str


DirectSearch = Annotated[CompletedDirectSearch | FailedDirectSearch, Field(discriminator="type")]


class DeclaredBasis(FrozenModel):
    """モデルが申告した根拠のうち、出典に出したブロックと、外した ID の数"""

    rejected_id_count: int
    cited_block_ids: tuple[UUID, ...]


class Answered(FrozenModel):
    """答え終えた質問。時間は質問を受けてからの秒数。basis が None なら根拠の申告が無い"""

    type: Literal["answered"] = "answered"
    answer: str
    first_text_s: float
    first_answer_text_s: float
    completed_s: float
    request_count: int
    input_tokens: int
    output_tokens: int
    searches: tuple[ChatSearch, ...]
    failed_search_count: int
    text_after_last_search: bool
    basis: DeclaredBasis | None


class Failed(FrozenModel):
    """利用者に回答を出せなかった質問"""

    type: Literal["failed"] = "failed"
    reason: str
    request_count: int
    failed_search_count: int


class CaseResult(FrozenModel):
    case_id: str
    chat: Answered | Failed = Field(discriminator="type")
    direct_searches: tuple[DirectSearch, ...]


@dataclass(frozen=True)
class Run:
    manifest: RunManifest
    cases: tuple[EvalCase, ...]
    results: tuple[CaseResult, ...]


def create_run(run_dir: Path, manifest: RunManifest, cases: tuple[EvalCase, ...]) -> None:
    """実行のディレクトリを作り、条件と評価セットの写しを置く。

    Raises:
        RunStoreError: ディレクトリが既にある（前の結果を上書きしない）
    """
    try:
        run_dir.mkdir(parents=True)
    except FileExistsError as e:
        raise RunStoreError(f"出力先が既にあります: {run_dir}") from e
    (run_dir / _MANIFEST_FILE).write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    (run_dir / _CASES_FILE).write_text(
        "".join(f"{case.model_dump_json()}\n" for case in cases), encoding="utf-8"
    )


def append_result(run_dir: Path, result: CaseResult) -> None:
    with (run_dir / _RESULTS_FILE).open("a", encoding="utf-8") as file:
        file.write(f"{result.model_dump_json()}\n")


def load_run(run_dir: Path) -> Run:
    """保存した実行を読む。

    Raises:
        RunStoreError: ファイルが無い、形が違う、途中で止まった実行で全部の質問がそろっていない
        CasesError: 評価セットの写しを読めない
    """
    try:
        manifest = RunManifest.model_validate_json(
            (run_dir / _MANIFEST_FILE).read_text(encoding="utf-8")
        )
        results = tuple(
            CaseResult.model_validate_json(line)
            for line in (run_dir / _RESULTS_FILE).read_text(encoding="utf-8").split("\n")
            if line
        )
    except (OSError, UnicodeDecodeError, ValidationError) as e:
        raise RunStoreError(f"実行の結果を読めません: {run_dir}: {e}") from e
    cases = load_cases(run_dir / _CASES_FILE)
    if [case.id for case in cases] != [result.case_id for result in results]:
        raise RunStoreError(
            f"質問 {len(cases)} 件に対して結果が {len(results)} 件です（途中で止まった実行）: {run_dir}"
        )
    return Run(manifest=manifest, cases=cases, results=results)
