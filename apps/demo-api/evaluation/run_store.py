"""1 回の実行（評価セットを 1 周測った結果）の形と、その保存と読み込み

実行のディレクトリには、質問、正解、回答の全文と、教材の抜粋を含むトレースが入る。
教材を公開しないため、リポジトリに入れない。
"""

import shutil
from dataclasses import dataclass, replace
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field, ValidationError

from evaluation.cases import EvalCase, FrozenModel, load_cases

RetrieverName = Literal["keyword", "vector"]
ProviderDefault = Literal["指定なし"]

_MANIFEST_FILE = "manifest.json"
_CASES_FILE = "cases.jsonl"
_RESULTS_FILE = "results.jsonl"
_JUDGEMENT_FILE = "judgement.json"


class RunStoreError(Exception):
    """実行の結果を保存できない、または読めない"""


class RunManifest(FrozenModel):
    """何を、どの条件で測ったか

    temperature は回答のモデルに渡した値。None は、この欄ができる前の実行で、記録が無い。
    """

    started_at: datetime
    git_commit: str
    uncommitted_changes: bool
    llm_provider: str
    model_name: str
    embedding_model: str
    index_sha256: str
    cases_sha256: str
    citable_evidence: frozenset[UUID]
    temperature: float | ProviderDefault | None = None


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

    @property
    def searched_block_ids(self) -> tuple[UUID, ...]:
        """全部の検索で返ったブロック。複数の検索で返ったものは重複する"""
        return tuple(block_id for search in self.searches for block_id in search.block_ids)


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


class Judge(FrozenModel):
    """採点器。どれか 1 つでも違えば、採点の結果は比べられない

    prompt_sha256 は、モデルに渡す指示、材料の形、答えの形、正答の合否を決めるコードのハッシュ。
    """

    provider: str
    model_name: str
    prompt_sha256: str


class Grade(StrEnum):
    PASS = "合格"
    FAIL = "不合格"
    UNSURE = "要確認"


class Judged(FrozenModel):
    type: Literal["judged"] = "judged"
    reason: str
    grade: Grade


class JudgementFailed(FrozenModel):
    """採点の途中で例外が出た。API の失敗、認証の期限切れ、決めた形で返らない答えなど"""

    type: Literal["failed"] = "failed"
    reason: str


CriterionJudgement = Annotated[Judged | JudgementFailed, Field(discriminator="type")]


class CaseJudgement(FrozenModel):
    case_id: str
    correctness: CriterionJudgement
    faithfulness: CriterionJudgement


class RunJudgement(FrozenModel):
    """1 回の実行の採点。cases は、回答が出た質問だけを評価セットの順に持つ"""

    judge: Judge
    input_tokens: int
    output_tokens: int
    cases: tuple[CaseJudgement, ...]


@dataclass(frozen=True)
class Run:
    """judgement が None なら、まだ採点していない"""

    manifest: RunManifest
    cases: tuple[EvalCase, ...]
    results: tuple[CaseResult, ...]
    judgement: RunJudgement | None = None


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


def save_judgement(run_dir: Path, judgement: RunJudgement) -> None:
    """採点を保存する。前の採点は judgement.<番号>.json に残す"""
    written = run_dir / f"{_JUDGEMENT_FILE}.tmp"
    written.write_text(judgement.model_dump_json(indent=2), encoding="utf-8")
    current = run_dir / _JUDGEMENT_FILE
    if current.exists():
        previous_count = len(list(run_dir.glob("judgement.*.json")))
        shutil.copyfile(current, run_dir / f"judgement.{previous_count + 1}.json")
    written.replace(current)


def load_run(run_dir: Path) -> Run:
    """保存した実行を、採点があればそれも含めて読む。

    Raises:
        RunStoreError: 測った結果か採点を読めない、採点が回答とそろっていない
        CasesError: 評価セットの写しを読めない
    """
    run = load_measured_run(run_dir)
    judgement_file = run_dir / _JUDGEMENT_FILE
    if not judgement_file.exists():
        return run
    try:
        judgement = RunJudgement.model_validate_json(judgement_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValidationError) as e:
        raise RunStoreError(f"採点を読めません（judge で採点し直せます）: {run_dir}: {e}") from e
    answered_ids = [result.case_id for result in run.results if isinstance(result.chat, Answered)]
    if [case.case_id for case in judgement.cases] != answered_ids:
        raise RunStoreError(f"採点した質問が、回答が出た質問と一致しません: {run_dir}")
    return replace(run, judgement=judgement)


def load_measured_run(run_dir: Path) -> Run:
    """保存した実行のうち、測った結果だけを読む。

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
