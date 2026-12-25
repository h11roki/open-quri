"""評価の道具のテスト用フィクスチャ: 決まった順に答えるモデルと、自作の教材に対する評価セット、保存した実行の組み立て"""

import json
import re
import sqlite3
from collections.abc import AsyncIterator, Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

import pytest
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel

from evaluation.cases import Answerable, EvalCase, Unanswerable
from evaluation.run_store import (
    Answered,
    CaseJudgement,
    CaseResult,
    ChatSearch,
    CompletedDirectSearch,
    DeclaredBasis,
    Failed,
    Grade,
    Judge,
    Judged,
    JudgementFailed,
    Run,
    RunJudgement,
    RunManifest,
)
from src.config import AgentSettings
from src.infrastructure.embeddings import Embedder
from tests.conftest import FakeEmbedder

MODEL_NAME = "us.amazon.nova-lite-v1:0"
JUDGE_MODEL_NAME = "us.amazon.nova-micro-v1:0"
SEARCH_QUERY = "パーセプトロン"


def _tool_call(name: str, args: dict) -> dict[int, DeltaToolCall]:
    return {0: DeltaToolCall(name=name, json_args=json.dumps(args), tool_call_id=f"call_{name}")}


def make_searching_model(
    *, text_before_search: str = "", answer: str = "回答です。"
) -> FunctionModel:
    """アプリの検索のあとに自分でも検索し、その先頭を根拠にした申告、回答の順に 3 回の要求で答えるモデル"""

    async def stream_fn(
        messages: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        returned = [
            part
            for message in messages
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        ]
        searches = [part for part in returned if part.tool_name == "vector_search"]
        if len(searches) == 1:
            if text_before_search:
                yield text_before_search
            yield _tool_call("vector_search", {"query": SEARCH_QUERY})
        elif searches == returned:
            block_ids = re.findall(r"\[block_id:([^\]]+)\]", str(searches[-1].content))
            yield _tool_call(
                "record_answer_basis",
                {"answer_type": "grounded", "used_block_ids": block_ids[:1]},
            )
        else:
            yield answer

    return FunctionModel(stream_function=stream_fn, model_name=MODEL_NAME)


KEY_POINT_STATUS = {
    Grade.PASS: "述べている",
    Grade.FAIL: "述べていない",
    Grade.UNSURE: "決められない",
}
MATERIAL_RELATION = {
    Grade.PASS: "教材に答えが無いと伝えている",
    Grade.FAIL: "何も断らずに答えている",
    Grade.UNSURE: "決められない",
}


def judging_model(grade_of: Callable[[str], Grade]) -> FunctionModel:
    """渡された材料から grade_of が決めた合否になるように、聞かれた形で答える採点モデル"""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt = next(
            str(part.content) for part in messages[0].parts if isinstance(part, UserPromptPart)
        )
        grade = grade_of(prompt)
        (tool,) = info.output_tools
        answer_of_field = {
            "status": {"quote": "語句", "missing": [], "status": KEY_POINT_STATUS[grade]},
            "relation": {"quote": "語句", "relation": MATERIAL_RELATION[grade]},
            "grade": {"reason": "理由", "grade": grade},
        }
        (answer,) = (
            answer
            for field, answer in answer_of_field.items()
            if field in tool.parameters_json_schema["properties"]
        )
        return ModelResponse(parts=[ToolCallPart(tool.name, answer)])

    return FunctionModel(respond, model_name=JUDGE_MODEL_NAME)


def raise_http_error(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
    raise ModelHTTPError(status_code=429, model_name="judge")


class FakeLlmProvider:
    """LLM と埋め込みの API を呼ばない LlmProvider"""

    def __init__(self, model: Model, embedder: Embedder | None = None):
        self._model = model
        self._embedder = embedder or FakeEmbedder()

    def create_chat_model(self, model_name: str) -> Model:
        assert model_name == self._model.model_name
        return self._model

    def create_embedder(self) -> Embedder:
        return self._embedder

    def create_chat_capabilities(self) -> Sequence[AbstractCapability]:
        return ()


@pytest.fixture
def eval_settings(agent_settings: AgentSettings) -> AgentSettings:
    return agent_settings.model_copy(update={"answer_agent_model_name": MODEL_NAME})


@pytest.fixture
def block_ids(index_conn: sqlite3.Connection) -> dict[str, str]:
    """教材のファイル名から、その教材の最初のブロックの ID を引く"""
    rows = index_conn.execute(
        "SELECT m.file_name, b.id FROM blocks b JOIN materials m ON m.id = b.material_id "
        "WHERE b.block_number = 1"
    )
    return {row["file_name"]: row["id"] for row in rows}


@pytest.fixture
def cases_path(tmp_path: Path, block_ids: dict[str, str]) -> Path:
    cases = [
        {
            "id": "perceptron",
            "question": "パーセプトロンとは何ですか",
            "lecture": None,
            "expectation": {
                "type": "answerable",
                "evidence": [[block_ids["nn.txt"]]],
                "key_points": ["最も単純なニューラルネットワークである"],
                "rephrased": False,
            },
        },
        {
            "id": "quantum",
            "question": "量子コンピュータの作り方は",
            "lecture": {"course_slug": "stats", "lecture_slug": "prob"},
            "expectation": {"type": "unanswerable"},
        },
    ]
    path = tmp_path / "cases.jsonl"
    path.write_text(
        "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in cases), encoding="utf-8"
    )
    return path


def block(number: int) -> UUID:
    return UUID(int=number)


def answerable(
    case_id: str, *groups: set[int], key_points: tuple[str, ...] = ("要点",)
) -> EvalCase:
    return EvalCase(
        id=case_id,
        question="質問",
        lecture=None,
        expectation=Answerable(
            evidence=tuple(frozenset(map(block, group)) for group in groups),
            key_points=key_points,
            rephrased=False,
        ),
    )


def unanswerable(case_id: str) -> EvalCase:
    return EvalCase(id=case_id, question="質問", lecture=None, expectation=Unanswerable())


def answered(
    *,
    searches: Sequence[Sequence[int]] = (),
    cited: Sequence[int] = (),
    rejected_id_count: int = 0,
    **overrides: object,
) -> Answered:
    fields: dict = {
        "answer": "回答",
        "first_text_s": 1.0,
        "first_answer_text_s": 2.0,
        "completed_s": 3.0,
        "request_count": 3,
        "input_tokens": 1_000,
        "output_tokens": 100,
        "searches": tuple(
            ChatSearch(tool_name="vector_search", block_ids=tuple(map(block, blocks)))
            for blocks in searches
        ),
        "failed_search_count": 0,
        "text_after_last_search": True,
        "basis": DeclaredBasis(
            rejected_id_count=rejected_id_count, cited_block_ids=tuple(map(block, cited))
        ),
    }
    return Answered(**(fields | overrides))


def result(
    case_id: str,
    chat: Answered | Failed,
    *,
    keyword: Sequence[int] = (),
    vector: Sequence[int] = (),
) -> CaseResult:
    return CaseResult(
        case_id=case_id,
        chat=chat,
        direct_searches=(
            CompletedDirectSearch(retriever="keyword", block_ids=tuple(map(block, keyword))),
            CompletedDirectSearch(retriever="vector", block_ids=tuple(map(block, vector))),
        ),
    )


def manifest(**overrides: object) -> RunManifest:
    fields: dict = {
        "started_at": datetime(2026, 12, 22, tzinfo=UTC),
        "git_commit": "0123456789abcdef",
        "uncommitted_changes": False,
        "llm_provider": "openai",
        "model_name": MODEL_NAME,
        "embedding_model": "fake(32)",
        "index_sha256": "index",
        "cases_sha256": "cases",
        "citable_evidence": frozenset(),
    }
    return RunManifest(**(fields | overrides))


JUDGE = Judge(provider="bedrock", model_name=JUDGE_MODEL_NAME, prompt_sha256="0123456789abcdef")


def judgement(
    grades: dict[str, tuple[Grade | None, Grade | None]], *, judge: Judge = JUDGE
) -> RunJudgement:
    """質問ごとの (正答, 忠実さ) の採点。None は採点できなかったもの"""
    return RunJudgement(
        judge=judge,
        input_tokens=1_000_000,
        output_tokens=0,
        cases=tuple(
            CaseJudgement(
                case_id=case_id,
                correctness=_criterion_judgement(correctness),
                faithfulness=_criterion_judgement(faithfulness),
            )
            for case_id, (correctness, faithfulness) in grades.items()
        ),
    )


def _criterion_judgement(grade: Grade | None) -> Judged | JudgementFailed:
    return Judged(reason="理由", grade=grade) if grade else JudgementFailed(reason="失敗")


def run(
    cases: Sequence[EvalCase],
    results: Sequence[CaseResult],
    *,
    judgement: RunJudgement | None = None,
    **overrides: object,
) -> Run:
    return Run(
        manifest=manifest(**overrides),
        cases=tuple(cases),
        results=tuple(results),
        judgement=judgement,
    )
