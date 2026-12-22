"""LLM の採点のテスト: 渡す材料と、答えの記録"""

import sqlite3
from collections.abc import Callable
from uuid import UUID

import pytest
from botocore.exceptions import UnauthorizedSSOTokenError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from evaluation import judge as judge_module
from evaluation.judge import JudgeError, identify_judge, judge_run, read_searched_blocks
from evaluation.run_store import Answered, CaseResult, Failed, Grade, Judged, JudgementFailed
from tests.conftest import NN_TEXT, PROB_TEXT
from tests.evaluation.conftest import (
    JUDGE,
    answerable,
    answered,
    block,
    judging_model,
    raise_http_error,
    result,
    run,
    unanswerable,
)

BLOCK_TEXTS = {block(1): "[ノート]\n一つ目の全文", block(2): "[ノート]\n二つ目の全文"}


def _capture_prompts(prompts: list[str]) -> FunctionModel:
    def grade(prompt: str) -> Grade:
        prompts.append(prompt)
        return Grade.PASS

    return judging_model(grade)


async def _prompts_for(case_result: CaseResult) -> list[str]:
    prompts: list[str] = []
    await judge_run(
        run([answerable("a", {1})], [case_result]),
        judge=JUDGE,
        model=_capture_prompts(prompts),
        block_texts=BLOCK_TEXTS,
    )
    return prompts


async def test_正答の採点には要点だけを渡し忠実さの採点には検索で得た全文だけを渡す() -> None:
    searched = answered(searches=[[1, 2], [2]], answer="回答の全文")

    correctness, faithfulness = await _prompts_for(result("a", searched))

    assert "要点" in correctness
    assert "回答の全文" in correctness
    assert "一つ目の全文" not in correctness
    assert "回答の全文" in faithfulness
    assert faithfulness.count("一つ目の全文") == 1
    assert faithfulness.count("二つ目の全文") == 1
    assert "<要点>" not in faithfulness


async def test_答えが無い質問は見つからないと伝えたかを別の指示で採点する() -> None:
    instructions: list[str] = []

    def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        instructions.append(info.instructions or "")
        return ModelResponse(
            parts=[ToolCallPart(info.output_tools[0].name, {"reason": "理由", "grade": "合格"})]
        )

    await judge_run(
        run([unanswerable("a"), answerable("b", {1})], [result(i, answered()) for i in "ab"]),
        judge=JUDGE,
        model=FunctionModel(respond),
        block_texts={},
    )

    no_answer, _, key_points, _ = instructions
    assert "見つからないと伝えていれば合格" in no_answer
    assert "要点が全部あり" in key_points


async def test_検索で何も得ていない回答の忠実さの採点には教材が無いと渡す() -> None:
    _, faithfulness = await _prompts_for(result("a", answered()))

    assert "検索で得た教材は無い" in faithfulness


async def test_採点の理由と合否を回答が出た質問だけ記録し使ったトークンを合計する() -> None:
    cases = [answerable("a", {1}), answerable("b", {1})]
    failed = Failed(reason="", request_count=1, failed_search_count=0)

    judged = await judge_run(
        run(cases, [result("a", failed), result("b", answered())]),
        judge=JUDGE,
        model=judging_model(lambda prompt: Grade.FAIL if "<要点>" in prompt else Grade.UNSURE),
        block_texts=BLOCK_TEXTS,
    )

    assert judged.judge == JUDGE
    assert [case.case_id for case in judged.cases] == ["b"]
    assert judged.cases[0].correctness == Judged(reason="理由", grade=Grade.FAIL)
    assert judged.cases[0].faithfulness == Judged(reason="理由", grade=Grade.UNSURE)
    assert judged.input_tokens > 0
    assert judged.output_tokens > 0


def _answer_in_text(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart(content="合格です")])


def _raise_expired_token(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
    raise UnauthorizedSSOTokenError


@pytest.mark.parametrize("respond", [raise_http_error, _answer_in_text, _raise_expired_token])
async def test_一部の採点に失敗しても止まらず採点できなかったと記録する(
    respond: Callable[[list[ModelMessage], AgentInfo], ModelResponse],
) -> None:
    succeed = judging_model(lambda _prompt: Grade.PASS).function
    assert succeed is not None

    def fail_on_key_points(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        is_key_points = "<要点>" in str(messages[0].parts)
        return (respond if is_key_points else succeed)(messages, info)

    judged = await judge_run(
        run([answerable("a", {1})], [result("a", answered())]),
        judge=JUDGE,
        model=FunctionModel(fail_on_key_points),
        block_texts={},
    )

    assert isinstance(judged.cases[0].correctness, JudgementFailed)
    assert judged.cases[0].faithfulness == Judged(reason="理由", grade=Grade.PASS)


async def test_1件も採点できなければ最初の理由を示して止まる() -> None:
    with pytest.raises(JudgeError, match="429"):
        await judge_run(
            run([unanswerable("a")], [result("a", answered())]),
            judge=JUDGE,
            model=FunctionModel(raise_http_error),
            block_texts={},
        )


async def test_使ったトークンには決めた形で返らなかった要求も含める() -> None:
    def respond_wrongly_once(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[TextPart(content="合格です")])
        return ModelResponse(
            parts=[ToolCallPart(info.output_tools[0].name, {"reason": "理由", "grade": "合格"})]
        )

    async def tokens(model: FunctionModel) -> int:
        judged = await judge_run(
            run([unanswerable("a")], [result("a", answered())]),
            judge=JUDGE,
            model=model,
            block_texts={},
        )
        return judged.input_tokens

    assert await tokens(FunctionModel(respond_wrongly_once)) > await tokens(
        judging_model(lambda _prompt: Grade.PASS)
    )


def _run_that_searched(*block_ids: str) -> Answered:
    return answered(searches=[[UUID(block_id).int for block_id in block_ids]])


def test_検索で返ったブロックの全文を教材の題名つきで索引から読む(
    index_conn: sqlite3.Connection, block_ids: dict[str, str]
) -> None:
    searched = _run_that_searched(block_ids["nn.txt"], block_ids["prob.txt"])

    texts = read_searched_blocks(run([unanswerable("a")], [result("a", searched)]), index_conn)

    assert texts == {
        UUID(block_ids["nn.txt"]): f"[NN 講義ノート]\n{NN_TEXT}",
        UUID(block_ids["prob.txt"]): f"[確率論講義ノート]\n{PROB_TEXT}",
    }


def test_検索で返ったブロックが索引に無ければ採点しない(index_conn: sqlite3.Connection) -> None:
    with pytest.raises(JudgeError, match="索引にありません"):
        read_searched_blocks(
            run([unanswerable("a")], [result("a", answered(searches=[[1]]))]), index_conn
        )


@pytest.mark.parametrize("changed", ["_tagged", "_block_text", "_join_key_points", "_join_blocks"])
def test_モデルに渡す材料の形が変われば別の採点器とみなす(
    changed: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = identify_judge(provider="bedrock", model_name="model")
    assert identify_judge(provider="bedrock", model_name="model") == before

    monkeypatch.setattr(judge_module, changed, lambda *texts: str(texts))

    assert identify_judge(provider="bedrock", model_name="model") != before
