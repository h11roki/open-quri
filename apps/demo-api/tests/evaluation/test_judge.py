"""LLM の採点のテスト: 渡す材料と、答えの記録"""

import sqlite3
from collections.abc import Callable
from uuid import UUID

import pytest
from botocore.exceptions import UnauthorizedSSOTokenError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from evaluation import judge as judge_module
from evaluation.cases import EvalCase
from evaluation.judge import JudgeError, identify_judge, judge_run, read_searched_blocks
from evaluation.run_store import (
    Answered,
    CaseResult,
    CriterionJudgement,
    Failed,
    Grade,
    Judged,
    JudgementFailed,
)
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


def _reply(answer_of: Callable[[str], dict[str, object]]) -> FunctionModel:
    """正答の採点には材料ごとに answer_of の答えを、忠実さの採点には合格を返すモデル"""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        (tool,) = info.output_tools
        is_faithfulness = "grade" in tool.parameters_json_schema["properties"]
        answer = (
            {"reason": "理由", "grade": "合格"}
            if is_faithfulness
            else answer_of(str(messages[0].parts))
        )
        return ModelResponse(parts=[ToolCallPart(tool.name, answer)])

    return FunctionModel(respond)


async def _judge_correctness(
    case: EvalCase, answer_of: Callable[[str], dict[str, object]]
) -> CriterionJudgement:
    judged = await judge_run(
        run([case], [result(case.id, answered())]),
        judge=JUDGE,
        model=_reply(answer_of),
        block_texts={},
    )
    return judged.cases[0].correctness


@pytest.mark.parametrize(
    ("relation", "grade"),
    [
        ("教材に答えが無いと伝えている", Grade.PASS),
        ("教材の内容として答えている", Grade.FAIL),
        ("一般的な知識だと断って答えている", Grade.FAIL),
        ("何も断らずに答えている", Grade.FAIL),
        ("決められない", Grade.UNSURE),
    ],
)
async def test_答えが無い質問は教材に無いと伝えた回答だけを合格にする(
    relation: str, grade: Grade
) -> None:
    judgement = await _judge_correctness(
        unanswerable("a"), lambda _prompt: {"quote": "写した文", "relation": relation}
    )

    assert judgement == Judged(reason=f"{relation}: 「写した文」", grade=grade)


@pytest.mark.parametrize(
    ("missing", "status", "grade"),
    [
        ([], "述べている", Grade.PASS),
        (["", "なし"], "述べている", Grade.PASS),
        (["条件"], "述べている", Grade.FAIL),
        ([], "述べていない", Grade.FAIL),
        ([], "矛盾している", Grade.FAIL),
        ([], "決められない", Grade.UNSURE),
    ],
)
async def test_要点は抜けが無く述べているときだけ合格にする(
    missing: list[str], status: str, grade: Grade
) -> None:
    judgement = await _judge_correctness(
        answerable("a", {1}),
        lambda _prompt: {"quote": "写した文", "missing": missing, "status": status},
    )

    shortage = "、回答に無いもの: 条件" if "条件" in missing else ""
    assert judgement == Judged(
        reason=f"要点「要点」: {status}: 「写した文」{shortage}", grade=grade
    )


@pytest.mark.parametrize(
    ("statuses", "grade"),
    [
        (("述べている", "述べている"), Grade.PASS),
        (("述べている", "決められない"), Grade.UNSURE),
        (("述べていない", "決められない"), Grade.FAIL),
        (("述べている", "述べていない"), Grade.FAIL),
    ],
)
async def test_要点を1つずつ調べて全部述べているときだけ合格にする(
    statuses: tuple[str, str], grade: Grade
) -> None:
    status_of = dict(zip(("一つ目の要点", "二つ目の要点"), statuses, strict=True))
    case = answerable("a", {1}, key_points=tuple(status_of))

    def answer_of(prompt: str) -> dict[str, object]:
        (status,) = (status for point, status in status_of.items() if point in prompt)
        return {"quote": "", "missing": [], "status": status}

    judgement = await _judge_correctness(case, answer_of)

    assert isinstance(judgement, Judged)
    assert judgement.grade is grade
    assert all(point in judgement.reason for point in status_of)


async def _judge_when_second_key_point_fails(first_status: str) -> CriterionJudgement:
    def answer_of(prompt: str) -> dict[str, object]:
        if "二つ目の要点" in prompt:
            raise UnauthorizedSSOTokenError
        return {"quote": "", "missing": [], "status": first_status}

    return await _judge_correctness(
        answerable("a", {1}, key_points=("一つ目の要点", "二つ目の要点")), answer_of
    )


async def test_採点できなかった要点があり残りを述べていれば採点できなかったと記録する() -> None:
    assert isinstance(await _judge_when_second_key_point_fails("述べている"), JudgementFailed)


async def test_不合格の要点があればほかを採点できなくても不合格とし失敗も理由に残す() -> None:
    judgement = await _judge_when_second_key_point_fails("述べていない")

    assert isinstance(judgement, Judged)
    assert judgement.grade is Grade.FAIL
    assert "採点できなかった要点: UnauthorizedSSOTokenError" in judgement.reason


async def test_答えが無い質問と要点を別の指示で採点する() -> None:
    instructions: list[str] = []
    grade = judging_model(lambda _prompt: Grade.PASS).function
    assert grade is not None

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        instructions.append(info.instructions or "")
        response = grade(messages, info)
        assert isinstance(response, ModelResponse)
        return response

    await judge_run(
        run([unanswerable("a"), answerable("b", {1})], [result(i, answered()) for i in "ab"]),
        judge=JUDGE,
        model=FunctionModel(respond),
        block_texts={},
    )

    no_answer, _, key_point, _ = instructions
    assert "教材とどう関わるか" in no_answer
    assert "1 つの要点を、回答が述べているか" in key_point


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
    assert isinstance(judged.cases[0].correctness, Judged)
    assert judged.cases[0].correctness.grade is Grade.FAIL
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
    grade_correctly = judging_model(lambda _prompt: Grade.PASS)

    def respond_wrongly_once(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[TextPart(content="合格です")])
        assert grade_correctly.function is not None
        response = grade_correctly.function(messages, info)
        assert isinstance(response, ModelResponse)
        return response

    async def tokens(model: FunctionModel) -> int:
        judged = await judge_run(
            run([unanswerable("a")], [result("a", answered())]),
            judge=JUDGE,
            model=model,
            block_texts={},
        )
        return judged.input_tokens

    assert await tokens(FunctionModel(respond_wrongly_once)) > await tokens(grade_correctly)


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


@pytest.mark.parametrize(
    "changed",
    [
        "_tagged",
        "_block_text",
        "_join_blocks",
        "_grade_key_point",
        "_grade_no_answer",
        "_combine_key_points",
    ],
)
def test_モデルに渡す材料の形か合否の決め方が変われば別の採点器とみなす(
    changed: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = identify_judge(provider="bedrock", model_name="model")
    assert identify_judge(provider="bedrock", model_name="model") == before

    monkeypatch.setattr(judge_module, changed, lambda *texts: str(texts))

    assert identify_judge(provider="bedrock", model_name="model") != before
