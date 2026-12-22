"""Nova の回答の整形(NovaAnswerFilter)のテスト

本物のチャットエンジンに、決めた文を返すモデルを渡し、画面に届く文とトレースの回答を確かめる。
"""

from collections.abc import AsyncIterator

import pytest
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from quri_chat_core.application.chat_engine_event import TextDelta
from quri_chat_core.infrastructure.pydantic_ai_engine import PydanticAIChatEngine
from quri_chat_core.infrastructure.trace_record import TraceRecord

from src.infrastructure.nova_answer_filter import NovaAnswerFilter

_ANSWER = "パーセプトロンは最も単純なニューラルネットワークです。"
_THINKING_ONLY = ["<thinking>まとめる</thinking>"]


def _engine(turns: list[list[str]], records: list[TraceRecord]) -> PydanticAIChatEngine:
    """turns の文を順に返すエンジン。最後の応答と _THINKING_ONLY 以外は、文のあとに根拠を申告する"""

    async def stream(
        messages: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        index = len(messages) // 2
        for delta in turns[index]:
            yield delta
        if index < len(turns) - 1 and turns[index] != _THINKING_ONLY:
            yield {
                1: DeltaToolCall(
                    name="record_answer_basis",
                    json_args='{"answer_type": "general_knowledge", "used_block_ids": []}',
                    tool_call_id=f"basis-{index}",
                )
            }

    return PydanticAIChatEngine(
        model=FunctionModel(stream_function=stream),
        capabilities=[NovaAnswerFilter()],
        trace_sink=records.append,
    )


async def _answer(*turns: list[str]) -> str:
    """画面に届いた文を返す。トレースの回答が画面と同じことも確かめる"""
    records: list[TraceRecord] = []
    events = _engine(list(turns), records).stream_response("質問", ())
    shown = "".join([e.content async for e in events if isinstance(e, TextDelta)])
    assert records[0].answer == shown
    return shown


class TestThinking:
    @pytest.mark.parametrize(
        ("deltas", "expected"),
        [
            pytest.param(["<thinking>考え中</thinking>\n\n", _ANSWER], _ANSWER, id="先頭"),
            pytest.param(
                ["前半。\n\n<thinking>考え中</thinking>\n\n後半。"], "前半。\n\n後半。", id="途中"
            ),
            pytest.param([_ANSWER, "\n<thinking>考え中</thinking>\n"], f"{_ANSWER}\n", id="末尾"),
            pytest.param(
                ["<thinking>一</thinking>\n<thinking>二</thinking>\n", _ANSWER], _ANSWER, id="連続"
            ),
        ],
    )
    async def test_本文のどこにあってもthinkingを除く(
        self, deltas: list[str], expected: str
    ) -> None:
        assert await _answer(deltas) == expected

    async def test_タグが1文字ずつ分かれて届いても除く(self) -> None:
        assert await _answer(list(f"<thinking>考え中</thinking>\n{_ANSWER}")) == _ANSWER

    @pytest.mark.parametrize("text", ["a < b のとき", "<think", "x<thinkingx> を書く"])
    async def test_thinkingのタグでない文はそのまま残る(self, text: str) -> None:
        assert await _answer(list(text)) == text

    async def test_閉じられていないthinkingから後ろは消さずに残す(self) -> None:
        text = f"<thinking> というタグの説明です。{_ANSWER}"

        assert await _answer(list(text)) == text


class TestRepeatedAnswer:
    async def test_前置きだけのあとに届いた回答は残る(self) -> None:
        assert await _answer(["根拠を申告します。"], [_ANSWER]) == f"根拠を申告します。{_ANSWER}"

    async def test_同じ回答の2回目は捨てる(self) -> None:
        assert await _answer([_ANSWER], list(_ANSWER)) == _ANSWER

    async def test_thinkingと空白だけが違う2回目も捨てる(self) -> None:
        first = f"{_ANSWER}\n\n<thinking>申告する</thinking>\n"

        assert await _answer([first], [f"<thinking>済</thinking>{_ANSWER}"]) == f"{_ANSWER}\n\n"

    async def test_2回目が1回目の途中で終わるときは1回目だけを残す(self) -> None:
        assert await _answer([_ANSWER], [_ANSWER[:10]]) == _ANSWER

    async def test_2回目に続きが足されていれば足された分だけを出す(self) -> None:
        added = "隠れ層はありません。"

        assert await _answer([_ANSWER], list(_ANSWER + added)) == _ANSWER + added

    async def test_2回目が途中から違えば2回目も全部残す(self) -> None:
        second = "パーセプトロンは線形分離できる問題だけを解けます。"

        assert await _answer([_ANSWER], list(second)) == _ANSWER + second

    async def test_3回同じ回答が届いても1回だけ出す(self) -> None:
        assert await _answer([_ANSWER], [_ANSWER], [_ANSWER]) == _ANSWER

    async def test_前の2つの応答をつないだ繰り返しも捨てる(self) -> None:
        lead = "教材を確認します。"

        assert await _answer([lead], [_ANSWER], [lead + _ANSWER]) == lead + _ANSWER

    async def test_前置きのあとの応答が空ならもう一度生成させて回答を出す(self) -> None:
        shown = await _answer(["教材を確認します。"], _THINKING_ONLY, [_ANSWER])

        assert shown == f"教材を確認します。{_ANSWER}"

    async def test_回答のあとの応答が空でも回答は1回だけ出る(self) -> None:
        assert await _answer([_ANSWER], _THINKING_ONLY, [_ANSWER]) == _ANSWER

    async def test_前の質問の回答は次の質問に影響しない(self) -> None:
        engine = _engine([[_ANSWER]], [])

        for _ in range(2):
            events = engine.stream_response("質問", ())
            assert "".join([e.content async for e in events if isinstance(e, TextDelta)]) == _ANSWER
