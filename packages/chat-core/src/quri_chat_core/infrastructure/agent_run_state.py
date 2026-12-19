"""エージェント実行状態とツール型エイリアス"""

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal
from uuid import UUID

from pydantic_ai import RunContext

from quri_chat_core.domain.retrieval import RetrievedBlock
from quri_chat_core.domain.value_objects.resolved_scope import ResolvedScope

AnswerType = Literal["grounded", "mixed", "general_knowledge", "search_error"]

RejectionReason = Literal["not_returned", "not_visible"]


@dataclass(frozen=True)
class RejectedBlockId:
    """根拠に申告されたが引用から外した ID と、その理由

    ID は、参照番号をブロックに戻せたときはその UUID、戻せなかったときはモデルが書いたとおりの参照番号

    reason:
        not_returned: 申告の時点までに、その会話の検索で返っていない
        not_visible: 返ってはいるが、表示可（visible）でない
    """

    block_id: str
    reason: RejectionReason


@dataclass
class AgentRunState:
    """エージェント実行中の状態コンテナ。tool が検索結果を蓄積するために使用する。"""

    collected_blocks: list[RetrievedBlock] = field(default_factory=list)
    # tool_call_id ごとの、そのツール呼び出しで返ったチャンク（返った順）。トレースに使う
    returned_blocks: dict[str, list[RetrievedBlock]] = field(default_factory=dict)
    answer_type: AnswerType | None = None
    used_block_ids: set[UUID] | None = None
    # モデルが根拠に申告した ID（戻せた参照番号は UUID、戻せなかったものは書かれたとおり）
    declared_block_ids: list[str] = field(default_factory=list)
    rejected_block_ids: list[RejectedBlockId] = field(default_factory=list)
    _source_refs: dict[UUID, str] = field(default_factory=dict, init=False)

    def add_returned_blocks(self, tool_call_id: str, blocks: Sequence[RetrievedBlock]) -> list[str]:
        """1 回のツール呼び出しで返ったチャンクを蓄積し、この回答内で共通の参照番号を返す"""
        self.collected_blocks.extend(blocks)
        self.returned_blocks.setdefault(tool_call_id, []).extend(blocks)
        return [
            self._source_refs.setdefault(b.block_id, f"S{len(self._source_refs) + 1}")
            for b in blocks
        ]

    def resolve_source_ref(self, ref: str) -> UUID | None:
        """申告時点までに返した参照番号をブロック ID に戻す。返していなければ None"""
        for block_id, source_ref in self._source_refs.items():
            if source_ref == ref:
                return block_id
        return None


RetrievalTool = Callable[[RunContext[AgentRunState], str], Awaitable[str]]
RetrievalToolFactory = Callable[[ResolvedScope | None], RetrievalTool]
