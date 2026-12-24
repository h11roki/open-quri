"""検索の結果を文にする。モデルに渡す文と、画面に出す文"""

from collections.abc import Sequence

from quri_chat_core.domain.retrieval import RetrievedBlock

_NO_VISIBLE_MATERIAL_MESSAGE = "（表示できる教材はありませんでした）"


def format_for_model(blocks: Sequence[RetrievedBlock]) -> str:
    return "\n\n".join(f"[block_id:{b.block_id}]\n[{b.title}]\n{b.content}" for b in blocks)


def format_for_screen(blocks: Sequence[RetrievedBlock]) -> str:
    """表示可（visible）の教材だけを、モデルに渡した文と同じ形で返す"""
    visible = [block for block in blocks if block.visible]
    return format_for_model(visible) if visible else _NO_VISIBLE_MATERIAL_MESSAGE
