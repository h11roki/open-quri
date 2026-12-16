"""コンテキスト参照の値オブジェクト"""

from dataclasses import dataclass
from uuid import UUID


@dataclass(frozen=True)
class MaterialReference:
    """教材への参照"""

    material_id: UUID


@dataclass(frozen=True)
class ProbingResultReference:
    """理解度チェック結果への参照"""

    probing_result_id: UUID


@dataclass(frozen=True)
class PaperReference:
    """論文の公開IDへの参照"""

    paper_id: UUID


ContextReference = MaterialReference | ProbingResultReference | PaperReference
