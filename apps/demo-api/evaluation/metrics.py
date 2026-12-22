"""保存した実行から、質問ごとの指標を計算する。定義は docs/adr/0002-rag-evaluation.md"""

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from enum import Enum
from uuid import UUID

from evaluation.cases import Answerable, EvalCase, EvidenceGroup, Unanswerable
from evaluation.prices import MODEL_PRICES
from evaluation.run_store import (
    Answered,
    CaseResult,
    Failed,
    FailedDirectSearch,
    RetrieverName,
    Run,
)

DIRECT_SEARCH_TOP_K = 5


class Unit(Enum):
    RATIO = "割合"
    COUNT = "回数や件数"
    SECONDS = "秒"
    USD = "米ドル"


@dataclass(frozen=True)
class Metric:
    """1 つの指標の、質問 ID ごとの値。指標が当てはまらない質問は values に入れない。

    is_primary は、改善したと主張する指標（ADR 0002 の主指標）だけに付ける。
    """

    label: str
    unit: Unit
    values: dict[str, float]
    is_primary: bool = False


@dataclass(frozen=True)
class RunScore:
    metrics: tuple[Metric, ...]
    failed_question_count: int
    failed_search_count: int
    no_text_after_last_search_count: int


def score_run(run: Run) -> RunScore:
    pairs = list(zip(run.cases, run.results, strict=True))
    chats = [result.chat for result in run.results]
    return RunScore(
        metrics=(
            *_retrieval_metrics(pairs),
            *_citation_metrics(pairs, citable=run.manifest.citable_evidence),
            *_time_metrics(run.results),
            *_cost_metrics(run.results, model_name=run.manifest.model_name),
        ),
        failed_question_count=sum(isinstance(chat, Failed) for chat in chats),
        failed_search_count=sum(chat.failed_search_count for chat in chats)
        + sum(
            isinstance(search, FailedDirectSearch)
            for result in run.results
            for search in result.direct_searches
        ),
        no_text_after_last_search_count=sum(
            isinstance(chat, Answered) and not chat.text_after_last_search for chat in chats
        ),
    )


type _Pairs = Sequence[tuple[EvalCase, CaseResult]]


def _answerable(pairs: _Pairs) -> Iterator[tuple[str, Answerable, CaseResult]]:
    for case, result in pairs:
        if isinstance(case.expectation, Answerable):
            yield case.id, case.expectation, result


def _recall(groups: Sequence[EvidenceGroup], found: Iterable[UUID]) -> float:
    found_ids = frozenset(found)
    return sum(not group.isdisjoint(found_ids) for group in groups) / len(groups)


def _reciprocal_rank(groups: Sequence[EvidenceGroup], ranked: Sequence[UUID]) -> float:
    relevant = frozenset().union(*groups)
    return next((1 / rank for rank, found in enumerate(ranked, start=1) if found in relevant), 0.0)


def _retrieval_metrics(pairs: _Pairs) -> Iterator[Metric]:
    recall: dict[str, float] = {}
    for case_id, expectation, result in _answerable(pairs):
        if isinstance(result.chat, Answered):
            recall[case_id] = _recall(expectation.evidence, _searched_blocks(result.chat))
    yield Metric("根拠の再現率", Unit.RATIO, recall)

    direct_recall: dict[RetrieverName, dict[str, float]] = {"keyword": {}, "vector": {}}
    direct_rank: dict[RetrieverName, dict[str, float]] = {"keyword": {}, "vector": {}}
    for case_id, expectation, result in _answerable(pairs):
        for search in result.direct_searches:
            if isinstance(search, FailedDirectSearch):
                continue
            direct_recall[search.retriever][case_id] = _recall(
                expectation.evidence, search.block_ids
            )
            direct_rank[search.retriever][case_id] = _reciprocal_rank(
                expectation.evidence, search.block_ids
            )
    for name, values in direct_recall.items():
        yield Metric(f"検索だけの再現率@{DIRECT_SEARCH_TOP_K}({name})", Unit.RATIO, values)
    for name, values in direct_rank.items():
        yield Metric(f"検索だけの MRR({name})", Unit.RATIO, values)

    results = [result for _, result in pairs]
    yield _answered_metric(results, "検索の回数", Unit.COUNT, lambda chat: len(chat.searches))
    duplicates = {
        result.case_id: 1 - len(set(blocks)) / len(blocks)
        for result in results
        if isinstance(result.chat, Answered) and (blocks := _searched_blocks(result.chat))
    }
    yield Metric("重複の割合", Unit.RATIO, duplicates)


def _searched_blocks(chat: Answered) -> list[UUID]:
    return [block_id for search in chat.searches for block_id in search.block_ids]


def _citation_metrics(pairs: _Pairs, *, citable: frozenset[UUID]) -> Iterator[Metric]:
    precision: dict[str, float] = {}
    recall: dict[str, float] = {}
    for case_id, expectation, result in _answerable(pairs):
        if not isinstance(result.chat, Answered):
            continue
        cited = _cited_blocks(result.chat)
        if cited:
            relevant = frozenset().union(*expectation.evidence)
            precision[case_id] = sum(block_id in relevant for block_id in cited) / len(cited)
        citable_groups = [group & citable for group in expectation.evidence if group & citable]
        if citable_groups:
            recall[case_id] = _recall(citable_groups, cited)
    yield Metric("出典の適合率", Unit.RATIO, precision)
    yield Metric("出典の再現率", Unit.RATIO, recall)

    results = [result for _, result in pairs]
    yield _answered_metric(results, "申告なしの割合", Unit.RATIO, lambda chat: chat.basis is None)
    yield _answered_metric(
        results,
        "外された ID の数",
        Unit.COUNT,
        lambda chat: chat.basis.rejected_id_count if chat.basis else 0,
    )
    unanswerable = [result for case, result in pairs if isinstance(case.expectation, Unanswerable)]
    yield _answered_metric(
        unanswerable,
        "答えが無い質問に付いた出典の数",
        Unit.COUNT,
        lambda chat: len(_cited_blocks(chat)),
    )


def _cited_blocks(chat: Answered) -> tuple[UUID, ...]:
    return chat.basis.cited_block_ids if chat.basis else ()


def _time_metrics(results: Sequence[CaseResult]) -> Iterator[Metric]:
    yield _answered_metric(
        results, "画面の最初の文字まで", Unit.SECONDS, lambda chat: chat.first_text_s
    )
    yield _answered_metric(
        results,
        "回答の最初の文字まで",
        Unit.SECONDS,
        lambda chat: chat.first_answer_text_s,
        is_primary=True,
    )
    yield _answered_metric(results, "完了まで", Unit.SECONDS, lambda chat: chat.completed_s)


def _cost_metrics(results: Sequence[CaseResult], *, model_name: str) -> Iterator[Metric]:
    yield _answered_metric(
        results, "LLM への要求の回数", Unit.COUNT, lambda chat: chat.request_count
    )
    yield _answered_metric(results, "入力トークン", Unit.COUNT, lambda chat: chat.input_tokens)
    yield _answered_metric(results, "出力トークン", Unit.COUNT, lambda chat: chat.output_tokens)
    price = MODEL_PRICES.get(model_name)
    if price is None:
        yield Metric("1 質問あたりの費用", Unit.USD, {}, is_primary=True)
        return
    yield _answered_metric(
        results,
        "1 質問あたりの費用",
        Unit.USD,
        lambda chat: price.cost_usd(
            input_tokens=chat.input_tokens, output_tokens=chat.output_tokens
        ),
        is_primary=True,
    )


def _answered_metric(
    results: Iterable[CaseResult],
    label: str,
    unit: Unit,
    value_of: Callable[[Answered], float],
    *,
    is_primary: bool = False,
) -> Metric:
    return Metric(
        label,
        unit,
        {
            result.case_id: float(value_of(result.chat))
            for result in results
            if isinstance(result.chat, Answered)
        },
        is_primary,
    )
