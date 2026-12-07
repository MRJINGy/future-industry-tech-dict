"""不依赖文件与界面的候选合并规则。"""

from __future__ import annotations

from collections import defaultdict

from core.models import CandidateMethod, CandidateTerm

_CANDIDATE_METHOD_ORDER = (
    CandidateMethod.DICTIONARY,
    CandidateMethod.STATISTICAL,
    CandidateMethod.EXTENSION,
)


def merge_candidates(candidates: tuple[CandidateTerm, ...]) -> tuple[CandidateTerm, ...]:
    """按“候选词 + 段落”合并多路结果，输出与输入顺序无关。"""
    groups: dict[tuple[str, str], list[CandidateTerm]] = defaultdict(list)
    for candidate in candidates:
        groups[(candidate.candidate_term, candidate.paragraph_id)].append(candidate)

    merged = [
        _merge_group(key, items)
        for key, items in sorted(groups.items(), key=lambda item: item[0])
    ]
    return tuple(merged)


def _merge_group(
    key: tuple[str, str], items: list[CandidateTerm]
) -> CandidateTerm:
    term, paragraph_id = key
    methods = frozenset(
        method for item in items for method in item.candidate_method
    )
    notes = sorted(
        {
            part
            for item in items
            if item.note
            for part in item.note.split("|")
            if part.strip()
        }
    )
    return CandidateTerm(
        candidate_id=_candidate_id(term, paragraph_id, methods),
        candidate_term=term,
        paragraph_id=paragraph_id,
        candidate_method=methods,
        note="|".join(notes) if notes else None,
    )


def _candidate_id(
    term: str, paragraph_id: str, methods: frozenset[CandidateMethod]
) -> str:
    ordered = "|".join(
        method.value for method in _CANDIDATE_METHOD_ORDER if method in methods
    )
    return f"{paragraph_id}::{term}::{ordered}"