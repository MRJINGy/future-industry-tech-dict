"""词典候选：种子词及变体对政策段落的匹配。"""

from __future__ import annotations

from dataclasses import dataclass

from core.models import (
    CandidateMethod,
    CandidateTerm,
    PolicyParagraph,
    SeedTerm,
)


@dataclass(frozen=True, slots=True)
class DictionaryCandidateOptions:
    min_term_length: int = 2
    longest_match: bool = True


def build_dictionary_candidates(
    paragraphs: tuple[PolicyParagraph, ...],
    seeds: tuple[SeedTerm, ...],
    options: DictionaryCandidateOptions = DictionaryCandidateOptions(),
) -> tuple[CandidateTerm, ...]:
    """按段落顺序生成词典候选；变体命中记录规范词及命中变体到 note。"""
    candidates: list[CandidateTerm] = []
    for paragraph in sorted(paragraphs, key=lambda item: item.paragraph_id):
        canonical_by_variant = {
            variant: seed.term
            for seed in seeds
            for variant in seed.variants
        }
        covered_spans: list[tuple[int, int]] = []
        hits: dict[str, list[str]] = {}
        for term in _sorted_match_terms(seeds):
            if len(term) < options.min_term_length:
                continue
            canonical = canonical_by_variant.get(term, term)
            if options.longest_match:
                spans = _uncovered_spans(paragraph.paragraph_text, term, covered_spans)
                if not spans:
                    continue
                covered_spans.extend(spans)
            elif term not in paragraph.paragraph_text:
                continue
            if term != canonical:
                hits.setdefault(canonical, []).append(term)
            else:
                hits.setdefault(canonical, [])
        for canonical, variants in hits.items():
            candidates.append(
                CandidateTerm(
                    candidate_id=f"DICT-{paragraph.paragraph_id}-{canonical}",
                    candidate_term=canonical,
                    paragraph_id=paragraph.paragraph_id,
                    candidate_method=frozenset({CandidateMethod.DICTIONARY}),
                    note="|".join(variants) if variants else None,
                )
            )
    return tuple(candidates)


def _sorted_match_terms(seeds: tuple[SeedTerm, ...]) -> tuple[str, ...]:
    terms = {seed.term for seed in seeds}
    terms.update(variant for seed in seeds for variant in seed.variants)
    return tuple(sorted(terms, key=lambda item: (-len(item), item)))


def _uncovered_spans(
    text: str,
    term: str,
    covered: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """返回不与已覆盖区间重叠的命中区间；重叠的短词命中视为被长词覆盖。"""
    spans: list[tuple[int, int]] = []
    start = text.find(term)
    while start != -1:
        end = start + len(term)
        if not any(begin < end and start < finish for begin, finish in covered):
            spans.append((start, end))
        start = text.find(term, start + 1)
    return spans
