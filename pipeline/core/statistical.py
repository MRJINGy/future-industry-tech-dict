"""统计关键词候选：固定分词与 TF-IDF。"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import jieba
import jieba.posseg as posseg
from sklearn.feature_extraction.text import TfidfVectorizer

from core.lexicon import TFIDF_FEATURE_TERMS
from core.models import (
    CandidateMethod,
    CandidateTerm,
    PolicyParagraph,
)

jieba.setLogLevel(logging.ERROR)

_VALID_TERM_PATTERN = re.compile(r"^[\u4e00-\u9fffA-Za-z][\u4e00-\u9fffA-Za-z0-9+.-]*$")
_UNPROTECTED_ABBREVIATION_PATTERN = re.compile(r"^[A-Z]{2,5}$")
_ALLOWED_POS_PREFIXES = ("n", "nr", "ns", "nt", "nz", "vn", "eng")


@dataclass(frozen=True, slots=True)
class StatisticalCandidateOptions:
    custom_words: tuple[str, ...] = ()
    stopwords: frozenset[str] = frozenset()
    top_k_per_paragraph: int = 10
    min_term_length: int = 2

    def __post_init__(self) -> None:
        if self.top_k_per_paragraph <= 0:
            raise ValueError("top_k_per_paragraph 必须大于 0")
        if self.min_term_length <= 0:
            raise ValueError("min_term_length 必须大于 0")


def build_statistical_candidates(
    paragraphs: tuple[PolicyParagraph, ...],
    options: StatisticalCandidateOptions = StatisticalCandidateOptions(),
) -> tuple[CandidateTerm, ...]:
    """按段落生成 TF-IDF 关键词候选，输出顺序固定。"""
    if not paragraphs:
        return ()

    ordered = tuple(sorted(paragraphs, key=lambda item: item.paragraph_id))
    protected_terms = frozenset(
        word for word in options.custom_words if word.strip()
    )
    for term in protected_terms:
        jieba.add_word(term)
    tokenized = tuple(
        _tokenize(
            paragraph.paragraph_text,
            options.stopwords,
            protected_terms,
        )
        for paragraph in ordered
    )
    if not any(tokenized):
        return ()

    vectorizer = TfidfVectorizer(
        tokenizer=_identity,
        token_pattern=None,
        lowercase=False,
        binary=True,
        min_df=1,
        norm="l2",
        smooth_idf=True,
        sublinear_tf=False,
    )
    try:
        matrix = vectorizer.fit_transform(tokenized)
    except ValueError:
        return ()

    feature_names = vectorizer.get_feature_names_out()
    candidates: list[CandidateTerm] = []
    for row_index, paragraph in enumerate(ordered):
        row = matrix.getrow(row_index)
        ranked = sorted(
            (
                (round(float(weight), 10), feature_names[column])
                for column, weight in zip(row.indices, row.data, strict=True)
                if len(feature_names[column]) >= options.min_term_length
                and feature_names[column] not in options.stopwords
                and feature_names[column].lower() not in TFIDF_FEATURE_TERMS
                and _is_quality_term(feature_names[column], protected_terms)
                and not _is_protected_fragment(feature_names[column], protected_terms)
            ),
            key=lambda item: (-item[0], item[1]),
        )
        for _, term in ranked[: options.top_k_per_paragraph]:
            candidates.append(
                CandidateTerm(
                    candidate_id=f"STAT-{paragraph.paragraph_id}-{term}",
                    candidate_term=term,
                    paragraph_id=paragraph.paragraph_id,
                    candidate_method=frozenset({CandidateMethod.STATISTICAL}),
                )
            )
    return tuple(candidates)


def _tokenize(
    text: str,
    stopwords: frozenset[str],
    protected_terms: frozenset[str],
) -> list[str]:
    tokens = [
        token
        for token, flag in posseg.lcut(text)
        if token.strip()
        and token not in stopwords
        and flag.startswith(_ALLOWED_POS_PREFIXES)
        and token not in {"、", "，", "。", "；", "：", "（", "）", "“", "”"}
    ]
    tokens.extend(term for term in protected_terms if term in text)
    return sorted(tokens)


def _is_protected_fragment(
    term: str,
    protected_terms: frozenset[str],
) -> bool:
    return any(
        term != protected and term in protected
        for protected in protected_terms
    )


def _is_quality_term(term: str, protected_terms: frozenset[str]) -> bool:
    if not _VALID_TERM_PATTERN.fullmatch(term):
        return False
    if (
        term not in protected_terms
        and _UNPROTECTED_ABBREVIATION_PATTERN.fullmatch(term)
    ):
        return False
    return True


def _identity(tokens: list[str]) -> list[str]:
    return tokens
