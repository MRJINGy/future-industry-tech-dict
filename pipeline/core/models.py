"""跨模块不可变数据契约。

只表达数据形状，不承载业务校验。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class CandidateMethod(StrEnum):
    DICTIONARY = "dictionary"
    STATISTICAL = "statistical"
    EXTENSION = "extension"


@dataclass(frozen=True, slots=True)
class PolicyParagraph:
    paragraph_id: str
    policy_name: str
    paragraph_text: str
    direction_tag: str | None = None


@dataclass(frozen=True, slots=True)
class SeedTerm:
    term: str
    variants: tuple[str, ...] = ()
    source: str | None = None
    note: str | None = None


@dataclass(frozen=True, slots=True)
class CandidateTerm:
    candidate_id: str
    candidate_term: str
    paragraph_id: str
    candidate_method: frozenset[CandidateMethod]
    note: str | None = None