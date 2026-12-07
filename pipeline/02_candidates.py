"""02 候选抽取：01 语料 + 种子词 → output/02_候选词.csv。

自包含：词典匹配（规则）+ TF-IDF（统计），模块在 pipeline/core/。
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.candidates import merge_candidates  # noqa: E402
from core.dictionary_matching import build_dictionary_candidates  # noqa: E402
from core.lexicon import STOPWORDS  # noqa: E402
from core.models import PolicyParagraph, SeedTerm  # noqa: E402
from core.statistical import StatisticalCandidateOptions, build_statistical_candidates  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "output" / "01_语料段落.csv"
SEED = ROOT / "data" / "seed" / "seed_dict.csv"
OUT = ROOT / "output" / "02_候选词.csv"
FIELDS = ["术语", "来源", "段落数", "段落ID"]


def main() -> None:
    with SRC.open(encoding="utf-8-sig") as file:
        paragraphs = tuple(
            PolicyParagraph(row["段落ID"], row["政策名"], row["原文"], row["方向"])
            for row in csv.DictReader(file)
        )
    seeds = []
    with SEED.open(encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            variants = tuple(v for v in row.get("variants", "").split("|") if v)
            seeds.append(SeedTerm(row["term"], variants, row.get("source")))
    seeds = tuple(seeds)

    dictionary = build_dictionary_candidates(paragraphs, seeds)
    statistical = build_statistical_candidates(
        paragraphs, StatisticalCandidateOptions(
            top_k_per_paragraph=3, min_term_length=2, stopwords=STOPWORDS
        )
    )
    merged = merge_candidates(dictionary + statistical)

    agg: dict[str, dict] = defaultdict(lambda: {"paragraphs": set(), "methods": set()})
    for candidate in merged:
        item = agg[candidate.candidate_term]
        item["paragraphs"].add(candidate.paragraph_id)
        item["methods"].update(method.value for method in candidate.candidate_method)
    rows = [
        {"术语": term, "来源": "|".join(sorted(data["methods"])),
         "段落数": len(data["paragraphs"]), "段落ID": "|".join(sorted(data["paragraphs"]))}
        for term, data in sorted(agg.items(), key=lambda pair: (-len(pair[1]["paragraphs"]), pair[0]))
    ]
    with OUT.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"02 候选词: {len(merged)} 条 → 去重 {len(rows)}")


if __name__ == "__main__":
    main()