"""03 新词发现：相邻字对 PMI + 左右信息熵。

输入：output/01_语料段落.csv
输出：output/03_新词.csv
"""

from __future__ import annotations

import csv
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "output" / "01_语料段落.csv"
OUT = ROOT / "output" / "03_新词.csv"

TOKEN = re.compile(r"[一-鿿A-Za-z0-9]+")
STRUCT = frozenset("是的了在和与及等以为其该这那被把让向从对于由并将")
MIN_FREQ, MIN_PMI, MIN_ENTROPY, MAX_LEN = 5, 2.0, 1.4, 6
FRAGMENT = set("充分 解决 生命 高校 快速 龙头 业态 临床 提升 建设 发展 推进 加快 加强 "
               "支持 推动 完善 优化 培育 打造 构建 健全".split())


def is_fragment(term: str) -> bool:
    return term in FRAGMENT


def sentences(text: str) -> list[str]:
    return [part for part in re.split(r"(?<=[。！？；])", text) if part.strip()]


def entropy(contexts: Counter[str]) -> float:
    """左右邻接熵：按邻接出现频次计概率分布。"""
    total = sum(contexts.values())
    return -sum((n / total) * math.log2(n / total) for n in contexts.values()) if total else 0.0


def main() -> None:
    with SRC.open(encoding="utf-8-sig") as file:
        paragraphs = [(row["段落ID"], row["清洗文本"]) for row in csv.DictReader(file)]

    pair_count: dict[tuple[str, str], int] = defaultdict(int)
    char_freq: dict[str, int] = defaultdict(int)
    for _, text in paragraphs:
        for sentence in sentences(text):
            chars = [c for c in sentence if TOKEN.match(c)]
            for c in chars:
                char_freq[c] += 1
            for left, right in zip(chars, chars[1:]):
                pair_count[(left, right)] += 1

    total = sum(char_freq.values())
    qualified: set[tuple[str, str]] = set()
    for (left, right), count in pair_count.items():
        if count < MIN_FREQ or not char_freq[left] or not char_freq[right]:
            continue
        pmi = math.log2((count / total) / ((char_freq[left] / total) * (char_freq[right] / total)))
        if pmi >= MIN_PMI:
            qualified.add((left, right))

    left_contexts: dict[str, Counter[str]] = defaultdict(Counter)
    right_contexts: dict[str, Counter[str]] = defaultdict(Counter)
    for _, text in paragraphs:
        for sentence in sentences(text):
            chars = [c for c in sentence if TOKEN.match(c)]
            for left, right in zip(chars, chars[1:]):
                left_contexts[right][left] += 1
                right_contexts[left][right] += 1
    left_entropy = {c: entropy(ctx) for c, ctx in left_contexts.items()}
    right_entropy = {c: entropy(ctx) for c, ctx in right_contexts.items()}

    found: dict[str, set[str]] = defaultdict(set)
    for paragraph_id, text in paragraphs:
        for sentence in sentences(text):
            chars = [c for c in sentence if TOKEN.match(c)]
            index = 0
            while index < len(chars):
                word = chars[index]
                while (index + len(word) < len(chars) and len(word) < MAX_LEN
                       and (word[-1], chars[index + len(word)]) in qualified):
                    word += chars[index + len(word)]
                index += 1
                if (len(word) >= 2 and not (STRUCT & set(word))
                        and (left_entropy.get(word[0], 0.0) >= MIN_ENTROPY
                             or right_entropy.get(word[-1], 0.0) >= MIN_ENTROPY)):
                    found[word].add(paragraph_id)

    words = set(found)
    found = {w: ids for w, ids in found.items()
             if not any(len(o) == len(w) + 1 and w in o for o in words)}
    corpus = "\n".join(text for _, text in paragraphs)
    rows = [
        {"术语": term, "频次": corpus.count(term), "段落ID": "|".join(sorted(ids)),
         "是否碎片": "是" if is_fragment(term) else "否"}
        for term, ids in found.items()
    ]
    rows = [r for r in rows if r["频次"] >= MIN_FREQ]
    rows.sort(key=lambda r: (-r["频次"], r["术语"]))
    with OUT.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=["术语", "频次", "段落ID", "是否碎片"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"03 新词: {len(rows)}")


if __name__ == "__main__":
    main()