"""04 规则过滤：词性 + 泛词/制度词 + 长度，输出进入 LLM 的候选。

输入：output/02_候选词.csv、output/01_语料段落.csv
输出：output/04_候选词判定.csv
"""

from __future__ import annotations

import csv
import logging
import sys
from pathlib import Path

import jieba
import jieba.posseg as pseg

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.lexicon import GENERIC_POLICY_TERMS, INSTITUTION_TERMS  # noqa: E402

jieba.setLogLevel(logging.ERROR)

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "output" / "02_候选词.csv"
CORPUS = ROOT / "output" / "01_语料段落.csv"
OUT = ROOT / "output" / "04_候选词判定.csv"

KEEP_POS = {"n", "nr", "ns", "nt", "nz", "vn", "eng", "j"}
FIELDS = ["术语", "来源", "段落数", "判定", "理由", "首个段落ID", "上下文"]


def pos_ok(term: str) -> bool:
    tags = [pair.flag for pair in pseg.cut(term) if pair.word.strip()]
    return bool(tags) and all(tag in KEEP_POS or tag.startswith("n") for tag in tags)


def main() -> None:
    context = {}
    with CORPUS.open(encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            context[row["段落ID"]] = row["清洗文本"][:300]

    rows = []
    with SRC.open(encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            term = row["术语"]
            reason = ""
            if len(term) < 2:
                decision, reason = "剔除", "长度不足"
            elif len(term) > 12:
                decision, reason = "剔除", "长度异常"
            elif term.isdigit():
                decision, reason = "剔除", "纯数字"
            elif term in GENERIC_POLICY_TERMS:
                decision, reason = "剔除", "泛概念/公文词"
            elif term in INSTITUTION_TERMS:
                decision, reason = "剔除", "制度/载体词"
            elif "dictionary" in row["来源"]:
                decision = "进入LLM判定"  # 专家种子词不做词性过滤，避免误杀复合词
            elif not pos_ok(term):
                decision, reason = "剔除", "非名词性"
            else:
                decision = "进入LLM判定"
            first = row["段落ID"].split("|")[0] if row["段落ID"] else ""
            rows.append({"术语": term, "来源": row["来源"], "段落数": row["段落数"],
                         "判定": decision, "理由": reason, "首个段落ID": first,
                         "上下文": context.get(first, "")})

    with OUT.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    passed = sum(1 for r in rows if r["判定"] == "进入LLM判定")
    print(f"04 候选判定: {len(rows)} 条，通过 {passed}")


if __name__ == "__main__":
    main()