"""06 归一化初审：从赛道树自动建映射，输出一级+二级方向、同义合并、存疑。

输入：output/05_技术词判定.csv
输出：output/06_归一初审.csv
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "output" / "05_技术词判定.csv"
OUT = ROOT / "output" / "06_归一初审.csv"
TREE = json.loads((ROOT / "data" / "corpus" / "track_tree.json").read_text(encoding="utf-8"))

# 赛道树即权威源：一级 -> 二级
NATIONAL_L1 = set(TREE["国家六大方向"])
ANHUI_L1 = set(TREE["安徽7加N"])
NATIONAL_CHILD = {child: l1 for l1, kids in TREE["国家六大方向"].items() for child in kids}
ANHUI_CHILD = {child: l1 for l1, kids in TREE["安徽7加N"].items() for child in kids}
SPLIT = re.compile(r"[/|>\-]")

RULES = ROOT / "data" / "seed" / "normalize_rules.csv"


def load_rules(stage: str) -> dict[str, tuple[str, str]]:
    if not RULES.exists():
        return {}
    with RULES.open(encoding="utf-8-sig") as file:
        return {row["术语"]: (row["标准词"], row["关系"])
                for row in csv.DictReader(file) if row["阶段"] == stage}


SYNONYM = load_rules("06")


def split_dir(value: str) -> list[str]:
    return [part.strip() for part in SPLIT.split(str(value or "")) if part.strip()]


def to_l1(value: str, allowed: set, child: dict) -> str:
    out = []
    for part in split_dir(value):
        if part in allowed:
            out.append(part)
        elif part in child:
            out.append(child[part])
    return "|".join(dict.fromkeys(out))


def to_l2(value: str, child: dict) -> str:
    return "|".join(dict.fromkeys(part for part in split_dir(value) if part in child))


def main() -> None:
    data = pd.read_csv(SRC, encoding="utf-8-sig")
    data = data[data["是否未来产业技术"] == "是"]
    rows = []
    for _, row in data.iterrows():
        term = row["术语"]
        national = "" if pd.isna(row["国家方向"]) else row["国家方向"]
        anhui = "" if pd.isna(row["安徽方向"]) else row["安徽方向"]
        head, relation, verdict, reason = term, "词头", "保留", ""
        if term in SYNONYM:
            head, relation = SYNONYM[term]
            verdict, reason = f"合并到{head}", relation
        elif float(row["置信度"]) < 0.7:
            verdict, relation, reason = "存疑", "存疑", "置信度<0.7"
        rows.append({
            "术语": term,
            "原国家方向": national,
            "原安徽方向": anhui,
            "初审国家方向": to_l1(national, NATIONAL_L1, NATIONAL_CHILD),
            "初审安徽方向": to_l1(anhui, ANHUI_L1, ANHUI_CHILD),
            "国家二级方向": to_l2(national, NATIONAL_CHILD),
            "安徽二级方向": to_l2(anhui, ANHUI_CHILD),
            "关系": relation,
            "同义词头": head,
            "初审结论": verdict,
            "初审理由": reason,
            "置信度": row["置信度"],
            "来源": row["来源"],
            "首个段落ID": row["首个段落ID"],
            "理由": row["理由"],
            "人工结论": "",
            "人工方向": "",
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"06 归一初审: {len(df)} 行；国家二级覆盖 {len(NATIONAL_CHILD)}，安徽二级覆盖 {len(ANHUI_CHILD)}")


if __name__ == "__main__":
    main()