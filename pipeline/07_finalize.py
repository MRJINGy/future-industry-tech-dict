"""07 词典定稿：剔除存疑、下位合并，输出主表/别名/层级/日志/未决。

输入：output/06_归一初审.csv（人工结论/人工方向可覆盖初审结论）
输出：output/07_词典主表.csv 等
"""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "output" / "06_归一初审.csv"
OUT = ROOT / "output"

RULES = ROOT / "data" / "seed" / "normalize_rules.csv"


def load_rules(stage: str) -> dict[str, tuple[str, str]]:
    if not RULES.exists():
        return {}
    with RULES.open(encoding="utf-8-sig") as file:
        return {row["术语"]: (row["标准词"], row["关系"])
                for row in csv.DictReader(file) if row["阶段"] == stage}


MERGE = load_rules("07")
ANHUI_N_SCOPE = "第三代半导体|先进装备制造|区块链|元宇宙"


def n_scope(value: str) -> str:
    """安徽方向含 N 时，返回 N 类覆盖的领域；否则为空。"""
    return ANHUI_N_SCOPE if value and "N" in value.split("|") else ""


def write(df: pd.DataFrame, name: str) -> None:
    df.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    df.to_excel(OUT / f"{name}.xlsx", index=False, engine="xlsxwriter")
    print(f"{name}: {len(df)}")


def final_verdict(row) -> str:
    """人工结论优先，其次初审结论。"""
    manual = row["人工结论"]
    if not pd.isna(manual) and str(manual).strip():
        return str(manual).strip()
    return row["初审结论"]


def keeps(verdict: str) -> bool:
    return verdict not in ("存疑", "剔除") and not verdict.startswith("合并到")


def check_links(alias: list, hierarchy: list, master: list) -> None:
    """校验别名与层级的上位词头都在主表中，悬空则拒绝写入。"""
    heads = {row["规范词头"] for row in master}
    missing = {a["指向词头"] for a in alias} | {h["上位词头"] for h in hierarchy}
    if missing - heads:
        raise SystemExit(f"07 悬空指向，未写入：{sorted(missing - heads)}")


def main() -> None:
    data = pd.read_csv(SRC, encoding="utf-8-sig")
    verdicts = {row["术语"]: final_verdict(row) for _, row in data.iterrows()}
    # 会成为主表词头的词：保留且本身不再并出；合并目标缺失时自身保留为词头
    native = {term for term, verdict in verdicts.items() if keeps(verdict) and term not in MERGE}
    heads = native | {term for term in MERGE
                      if term in verdicts and keeps(verdicts[term]) and MERGE[term][0] not in native}

    master, alias, hierarchy, log, issues = [], [], [], [], []
    term_no = 0
    for _, row in data.iterrows():
        term = row["术语"]
        verdict = verdicts[term]
        national = "" if pd.isna(row["初审国家方向"]) else row["初审国家方向"]
        anhui = "" if pd.isna(row["初审安徽方向"]) else row["初审安徽方向"]
        para = "" if pd.isna(row["首个段落ID"]) else row["首个段落ID"]

        if verdict == "存疑" or verdict == "剔除":
            issues.append({"术语": term, "问题": "存疑/剔除", "上下文": row["初审理由"],
                           "状态": "已剔除", "负责人": "待人工"})
            log.append({"术语": term, "决策": "剔除", "依据": row["初审理由"],
                        "方式": "规则归一", "执行者": "AI"})
            continue
        if verdict.startswith("合并到"):
            head = verdict.replace("合并到", "")
            alias.append({"别名": term, "别名类型": "同义/前缀", "指向词头": head, "关系": "完全等价"})
            log.append({"术语": term, "决策": "合并", "依据": row["初审理由"], "方式": "规则", "执行者": "AI"})
            continue
        if term in MERGE and MERGE[term][0] in heads:
            head, relation = MERGE[term]
            alias.append({"别名": term, "别名类型": "下位/近义", "指向词头": head, "关系": relation})
            hierarchy.append({"上位词头": head, "下位词头": term, "关系": "上下位", "说明": relation})
            log.append({"术语": term, "决策": "合并", "依据": f"并入 {head}", "方式": "规则", "执行者": "AI"})
            continue
        if term in MERGE:
            log.append({"术语": term, "决策": "保留", "依据": f"上位词头 {MERGE[term][0]} 未进入定稿",
                        "方式": "规则", "执行者": "AI"})

        term_no += 1
        level = "国家" if para.startswith("N") else "省" if para.startswith("P") else ""
        master.append({"词条ID": f"T{term_no:04d}", "规范词头": term, "义项ID": f"{term}-1",
                       "国家一级方向": national, "安徽一级方向": anhui,
                       "国家二级方向": row.get("国家二级方向", ""),
                       "安徽二级方向": row.get("安徽二级方向", ""),
                       "N覆盖领域": n_scope(anhui),
                       "来源": row["来源"], "来源层级": level, "出处段落": para,
                       "判定方式": "LLM判定+规则归一", "人工复核": "未复核",
                       "置信度": row["置信度"]})

    check_links(alias, hierarchy, master)
    write(pd.DataFrame(master), "07_词典主表")
    write(pd.DataFrame(alias), "07_别名映射表")
    write(pd.DataFrame(hierarchy), "07_层级关系表")
    write(pd.DataFrame(log), "07_消歧日志")
    write(pd.DataFrame(issues), "07_未决问题")


if __name__ == "__main__":
    main()