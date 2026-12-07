"""08 质量抽检：生成人工抽检表；读回标注后计算 Cohen's Kappa。

用法：
  python pipeline/08_quality_check.py            # 生成 15% 抽样表
  python pipeline/08_quality_check.py --kappa    # 读回人工结论，算 Kappa
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "output" / "05_技术词判定.csv"
SAMPLE = ROOT / "output" / "08_人工抽检表.csv"
RATIO = 0.15


def make_sample() -> None:
    data = pd.read_csv(SRC, encoding="utf-8-sig")
    sample = data.sample(frac=RATIO, random_state=42).copy()
    for col in ("A结论", "B结论", "仲裁结论", "人工备注"):
        sample[col] = ""
    cols = ["术语", "是否未来产业技术", "国家方向", "安徽方向", "置信度", "理由",
            "A结论", "B结论", "仲裁结论", "人工备注", "上下文"]
    sample[cols].to_csv(SAMPLE, index=False, encoding="utf-8-sig")
    print(f"08 抽检表: {len(sample)} 条（{RATIO:.0%}），A/B 各自独立填『是/否』，分歧填仲裁结论")


def _label(series: pd.Series) -> pd.Series:
    """只保留 是/否 两种有效标签，其余置空。"""
    return series.where(series.isin(["是", "否"]))


def kappa() -> None:
    data = pd.read_csv(SAMPLE, encoding="utf-8-sig")
    a, b = _label(data["A结论"]), _label(data["B结论"])
    both = data[a.notna() & b.notna()]
    if len(both) >= 2:
        agree = (both["A结论"] == both["B结论"]).mean()
        print(f"标注者间: {len(both)} 条，一致率 {agree:.1%}，"
              f"Kappa {cohen_kappa_score(both['A结论'], both['B结论']):.3f}")
    else:
        print("标注者间: 有效双标不足 2 条，跳过")

    gold = _label(data["仲裁结论"])
    gold = gold.where(gold.notna(), a.where(a == b))  # 未仲裁且两人一致时按该结论
    model = _label(data["是否未来产业技术"])
    valid = data[gold.notna() & model.notna()]
    if len(valid) < 2:
        print("模型 vs 金标准: 有效条目不足 2 条，跳过")
        return
    agree = (valid["是否未来产业技术"] == gold[valid.index]).mean()
    print(f"模型 vs 金标准: {len(valid)} 条，一致率 {agree:.1%}，"
          f"Kappa {cohen_kappa_score(valid['是否未来产业技术'], gold[valid.index]):.3f}")
    print("Kappa 参考（Landis & Koch）：0.61–0.80 可接受，<0.61 需修订判据与提示词")


if __name__ == "__main__":
    if "--kappa" in sys.argv:
        kappa()
    else:
        make_sample()