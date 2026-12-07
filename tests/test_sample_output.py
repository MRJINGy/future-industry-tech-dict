"""sample_output 一致性回归：校验三张表的关系与计数。

运行：python -m unittest discover -s tests
依赖：pandas（requirements.txt 已含）
"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "sample_output"


def load_finalize():
    spec = importlib.util.spec_from_file_location("finalize", ROOT / "pipeline" / "07_finalize.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestDictionary(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        read = lambda name: pd.read_csv(SAMPLE / f"{name}.csv", encoding="utf-8-sig")
        cls.master = read("07_词典主表")
        cls.alias = read("07_别名映射表")
        cls.hierarchy = read("07_层级关系表")
        cls.judge = read("05_技术词判定")

    def test_counts(self) -> None:
        self.assertEqual(len(self.master), 77)
        self.assertEqual(len(self.alias), 14)
        self.assertEqual(len(self.hierarchy), 11)

    def test_judge_counts(self) -> None:
        self.assertEqual(len(self.judge), 719)
        self.assertEqual((self.judge["是否未来产业技术"] == "是").sum(), 93)

    def test_heads_unique(self) -> None:
        heads = self.master["规范词头"]
        self.assertFalse(heads.isna().any())
        self.assertEqual(len(set(heads)), len(heads))

    def test_alias_targets_exist(self) -> None:
        self.assertEqual(set(self.alias["指向词头"]) - set(self.master["规范词头"]), set())

    def test_hierarchy_targets_exist(self) -> None:
        self.assertEqual(set(self.hierarchy["上位词头"]) - set(self.master["规范词头"]), set())

    def test_alias_not_head(self) -> None:
        self.assertEqual(set(self.alias["别名"]) & set(self.master["规范词头"]), set())


class TestGuard(unittest.TestCase):
    def test_dangling_rejected(self) -> None:
        finalize = load_finalize()
        alias = [{"指向词头": "硅基材料"}]
        with self.assertRaises(SystemExit):
            finalize.check_links(alias, [], [{"规范词头": "量子计算"}])

    def test_no_dangling_passes(self) -> None:
        finalize = load_finalize()
        finalize.check_links([{"指向词头": "量子计算"}], [], [{"规范词头": "量子计算"}])


if __name__ == "__main__":
    sys.exit(unittest.main())