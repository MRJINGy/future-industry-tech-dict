"""按序运行 01→07，遇错即停。参数原样透传（如 --offline）。

需同一环境已安装 requirements.txt 全部依赖；--offline 时 05 不调用 LLM。
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PIPELINE = Path(__file__).resolve().parent
STEPS = ["01_ingest.py", "02_candidates.py", "03_newword.py", "04_filter_rules.py",
         "05_judge_llm.py", "06_normalize.py", "07_finalize.py"]


def main() -> None:
    args = sys.argv[1:]
    env = {**os.environ, "PYTHONUTF8": "1"}  # Windows 控制台默认编码不支持中文进度输出
    for step in STEPS:
        print(f"\n=== {step} ===", flush=True)
        subprocess.run([sys.executable, str(PIPELINE / step), *args], check=True, env=env)


if __name__ == "__main__":
    main()