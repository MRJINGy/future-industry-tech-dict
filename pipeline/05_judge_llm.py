"""05 LLM 判定：技术词 + 赛道归属。

输入：output/04_候选词判定.csv、output/02_候选词.csv、output/03_新词.csv、output/01_语料段落.csv
输出：output/05_技术词判定.csv、output/05_判定审计.csv
需 .env：DEEPSEEK_API_KEY / LLM_BASE_URL / LLM_MODEL_NAME
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.lexicon import GENERIC_POLICY_TERMS as GENERIC  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / "data" / ".env"
SRC = ROOT / "output" / "04_候选词判定.csv"
CANDS = ROOT / "output" / "02_候选词.csv"
NEW = ROOT / "output" / "03_新词.csv"
CORPUS = ROOT / "output" / "01_语料段落.csv"
OUT = ROOT / "output" / "05_技术词判定.csv"
AUDIT = ROOT / "output" / "05_判定审计.csv"
CACHE = ROOT / "output" / "cache_judge"
REPLAY = ROOT / "sample_output" / "05_技术词判定.csv"
REPLAY_AUDIT = ROOT / "sample_output" / "05_判定审计.csv"
TREE = json.loads((ROOT / "data" / "corpus" / "track_tree.json").read_text(encoding="utf-8"))

PROMPT_VERSION = "tech-judge-v2"
UNJUDGED = ROOT / "output" / "05_未判定召回池.csv"
TOP_N = 400
TRACK_TERMS = {
    term
    for group in list(TREE["国家六大方向"].values()) + list(TREE["安徽7加N"].values())
    for term in group
}
TECH_KW = ("技术", "攻关", "突破", "研发", "创新", "研究", "开发", "产业化", "关键", "培育")
CLUES = ("技术", "材料", "器件", "系统", "机器人", "量子", "生物", "能源", "芯片", "卫星",
         "储能", "氢能", "脑机", "无人", "大模型", "聚变", "灵巧", "传感", "光电", "通信",
         "网络", "计算", "制造", "装备", "航空", "航天", "船舶", "医药", "基因", "细胞",
         "疫苗", "光伏", "风电", "核电", "电池", "半导体", "激光", "显示", "电子", "软件",
         "数据", "智能")
FIELDS = ["术语", "是否未来产业技术", "国家方向", "安徽方向", "置信度", "理由", "来源", "段落数", "首个段落ID", "上下文"]

def flatten(value) -> list[str]:
    """把 LLM 可能返回的嵌套列表/字符串统一为字符串列表。"""
    if not value:
        return []
    if isinstance(value, str):
        return [value]
    result = []
    for item in value:
        if isinstance(item, (list, tuple)):
            result.extend(flatten(item))
        else:
            result.append(str(item))
    return result


def load_env() -> dict[str, str]:
    data = {}
    for path in (ENV,):
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if "=" in line and not line.startswith("#") and not data.get(line.split("=", 1)[0].strip()):
                    key, value = line.split("=", 1)
                    data[key.strip()] = value.strip()
    return data


CFG = load_env()
BASE = CFG.get("LLM_BASE_URL", "https://api.deepseek.com").rstrip("/")
KEY = CFG.get("DEEPSEEK_API_KEY", "")
MODEL = CFG.get("LLM_MODEL_NAME", "deepseek-flash")
CACHE.mkdir(parents=True, exist_ok=True)


PROMPT_FILE = ROOT / "prompts" / "tech_judge_v2.txt"
PROMPT_TEMPLATE = PROMPT_FILE.read_text(encoding="utf-8").rstrip("\n")
PROMPT_HASH = hashlib.sha256(PROMPT_TEMPLATE.encode("utf-8")).hexdigest()[:16]
RETRY_HINT = "这是二次判定：请复核证据，倾向给出是或否；仅证据确实不足才判存疑。"


def build_prompt(term: str, context: str, retry: bool = False) -> str:
    tree = json.dumps(TREE, ensure_ascii=False, indent=1)
    return (PROMPT_TEMPLATE
            .replace("{{TREE}}", tree)
            .replace("{{TERM}}", term)
            .replace("{{CONTEXT}}", context)
            .replace("{{RETRY_HINT}}", RETRY_HINT if retry else ""))


def judge(term: str, context: str, retry: bool = False) -> dict:
    # 缓存键包含模型与端点：换模型后不得复用旧模型的判定结果
    key = "|".join((PROMPT_VERSION, PROMPT_HASH, MODEL, BASE, "-retry" if retry else "")) + term + context
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    cache_file = CACHE / f"{digest}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))
    response = httpx.post(
        f"{BASE}/chat/completions",
        headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
        json={"model": MODEL,
              "messages": [{"role": "user", "content": build_prompt(term, context, retry)}],
              "temperature": 0, "response_format": {"type": "json_object"}},
        timeout=60,
    )
    response.raise_for_status()
    data = json.loads(response.json()["choices"][0]["message"]["content"])
    cache_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


def replay() -> None:
    """离线回放：复用 sample_output 中记录的判定结果，不调用 LLM。"""
    for src, dst in ((REPLAY, OUT), (REPLAY_AUDIT, AUDIT)):
        if not src.exists():
            raise SystemExit(f"缺少回放样本：{src.relative_to(ROOT)}")
        shutil.copyfile(src, dst)
    print(f"05 离线回放完成：{REPLAY.relative_to(ROOT)}（未调用 LLM）")


def main() -> None:
    if "--offline" in sys.argv:
        replay()
        return
    if not KEY:
        raise SystemExit("缺少 DEEPSEEK_API_KEY，请在 data/.env 配置")

    corpus = {}
    with CORPUS.open(encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            corpus[row["段落ID"]] = row["清洗文本"]

    known = set()
    para_map = {}
    with CANDS.open(encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            known.add(row["术语"])
            para_map[row["术语"]] = row["段落ID"].split("|")

    def relevance(row: dict) -> tuple:
        term = row["术语"]
        hit = sum(1 for t in TRACK_TERMS if t in term or (len(term) >= 2 and term in t))
        return (hit, int(row["段落数"] or 0), len(term))

    # 判定集：03 独有新词 + 04 词典源 + 04 统计 Top N
    selected = {}
    with NEW.open(encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            term = row["术语"]
            if term in known or row.get("是否碎片") == "是":
                continue
            if len(term) < 3 or not any(c in term for c in CLUES) or term in GENERIC:
                continue
            selected[term] = {"术语": term, "来源": "新词增量", "段落数": row["频次"],
                              "首个段落ID": row["段落ID"].split("|")[0]}

    stat_pool = []
    with SRC.open(encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            if row["判定"] != "进入LLM判定":
                continue
            term = row["术语"]
            if "dictionary" in row["来源"]:
                selected[term] = row
            else:
                stat_pool.append(row)
    stat_pool.sort(key=relevance, reverse=True)
    for row in stat_pool[:TOP_N]:
        selected.setdefault(row["术语"], row)
    unjudged = stat_pool[TOP_N:]

    def process(row: dict):
        term = row["术语"]
        paragraphs = para_map.get(term, [row["首个段落ID"]] if row.get("首个段落ID") else [])
        scored = sorted(
            ((sum(1 for k in TECH_KW if k in corpus.get(p, "")), p) for p in paragraphs),
            reverse=True,
        )
        context = "\n".join(corpus[p][:300] for _, p in scored if corpus.get(p))[:900]
        verdict, error_text = None, ""
        for attempt in range(2):
            try:
                verdict = judge(term, context)
                error_text = ""
                break
            except Exception as error:  # noqa: BLE001
                error_text = f"{type(error).__name__}: {error}"[:200]
                time.sleep(1 + attempt)
        if verdict is None:
            verdict = {"is_tech": "存疑", "national": [], "anhui": [], "confidence": 0, "reason": ""}
            outcome = "error"
        else:
            if verdict.get("is_tech") == "存疑":
                try:
                    second = judge(term, context, retry=True)
                    if second.get("is_tech") in ("是", "否"):
                        verdict = second
                except Exception as error:  # noqa: BLE001
                    error_text = f"二次判定失败 {type(error).__name__}: {error}"[:200]
            outcome = "ok"
        return row, term, context, verdict, outcome, error_text

    results, audit = [], []
    items = list(selected.values())
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(process, row) for row in items]
        for index, future in enumerate(futures, start=1):
            row, term, context, verdict, outcome, error_text = future.result()
            results.append({"术语": term, "是否未来产业技术": verdict.get("is_tech", "存疑"),
                            "国家方向": "|".join(flatten(verdict.get("national", []))),
                            "安徽方向": "|".join(flatten(verdict.get("anhui", []))),
                            "置信度": verdict.get("confidence", ""), "理由": verdict.get("reason", ""),
                            "来源": row.get("来源", ""), "段落数": row.get("段落数", ""),
                            "首个段落ID": row.get("首个段落ID", ""), "上下文": context})
            audit.append({"时间": datetime.now().isoformat(timespec="seconds"), "术语": term,
                          "模型": MODEL, "提示版本": PROMPT_VERSION, "提示哈希": PROMPT_HASH,
                          "结果": outcome, "错误": error_text})
            print(f"{index}/{len(futures)} {term} -> {verdict.get('is_tech')}", flush=True)

    with OUT.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(results)
    with AUDIT.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=["时间", "术语", "模型", "提示版本", "提示哈希", "结果", "错误"])
        writer.writeheader()
        writer.writerows(audit)
    with UNJUDGED.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=["术语", "来源", "段落数", "原因"])
        writer.writeheader()
        writer.writerows({"术语": r["术语"], "来源": r["来源"], "段落数": r["段落数"],
                          "原因": "召回池·未判定"} for r in unjudged)
    failed = sum(1 for row in audit if row["结果"] != "ok")
    print(f"05 技术词判定: {len(results)}，未判定召回池: {len(unjudged)}，失败: {failed}")
    if failed:
        raise SystemExit(f"05 有 {failed} 条判定失败，详见 {AUDIT.name}；"
                         "修复后重跑，成功项命中缓存不会重复计费")


if __name__ == "__main__":
    main()