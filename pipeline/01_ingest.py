"""01 语料入库：data/corpus 政策 md → output/01_语料段落.csv + data/seed/seed_dict.csv。

- 标题行识别为章节路径，不单独成段
- 正文按句切、超长再按逗号切，不切断句
- 短段合并到相邻段；清洗文本去重
- 保留英文与中文间空格（只折叠连续空白）
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "corpus"
INDEX = CORPUS / "corpus_index.csv"
OUT = ROOT / "output" / "01_语料段落.csv"
SEED_BASE = ROOT / "data" / "seed" / "seed_base.csv"
SEED_OUT = ROOT / "data" / "seed" / "seed_dict.csv"
FIELDS = ["段落ID", "政策名", "原文", "清洗文本", "方向", "章节路径"]

MARK = re.compile(
    r"(?=(?:[一二三四五六七八九十]+、|（[一二三四五六七八九十]+）|——|专栏\s*[0-9]+|[0-9]+[．.]))"
)
H1 = re.compile(r"^[一二三四五六七八九十]+、")
H2 = re.compile(r"^（[一二三四五六七八九十]+）")
H3 = re.compile(r"^[0-9]+[．.]")
COL = re.compile(r"^专栏\s*[0-9]+")
RESP = re.compile(r"（责任单位：[^）]*）")
SENT_MARK = re.compile(r"[。！？]")
DIGIT_RATIO = 0.4


def is_table_like(text: str) -> bool:
    """数字占比过高且无句末标点，判为指标表格串，不作正文。"""
    if not text or SENT_MARK.search(text):
        return False
    return sum(ch.isdigit() for ch in text) / len(text) > DIGIT_RATIO


def parse_front(text: str) -> tuple[dict, str]:
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text
    meta = {}
    for line in parts[1].splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
    return meta, parts[2]


def is_heading(line: str) -> bool:
    return bool(H1.match(line) or H2.match(line) or H3.match(line) or COL.match(line)) \
        and len(line) <= 40 and not re.search(r"[，。；：]", line)


def update_heading(state: dict, line: str) -> None:
    if H1.match(line):
        state.update(h1=line, h2="", h3="")
    elif H2.match(line):
        state.update(h2=line, h3="")
    else:
        state["h3"] = line


def path_of(state: dict) -> str:
    return " > ".join(x for x in (state.get("h1", ""), state.get("h2", ""), state.get("h3", "")) if x)


def pack(parts: list[str], max_chars: int) -> list[str]:
    """把句子/分句累积到 <=max_chars，不切断。"""
    out, chunk = [], ""
    for part in parts:
        if chunk and len(chunk) + len(part) > max_chars:
            out.append(chunk)
            chunk = part
        else:
            chunk += part
    if chunk:
        out.append(chunk)
    return out


def cut_line(line: str, max_chars: int = 1500) -> list[str]:
    sentences = [s for s in re.split(r"(?<=[。！？；])", line) if s]
    pieces = []
    for sentence in sentences:
        if len(sentence) <= max_chars:
            pieces.append(sentence)
        else:
            clauses = [c for c in re.split(r"(?<=[，,])", sentence) if c]
            pieces.extend(pack(clauses, max_chars) if clauses else [sentence])
    return pack(pieces, max_chars)


def clean(text: str) -> str:
    cleaned = RESP.sub("", text)
    return re.sub(r"\s+", " ", cleaned).strip() or text


def load_index() -> dict[str, dict]:
    if not INDEX.exists():
        return {}
    import csv
    with INDEX.open(encoding="utf-8-sig") as file:
        return {row["编号"].strip(): row for row in csv.DictReader(file)}


def main() -> None:
    import csv

    index = load_index()
    rows: list[dict] = []
    seen: set[str] = set()
    dropped = 0
    for layer in ("国家", "省级"):
        directory = CORPUS / layer
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.md")):
            number = f"{layer}/{path.name.split('-')[0]}"
            meta, body = parse_front(path.read_text(encoding="utf-8"))
            info = index.get(number, {})
            name = info.get("标题") or meta.get("title") or path.stem
            direction = info.get("领域") or meta.get("领域") or ""
            prefix = ("N" if layer == "国家" else "P") + number.split("/")[1]

            text = re.sub(r"[ \t]+", " ", body)
            text = MARK.sub("\n", text)
            state: dict = {"h1": "", "h2": "", "h3": ""}
            chunks: list[tuple[str, str]] = []
            for line in (part.strip() for part in text.splitlines()):
                if not line:
                    continue
                if is_heading(line):
                    update_heading(state, line)
                    continue
                for piece in cut_line(line):
                    chunks.append((piece, path_of(state)))

            # 短段合并到上一段
            merged: list[tuple[str, str]] = []
            for piece, chapter in chunks:
                if len(piece) < 30 and merged:
                    merged[-1] = (merged[-1][0] + piece, merged[-1][1])
                else:
                    merged.append((piece, chapter))

            i = 0
            for piece, chapter in merged:
                cleaned = clean(piece)
                if cleaned in seen or is_table_like(cleaned):
                    dropped += 1
                    continue
                seen.add(cleaned)
                i += 1
                rows.append({"段落ID": f"{prefix}-{i:03d}", "政策名": name,
                             "原文": piece, "清洗文本": cleaned, "方向": direction,
                             "章节路径": chapter})

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    short = sum(1 for r in rows if len(r["清洗文本"]) < 30)
    print(f"01 语料段落: {len(rows)} 段（<30字 {short}，表格段 {dropped}，跨文件已去重）")

    seeds, seen_terms = [], set()
    if SEED_BASE.exists():
        with SEED_BASE.open(encoding="utf-8-sig") as file:
            for row in csv.DictReader(file):
                term = row["term"].strip()
                if term and term not in seen_terms:
                    seen_terms.add(term)
                    seeds.append({"term": term, "variants": row.get("variants", ""),
                                  "source": row.get("source", ""), "note": row.get("note", "")})
    for number, info in sorted(index.items()):
        for term in re.split(r"[/／;；|]", info.get("领域", "")):
            term = term.strip()
            if len(term) >= 2 and term not in seen_terms:
                seen_terms.add(term)
                seeds.append({"term": term, "variants": "", "source": info.get("标题", number), "note": "领域词"})
    with SEED_OUT.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=["term", "variants", "source", "note"])
        writer.writeheader()
        writer.writerows(seeds)
    print(f"01 种子词: {len(seeds)}")


if __name__ == "__main__":
    main()