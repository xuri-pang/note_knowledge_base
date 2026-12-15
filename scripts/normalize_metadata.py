"""笔记元数据整理脚本（分类收敛 + 标签归一）。

设计原则：
1. 默认 dry-run，只打印「旧值 -> 新值」预览，不写库；加 --apply 才真正写入。
2. 不调用大模型、不花 token，全部基于显式规则 / 映射表，可复跑、可审计。
3. 只改 metadata（ai_category / ai_tags）与 note_catalog.md 的对应行，
   不动向量内容、不删 chunk；Chroma 的 HNSW 索引不受 metadata 更新影响。
4. 有争议的归属（LangChain / RAG / Prompt 交叉的文件）不在这里主观改动，
   只在 dry-run 报告末尾列为「可选建议」，由人工确认后再补进 CATEGORY_MAP。

用法（在项目根目录）：
    python scripts/normalize_metadata.py              # 预览，不写
    python scripts/normalize_metadata.py --apply      # 正式写入 Chroma + 目录
    python scripts/normalize_metadata.py --apply --no-catalog   # 只改库，不动目录

前置：已手动备份 chroma_db/ 与 note_catalog.md（建议备份到项目外）。
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

import chromadb

# ---------------------------------------------------------------- 路径
BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIR = BASE_DIR / "chroma_db"
CATALOG_FILE = BASE_DIR / "note_catalog.md"
COLLECTION_NAME = "note_kb"

# ---------------------------------------------------------------- 分类映射
# 只放「证据充分、低风险」的文件级显式映射；Python 基础 11 篇由下方正则规则处理。
# key 必须与库里 origin_file / file_name 完全一致。
CATEGORY_MAP: dict[str, str] = {
    # 文件名带 .py，但内容是 RAG 在线流程 / 离线去重，被扩展名误归到 Python
    "2026.11.21加22--在线流程---rag.py.txt": "RAG",
    "2026.11.13--离线部分--md5值的三个函数txt.txt": "RAG",
    # 分类命名统一：Prompt提示词工程 -> Prompt工程（仅改名，1 篇）
    "2026.10.22--Prompt提示词工程.txt": "Prompt工程",
}

# 文件名命中该正则（不区分大小写、允许空格）即归入 Python基础。
# 只看文件名，避免误伤「组装messages和for循环」这类文件名不含 Python基础 的混合笔记。
PY_BASIC_RE = re.compile(r"Python\s*基础", re.IGNORECASE)

# ---------------------------------------------------------------- 标签归一
# key 统一小写，value 为规范标签名；只合并「明确同义」的标签，避免把不同概念合并。
# 注意：Python 里的「切片(slicing)」与 RAG 的「文本切分(chunking)」不是一回事，
# 因此不把「切片」并入「文本切分」。
TAG_ALIASES: dict[str, str] = {
    # Few-Shot 写法统一
    "few-shot": "Few-Shot",
    "fewshot": "Few-Shot",
    "few-shot提示": "Few-Shot",
    "few-shot 提示": "Few-Shot",
    # Zero-Shot
    "zero-shot": "Zero-Shot",
    # Embedding 写法统一（具体类名 DashScopeEmbeddings 不在此表，保留）
    "embedding": "Embedding",
    "embeddings": "Embedding",
    "文本嵌入": "Embedding",
    "向量嵌入": "Embedding",
    "嵌入模型": "Embedding",
    # Python基础 大小写 / 空格统一
    "python基础": "Python基础",
    "python 基础": "Python基础",
    # API Key 写法统一（API限流 是另一个概念，不合并）
    "api key": "API Key",
    "api_key": "API Key",
    # 会话历史同义
    "会话历史": "对话历史",
    # RAG 文本切分同义（不含 Python 切片）
    "文本分割": "文本切分",
    "文本分片": "文本切分",
    "文件切分": "文本切分",
    "chunking": "文本切分",
}


def decide_category(file_name: str, old_cat: str | None) -> str:
    """返回该文件应有的分类；未命中规则时保持原值。"""
    if file_name in CATEGORY_MAP:
        return CATEGORY_MAP[file_name]
    if PY_BASIC_RE.search(file_name):
        return "Python基础"
    return old_cat or "(无分类)"


def normalize_tags(raw_tags: str | None) -> list[str]:
    """把逗号 / 中文逗号 / 顿号分隔的标签归一、去重并保持首次出现顺序。"""
    if not raw_tags:
        return []
    parts = [t.strip() for t in re.split(r"[,，、]", str(raw_tags)) if t.strip()]
    result: list[str] = []
    seen: set[str] = set()
    for tag in parts:
        canon = TAG_ALIASES.get(tag, TAG_ALIASES.get(tag.lower(), tag))
        key = canon.lower()
        if key not in seen:
            seen.add(key)
            result.append(canon)
    return result


def load_chunks():
    """读取 collection 全部 chunk，返回 (client, col, rows)。

    rows: list[dict]，每项含 id / file / meta(原始 metadata 副本) / doc。
    """
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    col = client.get_collection(COLLECTION_NAME)
    data = col.get(include=["documents", "metadatas"])
    rows = []
    for cid, doc, meta in zip(data["ids"], data["documents"], data["metadatas"]):
        meta = dict(meta or {})
        file_name = meta.get("origin_file") or meta.get("file_name") or "?"
        rows.append({"id": cid, "file": file_name, "meta": meta, "doc": doc})
    return client, col, rows


def build_plan(rows):
    """按 chunk 计算变更计划。

    返回:
        updates: list[(chunk_id, new_meta)]  待写回的 chunk
        cat_by_file: {file: (old, new, chunk_count)}
        tag_by_file: {file: (old_tags_str, new_tags_list, chunk_count)}
    """
    updates = []
    cat_by_file: dict[str, tuple[str, str, int]] = {}
    tag_by_file: dict[str, tuple[str, list[str], int]] = {}

    # 先按文件聚合，拿到该文件的旧分类 / 旧标签（同一文件所有 chunk 相同）
    file_old_cat: dict[str, str] = {}
    file_old_tags: dict[str, str] = {}
    file_chunk_count: dict[str, int] = defaultdict(int)
    for r in rows:
        f = r["file"]
        file_chunk_count[f] += 1
        file_old_cat.setdefault(f, r["meta"].get("ai_category") or "(无分类)")
        file_old_tags.setdefault(f, r["meta"].get("ai_tags") or "")

    for f in file_chunk_count:
        old_cat = file_old_cat[f]
        new_cat = decide_category(f, old_cat)
        if new_cat != old_cat:
            cat_by_file[f] = (old_cat, new_cat, file_chunk_count[f])

        old_tags = file_old_tags[f]
        new_tags = normalize_tags(old_tags)
        old_tag_list = [t.strip() for t in re.split(r"[,，、]", old_tags) if t.strip()]
        if new_tags != old_tag_list:
            tag_by_file[f] = (old_tags, new_tags, file_chunk_count[f])

    # 生成每个 chunk 的新 metadata（整体复制后改字段，保留 source_type / md5 / chunk_index 等）
    for r in rows:
        f = r["file"]
        meta = dict(r["meta"])
        changed = False
        if f in cat_by_file:
            meta["ai_category"] = cat_by_file[f][1]
            changed = True
        if f in tag_by_file:
            meta["ai_tags"] = ",".join(tag_by_file[f][1])
            changed = True
        if changed:
            updates.append((r["id"], meta))

    return updates, cat_by_file, tag_by_file


def sync_catalog(text: str, cat_by_file, tag_by_file):
    """在 note_catalog.md 中按 `## 文件名` 块替换分类行 / 标签行。

    返回 (new_text, changed_cat_lines, changed_tag_lines)。
    """
    cat_prefix = "- **分类（AI生成）**："
    tag_prefix = "- **标签（AI生成）**："
    out_lines: list[str] = []
    current_file: str | None = None
    changed_cat = 0
    changed_tag = 0

    for line in text.splitlines(keepends=True):
        m = re.match(r"^##\s+(.+?)\s*$", line)
        if m:
            current_file = m.group(1).strip()

        if current_file and line.startswith(cat_prefix) and current_file in cat_by_file:
            nl = "\r\n" if line.endswith("\r\n") else ("\n" if line.endswith("\n") else "")
            line = cat_prefix + cat_by_file[current_file][1] + nl
            changed_cat += 1
        elif current_file and line.startswith(tag_prefix) and current_file in tag_by_file:
            nl = "\r\n" if line.endswith("\r\n") else ("\n" if line.endswith("\n") else "")
            line = tag_prefix + "、".join(tag_by_file[current_file][1]) + nl
            changed_tag += 1

        out_lines.append(line)

    return "".join(out_lines), changed_cat, changed_tag


def main():
    parser = argparse.ArgumentParser(description="笔记元数据整理（默认 dry-run）")
    parser.add_argument("--apply", action="store_true", help="真正写入 Chroma 与 note_catalog.md")
    parser.add_argument("--no-catalog", action="store_true", help="只更新 Chroma，不同步 note_catalog.md")
    args = parser.parse_args()

    if not CHROMA_DIR.exists():
        print(f"[错误] 找不到向量库目录：{CHROMA_DIR}")
        sys.exit(1)

    client, col, rows = load_chunks()
    print(f"读取 collection「{COLLECTION_NAME}」：{len(rows)} 个 chunk")

    updates, cat_by_file, tag_by_file = build_plan(rows)

    # ---------------- 分类变更报告
    print("\n" + "=" * 70)
    print(f"一、分类变更：{len(cat_by_file)} 篇文件")
    print("=" * 70)
    if not cat_by_file:
        print("  （无分类变化）")
    for f, (old, new, n) in sorted(cat_by_file.items()):
        print(f"  {old}  ->  {new}   （{n} 块）  {f}")

    # ---------------- 标签变更报告
    print("\n" + "=" * 70)
    print(f"二、标签归一：{len(tag_by_file)} 篇文件")
    print("=" * 70)
    if not tag_by_file:
        print("  （无标签变化）")
    for f, (old, new, n) in sorted(tag_by_file.items()):
        print(f"  {f}（{n} 块）")
        print(f"      旧：{old}")
        print(f"      新：{','.join(new)}")

    # ---------------- 目录同步预览
    catalog_text = ""
    changed_cat_lines = changed_tag_lines = 0
    if CATALOG_FILE.exists() and not args.no_catalog:
        catalog_text = CATALOG_FILE.read_text(encoding="utf-8")
        _, changed_cat_lines, changed_tag_lines = sync_catalog(
            catalog_text, cat_by_file, tag_by_file
        )
        print("\n" + "=" * 70)
        print("三、note_catalog.md 同步预览")
        print("=" * 70)
        print(f"  将替换分类行 {changed_cat_lines} 行、标签行 {changed_tag_lines} 行")
    elif args.no_catalog:
        print("\n（已指定 --no-catalog，跳过目录同步）")

    # ---------------- 写库 / 仅预览
    print("\n" + "=" * 70)
    if not args.apply:
        print("当前为 DRY-RUN 预览，未写入任何数据。确认无误后加 --apply 执行。")
        print("提示：执行前请确认已备份 chroma_db/ 与 note_catalog.md。")
        return

    if not updates:
        print("没有需要写回的 chunk，跳过 Chroma 更新。")
    else:
        # Chroma update 是按 id 整体替换 metadata，documents 不传则保持不变。
        col.update(
            ids=[cid for cid, _ in updates],
            metadatas=[meta for _, meta in updates],
        )
        print(f"[完成] Chroma 已更新 {len(updates)} 个 chunk 的 metadata。")

    if catalog_text and not args.no_catalog:
        new_text, _, _ = sync_catalog(catalog_text, cat_by_file, tag_by_file)
        CATALOG_FILE.write_text(new_text, encoding="utf-8")
        print(f"[完成] note_catalog.md 已同步（分类 {changed_cat_lines} 行 / 标签 {changed_tag_lines} 行）。")

    print("\n全部完成。建议：")
    print("  1. 重启 Streamlit，在检索页分类下拉确认新分类；")
    print("  2. 用「笔记管理」核对每篇分类；")
    print("  3. 若有争议归属，编辑 scripts/normalize_metadata.py 的 CATEGORY_MAP 后重跑。")


if __name__ == "__main__":
    main()
