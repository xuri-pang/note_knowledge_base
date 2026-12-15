"""块级（chunk-level）检索评估。

与 run_eval.py 的区别：
    run_eval.py       只看「正确答案所在的文件」有没有出现在 top-k —— 文件级，
                      粒度粗，切分方案好坏几乎看不出来。
    本脚本            看「正确的那一段」排在 top-4 的第几位 —— 块级，能反映切分
                      质量、噪声多少。

判断 gold 块的方式（不依赖人工标注，也不用 embedding 定义答案，避免循环论证）：
    1. 从题目里切出候选术语：英文标识符 + 2~4 字中文片段，剔除疑问词
    2. 只保留「在期望文件里出现」且「在全库出现次数少」的词 → 判别性术语
    3. 期望文件的所有块中，命中术语最多的块 = gold 块
    4. 统计 gold 块在 top-4 里的排名

指标：
    Chunk@1/3/4      gold 块进入前 k 名的比例
    MRR              gold 块排名倒数的均值
    CtxPrecision@4   top-4 中来自期望文件的比例（噪声度量）
    TermCoverage@4   题目术语在 top-4 正文中的覆盖率（信息完整度）

用法：
    python -m eval.run_eval_chunk
    python -m eval.run_eval_chunk chroma_db_backup_20261209    # 与备份库对比
"""
import json
import re
import sys
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.embeddings import DashScopeEmbeddings

from core.config import BASE_DIR, DASHSCOPE_API_KEY, EMBED_MODEL, PERSIST_DIR, UPLOAD_TMP

K = 4
QFILE = BASE_DIR / "eval" / "questions.jsonl"

STOP = {"什么", "怎么", "为什", "哪些", "哪个", "如何", "分别", "区别", "作用", "意思",
        "这个", "那个", "可以", "是不", "不是", "一下", "之后", "以前", "现在",
        "哪里", "多少", "几个", "两个", "三个", "时候", "问题", "项目", "我们", "你们"}


# ---------- 原文缓存：用于计算术语稀有度 ----------
TEXTS: dict[str, str] = {}
for _fp in UPLOAD_TMP.rglob("*"):
    if _fp.is_file() and _fp.suffix.lower() in (".txt", ".md", ".pdf"):
        TEXTS[_fp.stem] = _fp.read_text(encoding="utf-8", errors="ignore").replace("\r\n", "\n")
ALL_TEXT = "\n".join(TEXTS.values())


def resolve(stem: str) -> str | None:
    """expect 里可能省略扩展名，做前缀匹配"""
    if stem in TEXTS:
        return stem
    for s in TEXTS:
        if s.startswith(stem) or stem.startswith(s):
            return s
    return None


def pick_terms(q: str, expect_stems: list[str], top: int = 5) -> list[str]:
    """挑判别性术语：期望文件里有、全库出现得越少越好"""
    cands = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", q))
    for run in re.findall(r"[\u4e00-\u9fa5]{2,}", q):
        for n in (2, 3, 4):
            for i in range(len(run) - n + 1):
                w = run[i:i + n]
                if w in STOP or any(st in w for st in STOP):
                    continue
                cands.add(w)

    scored = []
    for t in cands:
        if not any(t in TEXTS[s] for s in expect_stems):
            continue
        freq = ALL_TEXT.count(t)
        if freq == 0:
            continue
        is_en = bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]+", t))
        scored.append((0 if is_en else 1, freq, -len(t), t))
    scored.sort()
    return [t for *_, t in scored[:top]]


def load_questions() -> list[dict]:
    return [json.loads(l) for l in QFILE.read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")]


def chunks_of(vs: Chroma, stems: list[str]) -> list[str]:
    """取期望文件在本库中的全部块 id"""
    data = vs.get()
    return [i for i, m in zip(data["ids"], data["metadatas"])
            if m and any(m.get("origin_file", "").startswith(s) for s in stems)]


def evaluate(vs: Chroma, questions: list[dict]) -> tuple[dict, list[dict]]:
    agg = dict(c1=0, c3=0, c4=0, mrr=0.0, ctx=0.0, cov=0.0, n=0, skip=0)
    detail = []

    for item in questions:
        stems = [s for s in (resolve(e) for e in item["expect"]) if s]
        if not stems:
            agg["skip"] += 1
            continue
        terms = pick_terms(item["q"], stems)
        if len(terms) < 2:
            agg["skip"] += 1
            continue

        ids = chunks_of(vs, stems)
        if not ids:
            agg["skip"] += 1
            continue

        docs = vs.get(ids=ids, include=["documents"])
        hits = [(d, sum(1 for t in terms if t in d)) for d in docs["documents"]]
        best = max(h for _, h in hits)
        if best == 0:
            agg["skip"] += 1
            continue
        gold_texts = {d for d, h in hits if h == best}

        res = vs.similarity_search_with_score(item["q"], k=K)
        rank = next((r for r, (d, _) in enumerate(res, 1) if d.page_content in gold_texts), None)
        ctx = sum(1 for d, _ in res
                  if any(d.metadata.get("origin_file", "").startswith(s) for s in stems)) / K
        joined = "\n".join(d.page_content for d, _ in res)
        cov = sum(1 for t in terms if t in joined) / len(terms)

        agg["n"] += 1
        agg["ctx"] += ctx
        agg["cov"] += cov
        if rank == 1:
            agg["c1"] += 1
        if rank and rank <= 3:
            agg["c3"] += 1
        if rank:
            agg["c4"] += 1
            agg["mrr"] += 1.0 / rank
        detail.append({"id": item["id"], "q": item["q"], "terms": terms, "rank": rank})

    return agg, detail


def main():
    emb = DashScopeEmbeddings(model=EMBED_MODEL, dashscope_api_key=DASHSCOPE_API_KEY)
    questions = load_questions()

    stores = {"当前库": Chroma(persist_directory=str(PERSIST_DIR),
                              embedding_function=emb, collection_name="note_kb")}
    if len(sys.argv) > 1:
        baseline = BASE_DIR / sys.argv[1]
        if baseline.exists():
            stores["对比库"] = Chroma(persist_directory=str(baseline),
                                    embedding_function=emb, collection_name="note_kb")

    results = {}
    for name, vs in stores.items():
        agg, detail = evaluate(vs, questions)
        results[name] = (agg, detail)
        total = len(vs.get()["ids"])
        print(f"[{name}] 库内 {total} 块，有效题数 {agg['n']}，无法定位 gold {agg['skip']}")

    print("\n" + "=" * 74)
    print(f"{'指标':26s} " + " ".join(f"{n:>16s}" for n in results))
    print("=" * 74)
    for key, label in [("c1", "Chunk@1 精确命中"), ("c3", "Chunk@3"), ("c4", "Chunk@4"),
                       ("mrr", "MRR"), ("ctx", "CtxPrecision@4"), ("cov", "TermCoverage@4")]:
        cells = []
        for name in results:
            agg = results[name][0]
            cells.append(f"{agg[key] / max(1, agg['n']) * 100:15.1f}%")
        print(f"{label:26s} " + " ".join(cells))
    print("=" * 74)

    names = list(results)
    if len(names) == 2:
        a_rank = {d["id"]: d["rank"] for d in results[names[0]][1]}
        b_rank = {d["id"]: d["rank"] for d in results[names[1]][1]}
        better = sum(1 for i in a_rank if a_rank[i] and b_rank.get(i) and b_rank[i] < a_rank[i])
        worse = sum(1 for i in a_rank if a_rank[i] and b_rank.get(i) and b_rank[i] > a_rank[i])
        print(f"\n逐题对比：{better} 题变好，{worse} 题变差，"
              f"其余持平或不可比（单题权重 {100/max(1,results[names[0]][0]['n']):.1f} 个百分点）")


if __name__ == "__main__":
    main()