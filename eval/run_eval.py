"""检索效果评估脚本（离线，不改动主流程）。

原理：拿一份人工标注的题库（问题 -> 应该命中哪个文件），
只调用检索器，不出大模型回答，看 Top-K 里有没有期望文件，
据此算出 Hit@1 / Hit@K / MRR。

用法：
    python eval/run_eval.py                    # 基线：k=4，不做问题改写，纯向量
    python eval/run_eval.py --rewrite          # 带 history 的题先改写再检索
    python eval/run_eval.py --k 6              # 改召回条数
    python eval/run_eval.py --rewrite --k 4 --tag 改写后
    python eval/run_eval.py --rewrite --hybrid --tag 混合检索   # BM25+向量 RRF
    python eval/run_eval.py --hybrid --vec-weight 1.5 --bm25-weight 0.7 --tag 向量加权
    python eval/run_eval.py --hybrid --limit 8 --no-report     # 混合检索冒烟

结果会打印到终端，同时追加写入 eval/report.md，方便做前后对比。
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.vector_service import get_vector_store   # noqa: E402
from core.chains import condense_chain             # noqa: E402

QUESTIONS_FILE = EVAL_DIR / "questions.jsonl"
REPORT_FILE = EVAL_DIR / "report.md"


# ---------- 题库读取 ----------
def load_questions(path: str | Path | None = None) -> list[dict]:
    qfile = Path(path) if path else QUESTIONS_FILE
    items = []
    text = qfile.read_text(encoding="utf-8")
    for lineno, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            items.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise SystemExit(f"{qfile.name} 第 {lineno} 行不是合法 JSON：{e}")
    return items


# ---------- 文件名归一化匹配 ----------
def norm(name: str) -> str:
    """去掉目录前缀和扩展名，统一小写，便于比较"""
    base = str(name).replace("\\", "/").rsplit("/", 1)[-1]
    for ext in (".txt", ".md", ".pdf"):
        if base.lower().endswith(ext):
            base = base[: -len(ext)]
    return base.strip().lower()


def first_hit_rank(docs, expects: list[str]):
    """返回第一个命中的排名（从 1 开始），全都没命中返回 None"""
    expect_set = {norm(e) for e in expects}
    for rank, doc in enumerate(docs, 1):
        meta = doc.metadata or {}
        src = meta.get("origin_file") or meta.get("file_name") or ""
        if norm(src) in expect_set:
            return rank
    return None


def check_expects(items: list[dict], known_files: set[str]) -> list[tuple]:
    """校验题库里写的文件名是否真的存在于向量库中，防止拼错造成假 Miss"""
    problems = []
    for item in items:
        for e in item.get("expect", []):
            if norm(e) not in known_files:
                problems.append((item.get("id"), e))
    return problems


# ---------- 评估主流程 ----------
def evaluate(
    k: int = 4,
    rewrite: bool = False,
    delay: float = 0.3,
    tag: str = "",
    questions_file: str | Path | None = None,
    hybrid: bool = False,
    rrf_k: int = 60,
    vector_n: int = 20,
    bm25_n: int = 5,
    vec_weight: float = 1.0,
    bm25_weight: float = 1.0,
    routes: str | None = None,
    limit: int = 0,
) -> dict:
    vs = get_vector_store()
    # routes 为逗号分隔的启用路名，None 时用检索器默认五路
    route_list = tuple(x.strip() for x in routes.split(",") if x.strip()) if routes else None
    if hybrid:
        # 多路 RRF 融合；复用同一个 vs 实例（本地四路索引只构建一次）
        from core.hybrid_retriever import get_hybrid_retriever

        hybrid_retriever = get_hybrid_retriever(vs)
        retriever = None
    else:
        hybrid_retriever = None
        retriever = vs.get_retriever(k=k)

    items = load_questions(questions_file)
    if limit and limit > 0:
        items = items[:limit]

    # 前置校验：expect 里的文件名必须能在库里找到
    known = {norm(name) for name in vs.get_source_summary().keys()}
    problems = check_expects(items, known)
    if problems:
        print("\n[警告] 以下 expect 文件名在向量库里找不到，这些题会被判成 Miss（请检查拼写）：")
        for qid, name in problems:
            print(f"  - 第 {qid} 题：{name}")
        print("  库内现有文件名：")
        for name in sorted(vs.get_source_summary().keys()):
            print(f"    · {name}")
        print()

    rows = []
    hit1 = hit3 = hitk = 0
    mrr_sum = 0.0

    mode_desc = (
        f"多路RRF({'/'.join(route_list or ['vector', 'bm25', 'section', 'filename', 'char'])})"
        if hybrid else "纯向量"
    )
    print(f"\n开始评估：k={k}，问题改写={'开' if rewrite else '关'}，检索={mode_desc}，共 {len(items)} 题\n")

    for i, item in enumerate(items, 1):
        qid = item.get("id", i)
        question = item["q"]
        expects = item["expect"]

        query = question
        rewritten = ""
        if rewrite and item.get("history"):
            try:
                rewritten = (condense_chain.invoke(
                    {"history": item["history"], "question": question}
                ) or "").strip()
            except Exception as e:
                rewritten = ""
                print(f"  [警告] 第 {qid} 题改写失败，退回原问题：{e}")
            if rewritten:
                query = rewritten

        if hybrid:
            hybrid_hits = hybrid_retriever.search(
                query, k=k, vector_top_n=vector_n, bm25_top_n=bm25_n, rrf_k=rrf_k,
                routes=route_list, vec_weight=vec_weight, bm25_weight=bm25_weight,
            )
            docs = [d for d, _ in hybrid_hits]
        else:
            docs = retriever.invoke(query)

        seen = []
        for d in docs:
            m = d.metadata or {}
            seen.append(m.get("origin_file") or m.get("file_name") or "未知")

        rank = first_hit_rank(docs, expects)

        if rank is not None:
            mrr_sum += 1.0 / rank
            if rank == 1:
                hit1 += 1
            if rank <= 3:
                hit3 += 1
            hitk += 1
            mark = f"命中@{rank}"
        else:
            mark = "未命中"

        rows.append({
            "id": qid,
            "q": question,
            "rewritten": rewritten,
            "expect": expects,
            "rank": rank,
            "mark": mark,
            "top": seen,
        })

        print(f"[{i}/{len(items)}] #{qid} {mark:<6} {question[:30]}")
        if rank is None:
            print(f"        期望：{expects}")
            print(f"        实际Top{k}：{seen}")

        time.sleep(delay)  # 避免 embedding 接口限流

    total = len(items)
    metrics = {
        "total": total,
        "hit@1": hit1 / total,
        "hit@3": hit3 / total,
        "hit@k": hitk / total,
        "k": k,
        "mrr": mrr_sum / total,
        "rewrite": rewrite,
        "hybrid": hybrid,
        "rrf_k": rrf_k,
        "vector_n": vector_n,
        "bm25_n": bm25_n,
        "vec_weight": vec_weight,
        "bm25_weight": bm25_weight,
        "routes": ",".join(route_list) if route_list else "",
        "tag": tag,
    }
    return {"metrics": metrics, "rows": rows}


# ---------- 输出 ----------
def print_summary(metrics: dict):
    print("\n" + "=" * 46)
    mode = _mode_label(metrics)
    print(f"题数 {metrics['total']}  |  K = {metrics['k']}  |  改写 = {'开' if metrics['rewrite'] else '关'}  |  检索 = {mode}")
    if metrics.get("hybrid"):
        print(
            f"RRF k={metrics['rrf_k']}  向量候选={metrics['vector_n']}  "
            f"BM25候选={metrics['bm25_n']}"
        )
    print(f"Hit@1  : {metrics['hit@1']:.1%}")
    print(f"Hit@3  : {metrics['hit@3']:.1%}")
    print(f"Hit@{metrics['k']}  : {metrics['hit@k']:.1%}")
    print(f"MRR    : {metrics['mrr']:.3f}")
    print("=" * 46)


def _mode_label(m: dict) -> str:
    """本次跑的是哪套检索：纯向量 / 多路 RRF（列出启用的路与权重）。"""
    if not m.get("hybrid"):
        return "纯向量"
    from core.hybrid_retriever import DEFAULT_WEIGHTS

    routes = (m.get("routes") or "vector,bm25,section,filename,char").split(",")
    overrides = {
        "vector": m.get("vec_weight", 1.0),
        "bm25": m.get("bm25_weight", 1.0),
    }
    detail = ",".join(f"{r}@{overrides.get(r, DEFAULT_WEIGHTS.get(r, 1.0))}" for r in routes)
    return f"多路RRF({detail})"


def append_report(result: dict):
    m = result["metrics"]
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if not REPORT_FILE.exists():
        REPORT_FILE.write_text("# 检索评估报告\n", encoding="utf-8")

    mode = _mode_label(m)
    extra = (
        f"　RRFk={m['rrf_k']} 向量候选={m['vector_n']} BM25候选={m['bm25_n']}"
        if m.get("hybrid") else ""
    )
    lines = [
        "",
        f"## {ts}　K={m['k']}　改写={'开' if m['rewrite'] else '关'}　{mode}{extra}　{m['tag']}",
        "",
        f"- 题数：{m['total']}",
        f"- **Hit@1：{m['hit@1']:.1%}**",
        f"- Hit@3：{m['hit@3']:.1%}",
        f"- **Hit@{m['k']}：{m['hit@k']:.1%}**",
        f"- MRR：{m['mrr']:.3f}",
        "",
        "| # | 问题 | 结果 | 期望文件 | 实际 TopK |",
        "|---|---|---|---|---|",
    ]
    for r in result["rows"]:
        expect = "、".join(r["expect"])
        top = "、".join(f"{i}.{n}" for i, n in enumerate(r["top"], 1))
        q = r["q"].replace("|", "／")
        lines.append(f"| {r['id']} | {q} | {r['mark']} | {expect} | {top} |")
    lines.append("")

    with open(REPORT_FILE, "a", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n明细已追加到：{REPORT_FILE}")


def main():
    parser = argparse.ArgumentParser(description="笔记知识库检索评估")
    parser.add_argument("--k", type=int, default=4, help="召回条数，默认 4")
    parser.add_argument("--rewrite", action="store_true", help="对有 history 的题目先做问题改写")
    parser.add_argument("--delay", type=float, default=0.3, help="每题间隔秒数，防限流")
    parser.add_argument("--tag", type=str, default="", help="本次跑的标记，写进报告标题")
    parser.add_argument("--questions", type=str, default="", help="题库 JSONL 路径，默认 eval/questions.jsonl")
    parser.add_argument("--hybrid", action="store_true", help="启用多路 RRF 混合检索（默认纯向量）")
    parser.add_argument(
        "--routes", type=str, default="",
        help="启用的检索路，逗号分隔，默认 vector,bm25,section,filename,char；"
             "做消融时只留几路，例如 --routes bm25,section",
    )
    parser.add_argument("--rrf-k", type=int, default=60, help="RRF 融合常数，默认 60")
    parser.add_argument("--vector-n", type=int, default=20, help="混合检索向量路候选数，默认 20")
    parser.add_argument("--bm25-n", type=int, default=5, help="混合检索 BM25 路候选数，默认 5（与线上 config 一致）")
    parser.add_argument("--vec-weight", type=float, default=1.0, help="混合检索向量路 RRF 权重，默认 1.0")
    parser.add_argument("--bm25-weight", type=float, default=1.0, help="混合检索 BM25 路 RRF 权重，默认 1.0")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 题（冒烟用），0=全部")
    parser.add_argument("--no-report", action="store_true", help="只打印，不写 report.md")
    args = parser.parse_args()

    result = evaluate(
        k=args.k, rewrite=args.rewrite, delay=args.delay, tag=args.tag,
        questions_file=args.questions or None,
        hybrid=args.hybrid, rrf_k=args.rrf_k, vector_n=args.vector_n,
        bm25_n=args.bm25_n, vec_weight=args.vec_weight, bm25_weight=args.bm25_weight,
        routes=args.routes or None,
        limit=args.limit,
    )
    print_summary(result["metrics"])
    if not args.no_report:
        append_report(result)


if __name__ == "__main__":
    main()
