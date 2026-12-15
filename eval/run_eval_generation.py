"""生成侧（答案质量）离线评估脚本：跑完整 LangGraph 问答链，评估答案与拒答。

与现有两个脚本互补：
    run_eval.py          文件级检索：Hit@1/Hit@3/Hit@K/MRR（只检索，不出答案）
    run_eval_chunk.py    块级检索：Chunk@K / CtxPrecision / TermCoverage
    run_eval_generation.py（本脚本）完整问答链：答案质量 + 拒答 + 引用 + 可选 LLM 裁判

本脚本调用 core.graph_chat.build_chat_graph()，走线上同一条图：
    改写 -> 检索 -> 评分 ->（生成 | 重试 | 拒答）
从图的最终 state 里取 answer / sources / hits / relevant / best_distance / retry，
据此计算：
    1. 检索侧（复用 expect）：Hit@1 / Hit@3 / Hit@K / MRR
    2. 拒答侧：库外题(should_refuse=true)正确拒答率、库内题误拒答率
    3. 引用侧（规则）：答案中《来源》引用的精确率、库内题引用覆盖率
    4. 生成侧（可选 LLM 裁判）：忠实度、答案相关性、引用是否有据

用法（在项目根目录执行）：
    python eval/run_eval_generation.py                      # 默认规则评判，跑 questions.jsonl
    python eval/run_eval_generation.py --judge llm          # 额外用 qwen-plus 裁判（产生少量调用费用）
    python eval/run_eval_generation.py --limit 3            # 先跑 3 题验证链路
    python eval/run_eval_generation.py --questions eval/questions_v2.jsonl --tag 50题基线
    python eval/run_eval_generation.py --no-report          # 只打印，不写 JSON / Markdown

注意：即使 --judge rules，跑完整 QA 链也会调用大模型生成答案（这是评测对象本身），
      每题约 1~2 次调用（改写 + 生成）；--judge llm 会在每题额外增加 1 次裁判调用。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.messages import HumanMessage  # noqa: E402

from core.graph_chat import build_chat_graph  # noqa: E402
from core.chains import llm, parse_json_output  # noqa: E402
from core import config  # noqa: E402

QUESTIONS_FILE = EVAL_DIR / "questions.jsonl"
RESULTS_DIR = EVAL_DIR / "results"
REPORT_FILE = EVAL_DIR / "report_generation.md"

# 图内 refuse_node 的固定文案 + qa_prompt 兜底文案，任一命中即视为拒答
REFUSAL_MARKERS = (
    "你的笔记中没有找到相关内容",
    "没有找到相关内容",
    "未在笔记库中找到",
)
CITATION_RE = re.compile(r"《([^》]+)》")


# ---------------------------------------------------------------- 题库
def load_questions(path: Path) -> list[dict]:
    items = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            items.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise SystemExit(f"{path.name} 第 {lineno} 行不是合法 JSON：{e}")
    return items


# ---------------------------------------------------------------- 工具
def norm(name: str) -> str:
    """去掉目录前缀和扩展名，统一小写，便于比较文件名。"""
    base = str(name).replace("\\", "/").rsplit("/", 1)[-1]
    for ext in (".txt", ".md", ".pdf"):
        if base.lower().endswith(ext):
            base = base[: -len(ext)]
    return base.strip().lower()


def first_hit_rank(docs, expects: list[str]):
    """第一个命中期望文件的排名（从 1 开始），全没命中返回 None。"""
    expect_set = {norm(e) for e in expects}
    for rank, doc in enumerate(docs, 1):
        meta = doc.metadata or {}
        src = meta.get("origin_file") or meta.get("file_name") or ""
        if norm(src) in expect_set:
            return rank
    return None


def extract_citations(answer: str) -> list[str]:
    return CITATION_RE.findall(answer or "")


def is_refusal_answer(answer: str, relevant) -> bool:
    # 图级判定：最终 relevant=False 一定走了拒答分支
    if relevant is False:
        return True
    # 文案级兜底：模型自己在生成答案里说“没有相关内容”
    return any(m in (answer or "") for m in REFUSAL_MARKERS)


def judge_answer(question: str, contexts, answer: str, expected: str) -> dict:
    """LLM-as-judge：按 rubric 给忠实度 / 相关性 / 引用有据打分。失败返回带 error 的 dict。"""
    ctx_text = "\n\n".join(
        f"[资料{i}] {d.page_content[:800]}" for i, d in enumerate(contexts, 1)
    )[:6000] or "（无检索片段）"
    prompt = (
        "你是 RAG 答案质量裁判。只输出严格 JSON，不要任何额外文字、不要 markdown 代码块。\n\n"
        "【用户问题】\n" + question + "\n\n"
        "【参考资料（系统检索到的笔记片段）】\n" + ctx_text + "\n\n"
        "【系统答案】\n" + (answer or "（空答案）") + "\n\n"
        "【参考答案要点（可能为空，仅作参考）】\n" + (expected or "（无）") + "\n\n"
        "评分维度（整数分）：\n"
        "1. faithfulness 忠实度 1-5：答案中的事实是否都能由参考资料支持，有无编造或用外部知识补充；"
        "5=完全基于资料，1=明显幻觉。\n"
        "2. answer_relevance 答案相关性 1-5：答案是否直接、完整回答问题；5=切题且完整，1=答非所问。\n"
        "3. citation_supported 布尔：答案中《》标注的来源是否确实出现在参考资料里。\n"
        "输出 JSON：{\"faithfulness\": 整数, \"answer_relevance\": 整数, "
        "\"citation_supported\": true/false, \"reason\": \"简短中文理由\"}"
    )
    try:
        raw = llm.invoke([HumanMessage(content=prompt)])
        return parse_json_output(str(raw))
    except Exception as e:  # 裁判失败不中断整批评测
        return {"error": str(e)[:200]}


# ---------------------------------------------------------------- 单题
def run_one(graph, item: dict, run_id: str, judge_mode: str, delay: float) -> dict:
    qid = item.get("id")
    question = item["q"]
    history = item.get("history") or ""
    thread_id = f"eval-{run_id}-{qid}"

    out = graph.invoke(
        {"question": question, "history_text": history, "retry": 0},
        config={"configurable": {"thread_id": thread_id}},
    )

    answer = out.get("answer", "") or ""
    sources = out.get("sources", []) or []
    hits = out.get("hits", []) or []
    docs = [d for d, _ in hits]
    relevant = out.get("relevant")
    best_distance = out.get("best_distance")
    retry = out.get("retry", 0)

    expects = item.get("expect", []) or []
    has_expect = bool(expects)
    rank = first_hit_rank(docs, expects) if has_expect else None

    refusal = is_refusal_answer(answer, relevant)

    # 引用精确率：答案里《文件名》是否落在本次检索来源中（宽松包含，兼容扩展名/前缀差异）
    cited = extract_citations(answer)
    retrieved_norm = {
        norm((d.metadata or {}).get("origin_file") or (d.metadata or {}).get("file_name") or "")
        for d in docs
    }
    cited_norm = [norm(c) for c in cited]
    supported = [
        c for c in cited_norm
        if c and any(c in s or s in c for s in retrieved_norm)
    ]
    citation_precision = (len(supported) / len(cited_norm)) if cited_norm else None

    judge = None
    if judge_mode == "llm":
        judge = judge_answer(question, docs, answer, item.get("expected_answer", ""))

    row = {
        "id": qid,
        "q": question,
        "type": item.get("type", "single"),
        "category": item.get("category", ""),
        "should_refuse": bool(item.get("should_refuse", False)),
        "has_expect": has_expect,
        "history": history,
        "answer": answer,
        "sources": sources,
        "retrieved": [
            {
                "file": (d.metadata or {}).get("origin_file") or (d.metadata or {}).get("file_name"),
                "distance": round(float(s), 4) if s is not None else None,
            }
            for d, s in hits
        ],
        "relevant": relevant,
        "best_distance": best_distance,
        "retry": retry,
        "rank": rank,
        "refusal": refusal,
        "citations": cited,
        "citation_precision": citation_precision,
        "judge": judge,
    }
    time.sleep(delay)  # 防 embedding / 生成接口限流
    return row


# ---------------------------------------------------------------- 汇总
def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def aggregate(rows: list[dict]) -> dict:
    n = len(rows)
    exp_rows = [r for r in rows if r["has_expect"]]
    n_exp = len(exp_rows)

    hit1 = sum(1 for r in exp_rows if r["rank"] == 1)
    hit3 = sum(1 for r in exp_rows if r["rank"] is not None and r["rank"] <= 3)
    hitk = sum(1 for r in exp_rows if r["rank"] is not None)
    mrr = sum(1.0 / r["rank"] for r in exp_rows if r["rank"] is not None) / n_exp if n_exp else None

    refuse_rows = [r for r in rows if r["should_refuse"]]
    normal_rows = [r for r in rows if not r["should_refuse"]]
    refuse_accuracy = (
        sum(1 for r in refuse_rows if r["refusal"]) / len(refuse_rows) if refuse_rows else None
    )
    false_refusal_rate = (
        sum(1 for r in normal_rows if r["refusal"]) / len(normal_rows) if normal_rows else None
    )

    cited_rows = [r for r in normal_rows if r["citation_precision"] is not None]
    avg_citation_precision = _mean([r["citation_precision"] for r in cited_rows])
    citation_coverage = len(cited_rows) / len(normal_rows) if normal_rows else None

    judged = [r for r in rows if r.get("judge") and "error" not in r["judge"]]
    faithfulness = _mean([r["judge"].get("faithfulness") for r in judged])
    answer_relevance = _mean([r["judge"].get("answer_relevance") for r in judged])
    citation_supported = (
        sum(1 for r in judged if r["judge"].get("citation_supported")) / len(judged)
        if judged else None
    )

    return {
        "total": n,
        "retrieval": {
            "n_with_expect": n_exp,
            "hit@1": hit1 / n_exp if n_exp else None,
            "hit@3": hit3 / n_exp if n_exp else None,
            "hit@k": hitk / n_exp if n_exp else None,
            "mrr": mrr,
        },
        "refusal": {
            "n_should_refuse": len(refuse_rows),
            "refuse_accuracy": refuse_accuracy,
            "n_normal": len(normal_rows),
            "false_refusal_rate": false_refusal_rate,
        },
        "citation": {
            "n_cited_answers": len(cited_rows),
            "avg_citation_precision": avg_citation_precision,
            "citation_coverage_on_normal": citation_coverage,
        },
        "judge": {
            "n_judged": len(judged),
            "avg_faithfulness": faithfulness,
            "avg_answer_relevance": answer_relevance,
            "citation_supported_rate": citation_supported,
        },
        "avg_best_distance": _mean([r["best_distance"] for r in rows if r["best_distance"] is not None]),
        "avg_retry": _mean([r["retry"] for r in rows]),
    }


# ---------------------------------------------------------------- 输出
def _pct(v):
    return f"{v:.1%}" if isinstance(v, (int, float)) else "N/A"


def print_summary(metrics: dict, judge_mode: str):
    r, f, c, j = metrics["retrieval"], metrics["refusal"], metrics["citation"], metrics["judge"]
    print("\n" + "=" * 60)
    print(f"题数 {metrics['total']}（含 expect {r['n_with_expect']}）  评判模式：{judge_mode}")
    print("-" * 60)
    print(f"检索  Hit@1 {_pct(r['hit@1'])}  Hit@3 {_pct(r['hit@3'])}  "
          f"Hit@K {_pct(r['hit@k'])}  MRR {r['mrr']:.3f}" if r["mrr"] is not None else "检索：无 expect 题")
    print(f"拒答  库外正确拒答率 {_pct(f['refuse_accuracy'])}（{f['n_should_refuse']} 题）  "
          f"库内误拒答率 {_pct(f['false_refusal_rate'])}（{f['n_normal']} 题）")
    print(f"引用  平均引用精确率 {_pct(c['avg_citation_precision'])}（{c['n_cited_answers']} 个带引用答案）  "
          f"库内题引用覆盖率 {_pct(c['citation_coverage_on_normal'])}")
    if judge_mode == "llm":
        print(f"裁判  忠实度 {j['avg_faithfulness']:.2f}/5  相关性 {j['avg_answer_relevance']:.2f}/5  "
              f"引用有据率 {_pct(j['citation_supported_rate'])}（{j['n_judged']} 题）"
              if j["n_judged"] else "裁判：无成功结果")
    print("=" * 60)


def write_json(result: dict, ts: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"eval_generation_{ts}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def append_markdown(result: dict, ts: str, tag: str, judge_mode: str):
    m = result["metrics"]
    r, f, c, j = m["retrieval"], m["refusal"], m["citation"], m["judge"]
    hybrid = bool(result.get("run_meta", {}).get("hybrid"))
    mode_tag = "　混合BM25+RRF" if hybrid else "　纯向量"
    lines = [
        "",
        f"## {ts}　生成侧评估　{tag}{mode_tag}（评判：{judge_mode}）",
        "",
        f"- 题数：{m['total']}（含 expect {r['n_with_expect']}）",
        f"- 检索：Hit@1 {_pct(r['hit@1'])}、Hit@3 {_pct(r['hit@3'])}、"
        f"Hit@K {_pct(r['hit@k'])}、MRR {r['mrr']:.3f}" if r["mrr"] is not None else "- 检索：无 expect 题",
        f"- 拒答：库外正确拒答率 **{_pct(f['refuse_accuracy'])}**（{f['n_should_refuse']} 题）、"
        f"库内误拒答率 **{_pct(f['false_refusal_rate'])}**（{f['n_normal']} 题）",
        f"- 引用：平均引用精确率 **{_pct(c['avg_citation_precision'])}**、"
        f"库内题引用覆盖率 {_pct(c['citation_coverage_on_normal'])}",
    ]
    if judge_mode == "llm" and j["n_judged"]:
        lines.append(
            f"- LLM 裁判：忠实度 **{j['avg_faithfulness']:.2f}/5**、"
            f"相关性 **{j['avg_answer_relevance']:.2f}/5**、"
            f"引用有据率 **{_pct(j['citation_supported_rate'])}**（{j['n_judged']} 题）"
        )
    lines += [
        "",
        "| # | 类型 | 问题 | 检索排名 | 拒答 | 引用精确率 | 忠实度 | 相关性 | 答案摘要 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in result["rows"]:
        ans = (row["answer"] or "").replace("\n", " ").replace("|", "／")[:120]
        rank = f"@{row['rank']}" if row["rank"] else ("—" if row["has_expect"] else "N/A")
        cite = f"{row['citation_precision']:.0%}" if row["citation_precision"] is not None else "—"
        judge = row.get("judge") or {}
        faith = judge.get("faithfulness", "—") if "error" not in judge else "ERR"
        rel = judge.get("answer_relevance", "—") if "error" not in judge else "ERR"
        lines.append(
            f"| {row['id']} | {row['type']} | {row['q'].replace('|', '／')} | {rank} | "
            f"{'是' if row['refusal'] else '否'} | {cite} | {faith} | {rel} | {ans} |"
        )
    lines.append("")
    with open(REPORT_FILE, "a", encoding="utf-8") as fp:
        fp.write("\n".join(lines))


# ---------------------------------------------------------------- 主流程
def main():
    parser = argparse.ArgumentParser(description="RAG 生成侧答案质量评估")
    parser.add_argument("--questions", type=str, default=str(QUESTIONS_FILE),
                        help="题库 JSONL 路径，默认 eval/questions.jsonl")
    parser.add_argument("--judge", choices=["rules", "llm", "none"], default="rules",
                        help="rules=仅规则指标(默认,不额外调裁判)；llm=额外 LLM 裁判；none=只跑生成不评判")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 题（调试用，0=全部）")
    parser.add_argument("--delay", type=float, default=0.3, help="每题间隔秒数，防限流")
    parser.add_argument("--tag", type=str, default="", help="本次标记，写进报告标题")
    parser.add_argument("--no-report", action="store_true", help="只打印，不写 JSON / Markdown")
    parser.add_argument("--hybrid", action="store_true", help="启用 BM25+向量 RRF 混合检索（默认纯向量）")
    args = parser.parse_args()

    questions_path = Path(args.questions)
    if not questions_path.is_absolute():
        questions_path = PROJECT_ROOT / questions_path
    items = load_questions(questions_path)
    if args.limit > 0:
        items = items[: args.limit]

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.hybrid:
        # 运行时打开混合检索开关（graph_chat.retrieve_node 每次调用读取 config.USE_HYBRID）
        config.USE_HYBRID = True
    print(f"题库：{questions_path.name}，共 {len(items)} 题；评判模式：{args.judge}；"
          f"检索：{'混合BM25+RRF' if args.hybrid else '纯向量'}")
    print("正在构建 LangGraph 问答图（首次会初始化向量库与模型）...")
    graph = build_chat_graph()

    rows = []
    for i, item in enumerate(items, 1):
        qid = item.get("id", i)
        try:
            row = run_one(graph, item, run_id, args.judge, args.delay)
        except Exception as e:
            print(f"[{i}/{len(items)}] #{qid} 执行失败：{e}")
            row = {"id": qid, "q": item.get("q", ""), "error": str(e)[:200]}
        rows.append(row)
        flag = "拒答" if row.get("refusal") else f"rank={row.get('rank')}"
        print(f"[{i}/{len(items)}] #{qid} {flag:<8} {item.get('q', '')[:34]}")

    ok_rows = [r for r in rows if "error" not in r]
    metrics = aggregate(ok_rows)
    result = {
        "run_meta": {
            "run_id": run_id,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "questions_file": str(questions_path),
            "judge_mode": args.judge,
            "tag": args.tag,
            "hybrid": args.hybrid,
            "total_requested": len(items),
            "total_succeeded": len(ok_rows),
        },
        "metrics": metrics,
        "rows": rows,
    }

    print_summary(metrics, args.judge)

    if not args.no_report:
        json_path = write_json(result, run_id)
        append_markdown(result, run_id, args.tag, args.judge)
        print(f"\n机器可读结果：{json_path}")
        print(f"人读报告已追加：{REPORT_FILE}")


if __name__ == "__main__":
    main()
