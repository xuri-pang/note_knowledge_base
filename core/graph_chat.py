"""LangGraph 多节点 RAG 图：改写 → 检索 → 评分 →（生成 | 重试 | 拒答）。

为什么这里必须用「图」而不是一条 LCEL 链：

1. 有回边：评分不达标时放宽查询、退回检索再试一次。LCEL 是 DAG，物理上写不出回边。
2. 有分支：达标才生成；两轮都不达标直接拒答，不让模型拿不相关的片段硬编答案。
3. 有状态：会话消息交给 checkpointer 按 thread_id 持久化，多轮追问不用手工拼历史字符串。

节点分工（每个节点都是「state -> 局部更新」的纯函数，可单独测试）：
    rewrite   有问题历史才改写，把「它怎么办」补全成能独立检索的问句
    retrieve  向量召回 top-k，同时记录距离
    grade     计算最相似片段的距离，判断是否达标（将来可换成 gte-rerank 打分）
    retry     放宽查询（直接用原问题），重试计数 +1
    generate  拼上下文 + 生成答案，汇总来源文件
    refuse    两次都不达标，明确告知「笔记里没有」，不给幻觉答案
"""
from __future__ import annotations

import logging
import operator
import sys
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_community.chat_models.tongyi import ChatTongyi
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from core.chains import condense_chain, format_qa_docs, llm, qa_prompt
from core import config
from core.config import RETRIEVAL_THRESHOLD, RETRIEVE_K
from core.net_guard import FRIENDLY_TIP, NET_ERRORS, LLMCallError
from core.vector_service import get_vector_store

MAX_RETRY = 1  # 最多放宽重试几次，防止死循环

# 无向量路可判分的警告只打一次：每个请求都刷一遍会把日志淹掉
_NO_VECTOR_WARNED = False


def _warn_no_vector_route() -> None:
    global _NO_VECTOR_WARNED
    if not _NO_VECTOR_WARNED:
        _NO_VECTOR_WARNED = True
        logging.getLogger("note_kb.graph").warning(
            "当前检索路不含 vector（USE_ROUTES=%s），没有余弦距离可判阈值，"
            "grade 退化为「有召回即放行」。若需拒答能力，请保留 vector 路。",
            ",".join(config.MULTI_ROUTES),
        )


# ---------------------------------------------------------------- 流式模型
_stream_llm = None


def _get_stream_llm() -> ChatTongyi:
    """专门用于流式的模型实例。

    为什么不能复用 chains.py 里的 llm：那里被 with_retry_runnable 包成了
    RunnableLambda，它只会 `.invoke`，`.stream` 时退化成「一次性返回整段」，
    所以永远拿不到逐字 token。流式必须用真模型 + streaming=True。
    """
    global _stream_llm
    if _stream_llm is None:
        _stream_llm = ChatTongyi(
            model=config.CHAT_MODEL,
            api_key=config.DASHSCOPE_API_KEY,
            streaming=True,
        )
    return _stream_llm


def _stream_answer(inputs: dict) -> str:
    """逐字吐出答案，同时把片段推给调用方（stream_mode="custom"）。"""
    writer = get_stream_writer()
    chain = qa_prompt | _get_stream_llm() | StrOutputParser()
    pieces: list[str] = []
    try:
        for chunk in chain.stream(inputs):
            if chunk:
                pieces.append(chunk)
                writer({"type": "token", "text": chunk})
    except NET_ERRORS as e:
        raise LLMCallError(FRIENDLY_TIP) from e
    return "".join(pieces)


# ---------------------------------------------------------------- State
class ChatState(TypedDict, total=False):
    """整张图共享的一份数据。节点返回 dict，框架按 key 合并进来。"""

    # 会话消息：operator.add 是 reducer，多个节点都往里塞时是「追加」而不是「覆盖」
    messages: Annotated[list[BaseMessage], operator.add]
    question: str          # 本轮原始问题
    history_text: str      # 兼容旧调用方传入的历史字符串（可空）
    query: str             # 实际用于检索的查询（可能被改写）
    hits: list             # [(Document, distance), ...]
    best_distance: float   # 本轮最相似片段的距离
    vec_best_distance: float  # 混合检索时向量路全局 top1 距离（grade 阈值用，与 RRF 排序解耦）
    relevant: bool         # 评分结论
    retry: int             # 已重试次数
    stream: bool           # True 时生成节点逐字推送（HTTP 接口的流式模式）
    answer: str
    sources: list[str]


# ---------------------------------------------------------------- 工具
def _history_text(state: ChatState, skip_last_user: bool = False) -> str:
    """优先用 checkpointer 里的消息，退化时才用调用方传进来的字符串。

    skip_last_user：生成答案时用。rewrite 节点已经把本轮问题塞进 messages 了，
    这时再把它当「历史」喂一遍，等于问题在提示词里出现两次，容易让模型以为
    用户在重复追问。所以生成侧取 messages[:-1]。
    """
    msgs = state.get("messages") or []
    if skip_last_user and msgs and isinstance(msgs[-1], HumanMessage):
        msgs = msgs[:-1]
    if msgs:
        lines = [
            f"{'用户' if isinstance(m, HumanMessage) else 'AI'}：{m.content}"
            for m in msgs[-8:]
            if isinstance(m, (HumanMessage, AIMessage))
        ]
        if lines:
            return "\n".join(lines)
    return state.get("history_text") or ""


# ---------------------------------------------------------------- 节点
def rewrite_node(state: ChatState) -> dict:
    """把带代词/省略的追问补全成能独立检索的问句。"""
    question = state["question"]
    history = _history_text(state)
    update: dict = {"messages": [HumanMessage(content=question)], "retry": state.get("retry", 0)}

    if not history:
        update["query"] = question
        return update

    try:
        rewritten = (condense_chain.invoke({"history": history, "question": question}) or "").strip()
    except Exception:
        rewritten = ""  # 改写失败不阻断主流程，退回原问题
    update["query"] = rewritten or question
    return update


def retrieve_node(state: ChatState) -> dict:
    """召回 top-k。

    默认纯向量余弦距离（cosine 空间下距离 = 1 - cos，越小越相关）；
    开启 USE_HYBRID 后走五路 RRF 融合（向量 / BM25 / 节标题 / 文件名 / 字符 bigram）：
    hits 顺序为 RRF 降序（决定喂给生成节点的块顺序），第二项保留向量余弦距离
    （仅非向量路召回的块为 None）供 grade 判定。用哪几路由 config.MULTI_ROUTES 决定。
    """
    query = state.get("query") or state["question"]
    if config.USE_HYBRID:
        from core.hybrid_retriever import get_hybrid_retriever

        hits, vec_best = get_hybrid_retriever().search_chat(
            query,
            k=RETRIEVE_K,
            routes=config.MULTI_ROUTES,
            weights=config.ROUTE_WEIGHTS,
            per_route_top_n=config.ROUTE_TOP_N,
            rrf_k=config.HYBRID_RRF_K,
        )
        # vec_best 为向量路全局 top1 距离，grade 用它判阈值，避免 RRF 重排后 top-k 内 min 漂移
        return {"hits": hits, "vec_best_distance": vec_best}
    hits = get_vector_store().search_with_score(query, k=RETRIEVE_K)
    return {"hits": hits, "vec_best_distance": None}


def grade_node(state: ChatState) -> dict:
    """评分：目前用向量余弦距离阈值，将来换成 gte-rerank-v2 打分只需要改这一个函数。

    混合检索下 hits 第二项可能为 None（仅 BM25 召回、无向量距离的块），
    这里只对有向量距离的块取最小值。
    """
    hits = state.get("hits") or []
    # 混合检索优先用向量路全局 top1 距离（RRF 重排后的 top-k 内 min 会漂移）；
    # 纯向量路径没有该字段，退化为从 hits 距离取 min（二者等价）。
    vec_best = state.get("vec_best_distance")
    if vec_best is not None:
        return {"best_distance": float(vec_best),
                "relevant": float(vec_best) <= RETRIEVAL_THRESHOLD}

    distances = [float(score) for _, score in hits if score is not None]
    if not distances:
        if not hits:
            return {"best_distance": 9.9, "relevant": False}
        # 走到这里说明配置里没启向量路（USE_ROUTES 不含 vector），
        # 所有块都没有余弦距离。若照旧拒答，这类消融配置会 100% 拒答、
        # 完全不可用；改为「有召回即放行」，由生成侧的提示词兜住无关内容。
        _warn_no_vector_route()
        return {"best_distance": 9.9, "relevant": True}
    best = min(distances)
    return {"best_distance": float(best), "relevant": best <= RETRIEVAL_THRESHOLD}


def retry_node(state: ChatState) -> dict:
    """退一步：丢掉改写结果，直接用原问题再检索一次。"""
    return {"query": state["question"], "retry": state.get("retry", 0) + 1}


def generate_node(state: ChatState) -> dict:
    docs = [d for d, _ in (state.get("hits") or [])]
    inputs = {
        "context": format_qa_docs(docs),
        "history": _history_text(state, skip_last_user=True) or "（这是第一轮提问，暂无历史）",
        "question": state["question"],
    }
    streaming = bool(state.get("stream"))
    # 流式模式逐字推给调用方，非流式仍走原来的 invoke（Streamlit 那条路完全不受影响）
    answer = _stream_answer(inputs) if streaming else (qa_prompt | llm | StrOutputParser()).invoke(inputs)

    sources: list[str] = []
    for d in docs:
        meta = d.metadata or {}
        src = meta.get("origin_file") or meta.get("file_name")
        if src and src not in sources:
            sources.append(src)

    if streaming:
        # 告诉调用方「正文结束，这些是来源」，避免它自己再猜
        get_stream_writer()({"type": "end", "sources": sources, "refused": False})

    return {"answer": answer, "sources": sources, "messages": [AIMessage(content=answer)]}


def refuse_node(state: ChatState) -> dict:
    answer = (
        f"你的笔记中没有找到相关内容。\n\n"
        f"（最接近的片段距离 {state.get('best_distance', 9.9):.2f}，"
        f"未达到可信阈值 {RETRIEVAL_THRESHOLD}；已放宽查询重试 {state.get('retry', 0)} 次。）"
    )
    if state.get("stream"):
        writer = get_stream_writer()
        # 拒答文案也走 token 推给前端，否则界面上只有一句「没有相关内容」，看不到原因
        writer({"type": "token", "text": answer})
        writer({"type": "end", "sources": [], "refused": True})
    return {"answer": answer, "sources": [], "messages": [AIMessage(content=answer)]}


# ---------------------------------------------------------------- 路由
def route_after_grade(state: ChatState) -> Literal["generate", "retry", "refuse"]:
    """条件边：返回的是「下一个节点的名字」，不是 True/False。"""
    if state.get("relevant"):
        return "generate"
    if state.get("retry", 0) < MAX_RETRY:
        return "retry"
    return "refuse"


# ---------------------------------------------------------------- 建图
def build_chat_graph():
    builder = StateGraph(ChatState)

    builder.add_node("rewrite", rewrite_node)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("grade", grade_node)
    builder.add_node("retry", retry_node)
    builder.add_node("generate", generate_node)
    builder.add_node("refuse", refuse_node)

    builder.add_edge(START, "rewrite")
    builder.add_edge("rewrite", "retrieve")
    builder.add_edge("retrieve", "grade")
    # 唯一的岔路口：达标生成 / 不达标重试 / 重试过仍不达标拒答
    builder.add_conditional_edges(
        "grade",
        route_after_grade,
        {"generate": "generate", "retry": "retry", "refuse": "refuse"},
    )
    builder.add_edge("retry", "retrieve")  # ← 回边：LCEL 做不到的就是这一根
    builder.add_edge("generate", END)
    builder.add_edge("refuse", END)

    # checkpointer：每走完一个节点存一份快照，按 thread_id 取回 → 多轮记忆
    return builder.compile(checkpointer=InMemorySaver())


# ---------------------------------------------------------------- 便捷调用
_GRAPH = None


def get_graph():
    """进程内单例：图（以及它内部的 checkpointer）只建一次。

    每次调用都 build_chat_graph() 会重新 new 一个 InMemorySaver，
    等于每个问题都是全新会话，多轮记忆直接失效。
    """
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build_chat_graph()
    return _GRAPH


def ask(question: str, thread_id: str = "default", history_text: str = "") -> dict:
    """一次提问的封装：显式传 thread_id，同一个 thread 的追问自动带上历史。"""
    out = get_graph().invoke(
        {"question": question, "history_text": history_text, "retry": 0},
        config={"configurable": {"thread_id": thread_id}},
    )
    return {"answer": out.get("answer", ""), "sources": out.get("sources", []),
            "best_distance": out.get("best_distance"), "relevant": out.get("relevant"),
            "retry": out.get("retry", 0)}


if __name__ == "__main__":
    # 手工验证：python -m core.graph_chat "虚拟环境是什么"
    q = sys.argv[1] if len(sys.argv) > 1 else "虚拟环境是什么"
    r = ask(q, thread_id="cli-test")
    print(f"\n问题：{q}")
    print(f"最相似距离：{r['best_distance']:.4f}　达标：{r['relevant']}　重试：{r['retry']}")
    print(f"来源：{r['sources']}")
    print(f"\n回答：\n{r['answer']}")