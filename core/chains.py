import json
import re
from datetime import datetime
from pathlib import Path
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_community.chat_models.tongyi import ChatTongyi
from core.vector_service import get_vector_store
from core.config import CATALOG_FILE, CHAT_MODEL, DASHSCOPE_API_KEY, get_logger
from core.net_guard import with_retry_runnable

logger = get_logger("chains")

# 显式传入 api_key，不依赖进程里的 DASHSCOPE_API_KEY 环境变量
# 外面包一层网络重试：DNS 抖动 / 连接被拒时会自动重试 4 次，而不是直接崩掉
_raw_llm = ChatTongyi(model=CHAT_MODEL, api_key=DASHSCOPE_API_KEY)
llm = with_retry_runnable(_raw_llm)
vs = get_vector_store()

# ========== 链路1：上传时：自动分类、打标签、提取目录 ==========
catalog_extract_prompt = ChatPromptTemplate.from_messages([
    ("system", """你是笔记整理助手。阅读下面笔记内容，**只输出严格JSON，不要任何额外文字**。
输出模板：
{{
    "category": "分类名，必须优先从给定规范分类中选择最贴切的一个",
    "tags": ["标签1","标签2","标签3"],
    "toc": "笔记内部目录，提取标题、小标题，换行分隔"
}}

分类规则：
1. 规范分类列表（除非确实都不匹配，否则只能从中选择）：{allowed_categories}
2. 优先选择列表中最贴切的分类；不要把列表里已有的分类改写成近义名（例如不要把「Python基础」写成「Python入门」，不要把「Prompt工程」写成「提示词工程」）。
3. 若笔记主题确实不属于任何规范分类，才输出一个简短的新一级分类名（中文、不超过6个字、不要带「基础/进阶」等冗余后缀），并在 tags 中补充具体标签。
4. 分类反映笔记的主要主题；一篇笔记只给一个分类。"""),
    ("user", "笔记内容：\n{content}")
])

def parse_json_output(text: str) -> dict:
    start = text.find("{")
    end = text.rfind("}") + 1
    if start < 0 or end <= start:
        raise ValueError(f"模型未返回可解析的 JSON：{text[:200]!r}")
    return json.loads(text[start:end])


def normalize_catalog_payload(raw) -> dict:
    """把模型输出收敛成固定 schema：{category: str, tags: list[str], toc: str}。

    为什么需要这一步：模型偶尔会返回缺字段、类型不对的 JSON，常见三种：
      - tags 给成字符串 "RAG,向量检索"（而不是数组）；
      - 少了 toc 字段；
      - 整个返回不是 dict。

    原来的代码直接把模型输出透传给 append_to_global_catalog，
    那里写的是 res["toc"] / res["tags"] / res['category'] —— 少一个就是 KeyError，
    而此刻文件已经落盘、块已经写进向量库，属于「脏数据 + 上传失败」的组合。

    这里做兜底后，字段缺失只会退化成空值，上传照常完成，用户可以之后在笔记管理里补。
    """
    if not isinstance(raw, dict):
        logger.warning("模型返回的不是 JSON 对象（%s），按缺省值处理", type(raw).__name__)
        raw = {}

    category = raw.get("category")
    category = "" if category is None else str(category).strip()

    tags = raw.get("tags")
    if isinstance(tags, str):
        # "RAG,向量检索" → ["RAG", "向量检索"]
        tags = [t.strip() for t in re.split(r"[,，、;；\s]+", tags) if t.strip()]
    elif isinstance(tags, (list, tuple)):
        tags = [str(t).strip() for t in tags if str(t).strip()]
    else:
        if tags is not None:
            logger.warning("tags 字段类型异常（%s），按空列表处理", type(tags).__name__)
        tags = []
    tags = tags[:8]

    toc = raw.get("toc")
    if isinstance(toc, (list, tuple)):
        toc = "\n".join(str(t).strip() for t in toc if str(t).strip())
    elif toc is None:
        toc = ""
    else:
        toc = str(toc).strip()

    return {"category": category, "tags": tags, "toc": toc}


catalog_chain = (
    catalog_extract_prompt
    | llm
    | StrOutputParser()
    | RunnableLambda(parse_json_output)
    | RunnableLambda(normalize_catalog_payload)
)


def normalize_category(raw: str, allowed: list[str]) -> tuple[str, bool]:
    """校验 AI 输出的分类是否在规范白名单内。

    - 精确命中（含忽略大小写/空格的宽松匹配）：返回标准分类名与 True；
    - 不在白名单：保留 AI 原值并记录 warning（不阻断上传，便于后续人工收敛），返回 False。
    """
    if not raw or not str(raw).strip():
        return "未分类", False
    cat = str(raw).strip()
    if cat in allowed:
        return cat, True
    normalized = {c.lower().replace(" ", ""): c for c in allowed}
    hit = normalized.get(cat.lower().replace(" ", ""))
    if hit:
        return hit, True
    logger.warning("AI 输出了白名单外的新分类：%r（保留原值，建议在笔记管理中人工收敛）", cat)
    return cat, False


def remove_from_global_catalog(file_name: str) -> bool:
    """从全局目录里删掉某个文件的条目，返回是否真的删到了。

    目录是「---」分隔的 Markdown 分块，每块以「## 文件名」开头。
    实现上切分时把分隔符也一起保留，重建时只丢掉命中的那一块 + 它前面的分隔符，
    其余字节原样不动——避免「删一条就顺手把整个文件的排版重写一遍」。
    按块精确比对文件名，也避免「A.txt」误删「A.txt.bak」这类子串问题。
    """
    path = Path(CATALOG_FILE)
    if not path.exists():
        return False

    text = path.read_text(encoding="utf-8")
    # 捕获组保留分隔符：parts = [前言, 分隔符1, 块1, 分隔符2, 块2, ...]
    parts = re.split(r"(?m)^(---[ \t]*)$", text)

    kept = [parts[0]]
    removed = False
    for i in range(1, len(parts) - 1, 2):
        separator, block = parts[i], parts[i + 1]
        match = re.search(r"(?m)^##\s+(.+?)\s*$", block)
        if match and match.group(1).strip() == file_name:
            removed = True
            # 追加时在「---」前补过一个换行，删除时一并带走，否则每删一条都会多留一个空行
            if kept[-1].endswith("\n"):
                kept[-1] = kept[-1][:-1]
            continue
        kept.append(separator)
        kept.append(block)

    if removed:
        path.write_text("".join(kept), encoding="utf-8")
        logger.info("目录已移除条目：%s", file_name)
    return removed


def append_to_global_catalog(file_name: str, res: dict):
    # 第二层标注：目录文件里明确区分「原文」与「AI生成」，并用 Markdown 保证换行可读
    toc_lines = [l.strip() for l in str(res["toc"]).splitlines() if l.strip()]
    lines = [
        "",
        "---",
        "",
        f"## {file_name}",
        "",
        "- **内容类型**：用户原始笔记（正文人工撰写，模型未改写）",
        f"- **分类（AI生成）**：{res['category']}",
        f"- **标签（AI生成）**：{'、'.join(res['tags'])}",
        f"- **入库时间**：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "**本篇目录（AI生成）**",
        "",
    ]
    for i, line in enumerate(toc_lines, 1):
        lines.append(f"{i}. {line}")
    lines += [
        "",
        f"> 标注「（AI生成）」的字段由模型 {CHAT_MODEL} 自动抽取，仅用于检索与分类辅助，"
        f"不代表笔记原文；引用内容请以上传文件正文为准。",
        "",
    ]
    # 先清掉同名旧条目：同一篇笔记更新重传时，目录里不会留下两份
    remove_from_global_catalog(file_name)
    with open(CATALOG_FILE, "a", encoding="utf-8") as f:
        f.write("\n".join(lines))

# ========== 链路2：检索查阅 + AI校验补漏链路（支持筛选） ==========
check_prompt = ChatPromptTemplate.from_messages([
    ("system", """你是检索结果整理助手。只输出整理后的结果，禁止输出任何思考过程、步骤标题、自问自答、emoji。

用户关键词：{query}

已检索到的文档片段：
{docs_text}

全局目录（仅用于判断是否有同分类的相关笔记，不要逐条分析它）：
{global_catalog}

要求：
1. 只保留与关键词真正相关的片段，无关的直接丢掉，不要解释为什么丢掉；
2. 每条相关结果按固定格式输出，原文摘录必须是笔记原样文字，不得改写；
3. 如果一条相关的都没有，只输出这一句：
未在笔记库中找到与该关键词相关的内容

输出格式（有结果时，严格照此写，几条就写几段）：
### 《文件名》
- 分类：xxx
- 标签：xxx
- 原文摘录：xxx

禁止事项：
- 禁止出现「步骤1」「逐条审查」「关键发现」「结论：」这类分析性文字
- 禁止输出任何 emoji 符号
- 禁止编造不存在的文件
- 禁止把 AI 生成的分类、标签当作笔记原文摘录"""),
])

def format_docs(docs):
    # 第三层标注：喂给模型的上下文里，逐段标明来源和内容属性
    out = ""
    for i, d in enumerate(docs, 1):
        m = d.metadata
        out += (
            f"---\n【片段{i}】\n"
            f"【来源文件】{m.get('origin_file') or m.get('file_name', '未知')}\n"
            f"【内容属性】用户原始笔记（人工撰写，未改写）\n"
            f"【AI标注分类】{m.get('ai_category', '无')}\n"
            f"【AI标注标签】{m.get('ai_tags', '无')}\n"
            f"【原文】{d.page_content}\n"
        )
    return out

def read_catalog() -> str:
    if not Path(CATALOG_FILE).exists():
        return "暂无目录"
    return Path(CATALOG_FILE).read_text(encoding="utf-8")

def build_search_chain(category_filter=None, tag_filter=None):
    retriever = vs.get_retriever(category=category_filter, tags=tag_filter)
    chain = (
        {
            "query": RunnablePassthrough(),
            "docs_text": RunnablePassthrough() | retriever | format_docs,
            "global_catalog": lambda x: read_catalog()
        }
        | check_prompt
        | llm
        | StrOutputParser()
    )
    return chain

# ========== 链路3：基础RAG问答链（给LangGraph调用） ==========
# 3-1 问题改写：把「接着上一轮追问」的省略句补全成能独立检索的问句
condense_prompt = ChatPromptTemplate.from_messages([
    ("system", """你在为多轮问答系统做「问题改写」。
根据对话历史，把用户最新这句话改写成一句**不依赖上下文也能看懂**的完整问句。

规则：
1. 如果最新这句本身已经完整（没有代词、没有省略），原样返回；
2. 把「它」「这个」「那怎么办」这类指代补全为历史里对应的具体事物；
3. 不要回答问题，不要解释，不要加引号，只输出改写后的那一句话。"""),
    ("system", "对话历史：\n{history}"),
    ("human", "{question}")
])

condense_chain = condense_prompt | llm | StrOutputParser()

qa_prompt = ChatPromptTemplate.from_messages([
    ("system", """你是个人笔记问答助手，只能基于【参考资料】回答。

【参考资料】里每段都是用户自己写的原始笔记，并带有来源文件名。规则：
1. 只依据参考资料作答；资料里没有的内容，直接回复"你的笔记中没有相关内容"，禁止编造或用外部知识补充。
2. 凡是基于某段笔记得出的结论，必须注明来源，格式：来自《文件名》。
3. 不要把系统标注的分类、标签当作笔记原文引用。
4. 如果不同笔记之间有冲突，明确指出冲突并分别标注来源。
5. 如果用户问的是「这个知识点来自哪个文件」这类来源问题，优先依据对话历史里已标注的「本条回答参考的文件」作答，不必重新检索，也不要因为检索结果里出现别的文件就改口。

参考资料：
{context}"""),
    ("system", "以下是本次对话的历史记录（仅用于理解上下文，不作为事实依据；其中「本条回答参考的文件」是上一轮真实检索到的来源）：\n{history}"),
    ("human", "{question}")
])

def format_qa_docs(docs):
    # 第三层标注：带来源聚合，供问答链使用
    if not docs:
        return "（未检索到任何相关资料）"
    parts = []
    for i, d in enumerate(docs, 1):
        m = d.metadata
        src = m.get("origin_file") or m.get("file_name", "未知文件")
        parts.append(f"[资料{i}] 来源：《{src}》（用户原始笔记）\n{d.page_content}")
    return "\n\n".join(parts)

def build_qa_chain():
    """问答链：输入 {"question", "history"}，输出 {"answer": 回答, "sources": [来源文件名...]}

    内部顺序：有历史先改写问题 -> 检索 -> 拼上下文 -> 生成回答 -> 汇总来源文件
    """
    retriever = vs.get_retriever()

    def retrieve_and_answer(x: dict) -> dict:
        question = x["question"]
        history = (x.get("history") or "").strip()

        # 1. 有历史时先做问题改写，否则「它有什么好处」这类追问检索不到东西
        query = question
        if history:
            try:
                query = (condense_chain.invoke(
                    {"history": history, "question": question}
                ) or "").strip() or question
            except Exception:
                query = question

        # 2. 检索
        docs = retriever.invoke(query)
        context = format_qa_docs(docs)

        # 3. 生成回答
        answer = (qa_prompt | llm | StrOutputParser()).invoke({
            "context": context,
            "history": history or "（这是第一轮提问，暂无历史）",
            "question": question,
        })

        # 4. 汇总来源文件（去重、保持检索顺序），供界面展示"回答来自哪里"
        sources = []
        for d in docs:
            meta = d.metadata or {}
            src = meta.get("origin_file") or meta.get("file_name")
            if src and src not in sources:
                sources.append(src)

        return {"answer": answer, "sources": sources}

    return RunnableLambda(retrieve_and_answer)
