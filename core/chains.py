import json
from datetime import datetime
from pathlib import Path
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_community.chat_models.tongyi import ChatTongyi
from core.vector_service import get_vector_store
from core.config import CATALOG_FILE, CHAT_MODEL, DASHSCOPE_API_KEY

# 显式传入 api_key，不依赖进程里的 DASHSCOPE_API_KEY 环境变量
llm = ChatTongyi(model=CHAT_MODEL, api_key=DASHSCOPE_API_KEY)
vs = get_vector_store()

# ========== 链路1：上传时：自动分类、打标签、提取目录 ==========
catalog_extract_prompt = ChatPromptTemplate.from_messages([
    ("system", """你是笔记整理助手。阅读下面笔记内容，**只输出严格JSON，不要任何额外文字**。
输出模板：
{{
    "category": "一级分类，例如Python、LangChain、高数、生活笔记",
    "tags": ["标签1","标签2","标签3"],
    "toc": "笔记内部目录，提取标题、小标题，换行分隔"
}}"""),
    ("user", "笔记内容：\n{content}")
])

def parse_json_output(text: str) -> dict:
    start = text.find("{")
    end = text.rfind("}") + 1
    return json.loads(text[start:end])

catalog_chain = catalog_extract_prompt | llm | StrOutputParser() | RunnableLambda(parse_json_output)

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
    with open(CATALOG_FILE, "a", encoding="utf-8") as f:
        f.write("\n".join(lines))

# ========== 链路2：检索查阅 + AI校验补漏链路（支持筛选） ==========
check_prompt = ChatPromptTemplate.from_messages([
    ("system", """你是检索校验助手。
用户关键词：{query}
已经检索到的文档片段：{docs_text}
全局目录：{global_catalog}

资料格式说明（重要）：
- 每段【原文】= 用户自己写的笔记正文，是唯一可信内容；
- 每段【AI标注分类/标签/目录】= 系统模型自动生成的辅助标记，不是笔记原文，不得当作原文引用。

任务：
1. 剔除无关片段；
2. 根据全局目录，检查同分类、同标签下有没有相关笔记遗漏；
3. 整理输出：分类、标签、目录、相关原文片段；
4. 每条片段必须注明来源文件名，格式：来自《文件名》。
⚠️ 禁止编造不存在的文档；不得把 AI 标注内容冒充为笔记原文。"""),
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
qa_prompt = ChatPromptTemplate.from_messages([
    ("system", """你是个人笔记问答助手，只能基于【参考资料】回答。

【参考资料】里每段都是用户自己写的原始笔记，并带有来源文件名。规则：
1. 只依据参考资料作答；资料里没有的内容，直接回复"你的笔记中没有相关内容"，禁止编造或用外部知识补充。
2. 凡是基于某段笔记得出的结论，必须注明来源，格式：来自《文件名》。
3. 不要把系统标注的分类、标签当作笔记原文引用。
4. 如果不同笔记之间有冲突，明确指出冲突并分别标注来源。

参考资料：
{context}"""),
    ("system", "以下是本次对话的历史记录（仅用于理解上下文，不作为事实依据）：\n{history}"),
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
    retriever = vs.get_retriever()
    chain = (
        {
            "context": RunnableLambda(lambda x: x["question"]) | retriever | format_qa_docs,
            "history": RunnableLambda(lambda x: x["history"]),
            "question": RunnableLambda(lambda x: x["question"])
        }
        | qa_prompt
        | llm
        | StrOutputParser()
    )
    return chain
