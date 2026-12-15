"""文档解析与切分。

切分策略是「两道工序」：

1. 先按中文大序号（一. / 一、）把全文切成若干「节」；
   没有标题的文件，整篇视为一节。
2. 再在每一节**内部**装块：优先在空行段落处切，段落装不下才降级到
   句末标点 → 单换行 → 逗号 → 逐字符。
3. 最后把短于 MIN_CHUNK 的碎片与相邻块合并。

这样做的原因：一节之内的内容主题相近，跨节混装会把向量稀释掉，
导致「明明是相关内容却召不回来」。切分只发生在入库阶段，检索时
直接消费已经切好的块。
"""
import re
from pathlib import Path

from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# ---------- 切分参数 ----------

# 节边界：行首是「一.」「一、」「十二.」这类中文序号，后面必须跟实质内容
# 用零宽断言 (?=...) 保证序号本身不被吃掉
TITLE_RE = re.compile(r"(?=^[一二三四五六七八九十]+\s*[.、]\s*\S)", re.M)

# 节内部的切分优先级，从上到下逐级降级
SECTION_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=550,
    chunk_overlap=80,
    separators=[
        r"\n\s*\n",                    # 空行分段
        "。", "！", "？", "；", "…",     # 中文句末标点
        r"\n",                         # 单换行（列表项、代码行）
        "，", "、",                     # 逗号
        "",                            # 逐字符兜底
    ],
    is_separator_regex=True,
    keep_separator=True,
)

MIN_CHUNK = 150   # 小于这个字数的碎片，与相邻块合并


def _split_text(text: str) -> list[str]:
    """先把全文切成节，再在每节内部切块，最后合并小碎片。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")   # 统一换行符

    sections = [s for s in TITLE_RE.split(text) if s.strip()] or [text]

    pieces: list[str] = []
    for sec in sections:
        pieces.extend(SECTION_SPLITTER.split_text(sec))

    merged: list[str] = []
    for p in pieces:
        # 相邻两块里只要有一块低于下限，就合并到前一块（谁瘦谁被吞）；
        # 两块都合格则互不干涉，避免块被无谓地撑到接近上限。
        if (merged
                and (len(merged[-1]) < MIN_CHUNK or len(p) < MIN_CHUNK)
                and len(merged[-1]) + len(p) + 1 <= 550):
            merged[-1] = merged[-1] + "\n" + p
        else:
            merged.append(p)

    # 第二遍：极短碎片（不足 30 字，通常是单独一行的标题）无条件并入上一块，
    # 否则它会变成一条没有任何检索价值的记录
    final: list[str] = []
    for p in merged:
        if final and len(p.strip()) < 30:
            final[-1] = final[-1] + "\n" + p
        else:
            final.append(p)
    return final


def load_document(file_path: str) -> list[Document]:
    """读取文件并按「节 → 块」两级切分，返回 Document 列表。"""
    p = Path(file_path)
    suffix = p.suffix.lower()

    if suffix == ".pdf":
        loader = PyPDFLoader(file_path)
    elif suffix in (".md", ".txt"):
        loader = TextLoader(file_path, encoding="utf-8")
    else:
        raise Exception("仅支持 .txt .md .pdf 文件")

    docs = loader.load()

    result: list[Document] = []
    for doc in docs:
        for piece in _split_text(doc.page_content):
            result.append(Document(page_content=piece, metadata=dict(doc.metadata)))
    return result