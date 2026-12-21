"""文档解析与切分。

切分是「三级工序」：

1. 先按中文大序号（一. / 一、）把全文切成若干「节」；
   没有标题的文件，整篇视为一节。
2. 再在每一节**内部**装块：优先在空行段落处切，段落装不下才降级到
   句末标点 → 单换行 → 逗号 → 逐字符。块硬上限 550、重叠 80。
3. 最后在**每一节内部**做「合并修复」，规则见下。

合并规则（闭环六条）：

    R0 作用域：只在单个「节」内合并，任何时候不跨节
              （唯一例外：第一个标题之前的整篇标题，极短时前置到下一节首块）
    R1 方向  ：单向「左吞右」，右块追加到左块尾部，顺序不变
    R2 触发  ：左块 < 150 或右块 < 150，任一成立即进入判定
    R3 容量  ：左 + 右 + 1 <= 550 才允许合并，长度按 strip() 后计
    R4 装不下：不合并，右块独立成块，写 info 日志（长度 + 前 30 字）
    R5 去重  ：拼接前剥掉右块头部与左块尾部重复的 overlap 段（最多 80 字）
    R6 二遍  ：< 30 且同节 且不超 550，三条同时满足才并入前块，否则保留

为什么这样合并：切分器是贪心装满的，节尾常留下很短的残尾；这种块单独
入库既召不回、又白占一条记录。合并只在节内做，是因为跨节拼接会把两个
主题的向量混在一起——这正是分节要避免的事。

为什么 R6 不再「无条件并入」：没有容量上限的合并必然突破 550、必然跨节，
「无条件」和「有上限」本身矛盾，所以改成三条同时满足。

为什么表格/代码块不参与合并：它们是有结构的单元，粘进正文后既破坏表格、
又让该块的向量变得不纯，宁可让它独立成块。
"""
import logging
import re
from pathlib import Path

from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

logger = logging.getLogger("note_kb.document_loader")

# ---------- 切分参数 ----------

# 节边界：行首是「一.」「一、」「十二.」这类中文序号。
# 允许行首缩进（笔记里经常带 Tab / 空格），用零宽断言保证序号本身不被吃掉。
TITLE_RE = re.compile(r"(?=^[ \t]*[一二三四五六七八九十]+\s*[.、]\s*\S)", re.M)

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

# ---------- 合并参数 ----------

MAX_CHUNK = 550   # 硬上限：任何块都不超过这个长度
OVERLAP = 80      # 切分时产生的重叠长度，也是去重时最多回剥的长度
MIN_CHUNK = 150   # 低于此长度，触发合并判定
TINY_CHUNK = 30   # 低于此长度的极小块，二遍时优先并入前块

# 软上限：块长到这个值就不再吃新内容（0 或等于 MAX_CHUNK 表示关闭）。
# 默认关闭，因为它在合并层会制造更多「两边都装不下」的孤立短块；
# 真要启用，应该改 SECTION_SPLITTER 的 chunk_size 去做 A/B，而不是卡在合并这一步。
SOFT_CHUNK = MAX_CHUNK

# 代码块、表格的识别：这两类单元不参与合并
_FENCE_RE = re.compile(r"```")
_TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")


def _size(text: str) -> int:
    """长度一律按去掉首尾空白后计，避免缩进和空行挤占 550 的预算。"""
    return len(text.strip())


def _strip_overlap(prev: str, cur: str) -> str:
    """剥掉 cur 头部与 prev 尾部重复的 overlap 文本（R5）。

    切分器会把上一块的末尾若干字复制到下一块开头，直接拼接会让这段文字
    在同一个块里出现两次，也白占了 550 的预算。
    只认长度 >= 8 的重合，避免一二个字的巧合把正常内容吃掉。
    """
    limit = min(OVERLAP, len(prev), len(cur))
    for n in range(limit, 7, -1):
        if prev.endswith(cur[:n]):
            rest = cur[n:]
            return rest.lstrip("\n") if rest.strip() else cur
    return cur


def _is_isolated(text: str) -> bool:
    """表格 / 代码块：结构单元，不参与合并。"""
    s = text.strip()
    if _FENCE_RE.search(s):
        return True
    lines = [ln for ln in s.splitlines() if ln.strip()]
    if len(lines) >= 2:
        table_lines = sum(1 for ln in lines if _TABLE_LINE_RE.match(ln))
        if table_lines >= 2:
            return True
    return False


def _split_sections(text: str) -> list[tuple[str, str]]:
    """按中文大序号切节，返回 [(节标题, 节正文), ...]。

    第一个标题之前的内容（前言）标题记为空串；没有标题的文件整篇一节。
    """
    matches = list(TITLE_RE.finditer(text))
    if not matches:
        return [("", text)] if text.strip() else []

    sections: list[tuple[str, str]] = []
    head = text[:matches[0].start()]
    if head.strip():
        sections.append(("", head))

    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end]
        title = body.split("\n", 1)[0].strip()
        if body.strip():
            sections.append((title, body))
    return sections


def _log_stranded(piece: str) -> None:
    """R4：短块两侧都装不下，明确记下来，别让它悄悄留在库里。"""
    logger.info(
        "短块两侧均装不下，独立保留 | %d 字 | %s",
        _size(piece),
        piece.strip()[:30].replace("\n", " "),
    )


def _merge_section(pieces: list[str]) -> list[str]:
    """在单个节内部执行 R1–R6 的合并修复。"""
    merged: list[str] = []
    for p in pieces:
        if not merged:
            merged.append(p)
            continue

        prev = merged[-1]
        p = _strip_overlap(prev, p)          # R5
        if not p.strip():
            continue

        # 表格 / 代码块不参与合并，各自独立
        if _is_isolated(prev) or _is_isolated(p):
            merged.append(p)
            continue

        prev_len, cur_len = _size(prev), _size(p)

        # R2：两侧都够长，互不干涉，避免块被无谓地撑到接近上限
        if prev_len >= MIN_CHUNK and cur_len >= MIN_CHUNK:
            merged.append(p)
            continue

        # 软上限：左块已接近偏好尺寸，不再吃新内容
        if SOFT_CHUNK and prev_len >= SOFT_CHUNK:
            merged.append(p)
            if cur_len < MIN_CHUNK:
                _log_stranded(p)
            continue

        # R3 + R4：装得下就合并，装不下就让右块独立
        if prev_len + cur_len + 1 <= MAX_CHUNK:
            merged[-1] = prev + "\n" + p
        else:
            merged.append(p)
            if cur_len < MIN_CHUNK:
                _log_stranded(p)

    # R6 第二遍：极短碎片，三条同时满足才并入前块
    final: list[str] = []
    for p in merged:
        can_merge = (
            final
            and _size(p) < TINY_CHUNK
            and not _is_isolated(final[-1])
            and not _is_isolated(p)
            and _size(final[-1]) + _size(p) + 1 <= MAX_CHUNK
        )
        if can_merge:
            final[-1] = final[-1] + "\n" + p
        else:
            if _size(p) < TINY_CHUNK and final:
                _log_stranded(p)
            final.append(p)

    return final


def document_chunks(text: str) -> list[tuple[str, str]]:
    """切分入口：返回 [(块正文, 所属节标题), ...]。

    工序：补行尾符 → 切节 → 节内装块 → 节内合并修复。
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    blocks: list[tuple[str, list[str]]] = []
    for title, body in _split_sections(text):
        pieces = _merge_section(SECTION_SPLITTER.split_text(body))
        blocks.append((title, [p for p in pieces if p.strip()]))

    # 唯一一处跨节处理：第一个标题之前若只剩一块、且极短（如「文件上传---切分问题」），
    # 那它是整篇的标题而不是一节内容，前置到下一节首块，避免留下一条没有检索价值的记录。
    if (len(blocks) >= 2 and blocks[0][0] == "" and len(blocks[0][1]) == 1
            and _size(blocks[0][1][0]) < TINY_CHUNK):
        head = blocks[0][1][0].strip()
        nxt = blocks[1][1]
        if nxt and _size(nxt[0]) + _size(head) + 1 <= MAX_CHUNK:
            nxt[0] = head + "\n" + nxt[0]
            blocks = blocks[1:]

    result: list[tuple[str, str]] = []
    for title, pieces in blocks:
        result.extend((piece, title) for piece in pieces)
    return result


def _split_text(text: str) -> list[str]:
    """兼容旧接口：只返回块正文，不带节标题。"""
    return [piece for piece, _ in document_chunks(text)]


def load_document(file_path: str) -> list[Document]:
    """读取文件并按「节 → 块」两级切分，返回 Document 列表。

    metadata 里额外写入 section_title（所属节标题）与 chunk_index（全文内序号）：
    后续要给块做「标题注入」或者按节回填父块，都靠这两个字段。
    """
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
    idx = 0
    for doc in docs:
        for piece, title in document_chunks(doc.page_content):
            meta = dict(doc.metadata)
            meta["section_title"] = title
            meta["chunk_index"] = idx
            idx += 1
            result.append(Document(page_content=piece, metadata=meta))

    # 输出三个数：总块数、孤立短块数、超限块数（超限应为 0）
    short = sum(1 for d in result if _size(d.page_content) < MIN_CHUNK)
    over = sum(1 for d in result if _size(d.page_content) > MAX_CHUNK)
    logger.info(
        "切分完成 %s：%d 块 | < %d 字 %d 块 | > %d 字 %d 块",
        p.name, len(result), MIN_CHUNK, short, MAX_CHUNK, over,
    )
    return result
