"""多路混合检索：向量 / BM25 / 节标题 / 文件名 / 字符 n-gram，五路 RRF 融合。

为什么要多路（单路与双路各自的短板）：
- **向量路**擅长语义近义（口语「向量库那个类」能联想到向量存储），
  但对精确词面不敏感：`json.loads`、`429`、`insert()`、`Hit@K` 这类
  关键词，以及篇幅很短的笔记，容易被内容更丰富的长笔记挤占排名。
- **BM25 路**擅长精确词频匹配，但依赖分词质量：jieba 会把「虚拟环境」
  切成一个词，查询里写「虚拟 环境」就命中不了；错别字、缩写同样失效。
- **节标题路**：笔记用「一.」「二、」分节，`section_title` 本身就是一句
  压缩过的摘要。用户问「去重的三个函数是什么」，节标题里的「md5去重」
  往往比正文更直接命中——这是块级文本检索拿不到的信号。
- **文件名路**：本项目的笔记文件名形如「2026.11.11--RAG(去重和转化操作)」，
  日期 + 主题的信息密度极高，很多题目的正确答案就是「文件名里写了这个词
  的那篇」。纯文本检索会把这层结构信息浪费掉。
- **字符 n-gram 路**：不依赖分词，用 bigram 做模糊匹配，专门兜住分词失败、
  同义改写、少量错字的情况（「迭代器」「迭代对象」共享大量 bigram）。

为什么用 RRF（Reciprocal Rank Fusion）：
- 五路返回的量纲完全不同：余弦距离（越小越好，0~2）、BM25 分数（越大越好，
  无上界）、覆盖率（0~1）、Dice 系数（0~1）。直接加权求和必须做归一化，
  而 min-max 归一化对异常值极敏感，一个离群分数就能压平其余候选。
- RRF 只依赖「排名」：`score(d) = Σ w_r / (rrf_k + rank_r(d))`，
  无需归一化、对分数尺度不敏感，是混合检索的标准融合方法。
- 五路都取 top_n 后再融合，某一路完全失效（比如向量服务挂了）只会损失
  一路的票，不会让整条链路崩掉。

两种调用方式（与双路版本保持一致，调用方无需改动）：
- `search()`：给离线检索评测脚本用，返回 `[(Document, rrf_score), ...]`。
- `search_chat()`：给 LangGraph 主链 retrieve_node 用，返回
  `[(Document, vec_distance|None), ...]`，顺序是 RRF 融合降序；第二项保留
  该块在向量路的余弦距离（非向量路召回的块为 None），供 grade_node 判定。
  RRF 排序与向量距离解耦：排序用 RRF，拒答阈值仍用向量距离。

设计与边界：
- 进程内单例；四路本地索引在首次使用时从 Chroma 全量 chunk 构建
  （库很小，186 块级别，毫秒级）。笔记增删后需调用 `rebuild()`。
- 五路用 chunk 文本的 md5 作为对齐 key（LangChain 的 Document.metadata
  不保证带 Chroma 内部 id）。
- 每一路的 top_n、权重都可通过参数覆盖，便于用同一评测集做消融实验：
  只开某几路（`routes=["bm25","section"]`）就能量化单路贡献。
"""
from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field

from langchain_core.documents import Document

from core.vector_service import VectorStoreService, get_vector_store, _tag_matches

logger = logging.getLogger("note_kb.hybrid")

# 中文分词：优先 jieba（标准中文分词）；缺失时回退到「英文数字词 + 中文二元组」，
# 保证即使没装 jieba 也能跑（requirements.txt 已锁定 jieba，正常环境一定可用）。
try:  # pragma: no cover - 依赖存在性分支
    import jieba

    _HAS_JIEBA = True
except ImportError:  # pragma: no cover
    _HAS_JIEBA = False

# BM25 依赖：缺失时只关掉 bm25 这一路，其余四路照常工作。
# 早期版本这里是裸 import，环境里没装 rank_bm25 时 USE_HYBRID=1 会让
# 每个请求都在 _build() 里抛 ModuleNotFoundError，整条问答链直接不可用。
try:  # pragma: no cover - 依赖存在性分支
    from rank_bm25 import BM25Okapi

    _HAS_BM25 = True
except ImportError:  # pragma: no cover
    BM25Okapi = None
    _HAS_BM25 = False

_EN_NUM_RE = re.compile(r"[a-z0-9_]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
# 至少含一个字母/数字/中文，用于过滤纯标点 token
_MEANINGFUL_RE = re.compile(r"[a-z0-9\u4e00-\u9fff]")
# 纯数字 token（2026、11、9 这类日期碎片）：文件名路里全是噪音，必须剔除
_PURE_DIGIT_RE = re.compile(r"^\d+$")

# 默认启用的五路及权重。权重来自同一评测集上的消融结果，
# 可用环境变量覆盖（见 core/config.py 的 MULTI_ROUTES / ROUTE_WEIGHTS）。
DEFAULT_ROUTES = ("vector", "bm25", "section", "filename", "char")
DEFAULT_WEIGHTS = {
    "vector": 1.0,     # 语义主力
    "bm25": 1.0,       # 词面主力
    "section": 0.5,    # 结构化信号，命中即强相关
    "filename": 0.5,   # 结构化信号，日期数字已剔除
    "char": 0.3,       # 兜底路，只负责补召回
}

# 每一路的默认候选条数——这个值是实测调出来的，不是随手填的。
# RRF 的票是「每路每条候选各投 1/(k+rank) 票」，所以**候选条数多的路总票数更大**：
# 一路召回 20 条全错，累计票数约 20/61 ≈ 0.33，远高于另一路第 1 名的 1/61 ≈ 0.016。
# 低精度路因此会靠「数量」压过高精度路的准确命中。
# 实测（80 题离线消融，四路本地路不含向量）：
#   每路 top20 → Hit@1 41.2%（还不如 BM25 单路的 51.2%）
#   每路 top3  → Hit@1 60.0%（反超单路）
# 结论：精度高的向量路可以给大候选池，低精度路必须压到 3~5。
DEFAULT_ROUTE_TOP_N = {
    "vector": 20,
    "bm25": 5,
    "section": 5,
    "filename": 5,
    "char": 3,
}


def tokenize(text: str) -> list[str]:
    """把查询/文档切成词项。

    - 统一小写；英文/数字/下划线整体保留（json.loads -> json、loads）。
    - jieba 可用时用它切中文，再丢弃纯标点；否则用中文单字 + 相邻二元组兜底。
    """
    text = (text or "").lower()
    if _HAS_JIEBA:
        tokens = [t.strip() for t in jieba.lcut(text) if t and t.strip()]
        return [t for t in tokens if _MEANINGFUL_RE.search(t)]
    tokens = _EN_NUM_RE.findall(text)
    cjk = "".join(_CJK_RE.findall(text))
    tokens.extend(list(cjk))
    tokens.extend(cjk[i : i + 2] for i in range(len(cjk) - 1))
    return tokens


def tokenize_structured(text: str) -> list[str]:
    """结构化字段（文件名、节标题）专用分词：在 tokenize 基础上剔除纯数字。

    文件名「2026.11.11--RAG(去重和转化操作)」切完会得到 2026、11、11 这些
    日期碎片，任何查询里的数字都会和它们假性匹配，必须先清掉。
    """
    return [t for t in tokenize(text) if not _PURE_DIGIT_RE.match(t)]


def char_bigrams(text: str) -> set[str]:
    """字符二元组集合：不依赖分词，用于兜住分词失败与少量错字。

    先去掉空白和标点，避免「，」「。」这类符号贡献虚假相似度。
    """
    s = "".join(_MEANINGFUL_RE.findall((text or "").lower()))
    if len(s) < 2:
        return {s} if s else set()
    return {s[i : i + 2] for i in range(len(s) - 1)}


def _coverage(query_tokens: set[str], doc_tokens: set[str]) -> float:
    """查询词项在文档中的覆盖率。

    用「查询覆盖率」而不是 Jaccard：查询很短、文档很长时 Jaccard 会被文档
    长度稀释到接近 0，而我们要回答的是「这个查询的词，这篇文档提到了几个」。
    """
    if not query_tokens:
        return 0.0
    return len(query_tokens & doc_tokens) / len(query_tokens)


def _dice(a: set[str], b: set[str]) -> float:
    """Dice 系数：2|A∩B| / (|A|+|B|)，比 Jaccard 对短文本更宽容。"""
    if not a or not b:
        return 0.0
    return 2 * len(a & b) / (len(a) + len(b))


@dataclass
class _Cand:
    """融合过程中的一条候选。每路的 rank 单独记录，便于消融与排障。"""

    doc: Document
    rrf: float = 0.0
    vec_dist: float | None = None
    ranks: dict[str, int] = field(default_factory=dict)


class HybridRetriever:
    """多路混合检索器（进程内单例）。默认五路：vector/bm25/section/filename/char。"""

    def __init__(
        self,
        vector_store: VectorStoreService | None = None,
        rrf_k: int = 60,
        routes: tuple[str, ...] | list[str] = DEFAULT_ROUTES,
        weights: dict[str, float] | None = None,
    ):
        self.vs = vector_store or get_vector_store()
        self.rrf_k = rrf_k
        self.routes = tuple(routes) if routes else DEFAULT_ROUTES
        self.weights = {**DEFAULT_WEIGHTS, **(weights or {})}

        self.ids: list[str] = []
        self.docs: list[str] = []
        self.metas: list[dict] = []
        self.bm25 = None

        # 四路本地索引的预计算缓存（分词很贵，186 块 × 每次查询 = 明显浪费）
        self._doc_tokens: list[set[str]] = []
        self._title_tokens: list[set[str]] = []
        self._file_tokens: list[set[str]] = []
        self._doc_bigrams: list[set[str]] = []

        self._build()

    # ---------------------------------------------------------------- 索引
    def _build(self) -> None:
        """从 Chroma 全量 chunk 构建四路本地索引。"""
        data = self.vs.vectorstore.get(include=["documents", "metadatas"])
        self.ids = list(data.get("ids") or [])
        self.docs = list(data.get("documents") or [])
        self.metas = list(data.get("metadatas") or [])

        if not self.docs:
            self.bm25 = None
            logger.warning("向量库为空，本地四路索引未构建")
            return

        self._doc_tokens = [set(tokenize(d or "")) for d in self.docs]
        # 结构化标题路：section_title + ai_toc 合并索引。
        # 只用 section_title 覆盖不全（实测 226 个块里只有 40 个带该字段，18%），
        # 而 ai_toc（AI 生成的内容提纲）每个块都有，两种一起用才能把覆盖补满。
        self._title_tokens = [
            set(tokenize_structured(
                f"{(m or {}).get('section_title', '')} {(m or {}).get('ai_toc', '')}"
            ))
            for m in self.metas
        ]
        self._file_tokens = [
            set(tokenize_structured(
                (m or {}).get("origin_file") or (m or {}).get("file_name") or ""
            ))
            for m in self.metas
        ]
        self._doc_bigrams = [char_bigrams(d or "") for d in self.docs]

        if not _HAS_BM25:
            self.bm25 = None
            logger.warning(
                "rank_bm25 未安装，bm25 路已禁用（其余路正常工作）。"
                "需要完整五路请执行：pip install rank_bm25==0.2.2"
            )
        else:
            # BM25 需要保留重复词项与顺序，用 list 而不是 set
            corpus_tokens = [tokenize(d or "") for d in self.docs]
            self.bm25 = BM25Okapi(corpus_tokens)
        logger.info(
            "多路索引构建完成：%d 个 chunk，路数=%d（%s），jieba=%s，bm25=%s",
            len(self.docs), len(self.routes), ",".join(self.routes),
            _HAS_JIEBA, self.bm25 is not None,
        )

    def rebuild(self) -> None:
        """笔记增删后调用，重新从向量库加载并构建全部索引。"""
        self._build()

    # ---------------------------------------------------------------- 工具
    @staticmethod
    def _doc_key(text: str) -> str:
        """用 chunk 文本 md5 作为各路结果的对齐 key。"""
        return hashlib.md5((text or "").encode("utf-8")).hexdigest()

    @staticmethod
    def _match_filter(meta: dict | None, category: str | None, tags: str | None) -> bool:
        """与 VectorStoreService 的过滤语义保持一致：
        ai_category 精确匹配；ai_tags 做子串包含（复用向量库那边的 _tag_matches，
        避免两处各写一份、日后改一处漏一处）。
        """
        meta = meta or {}
        if category and str(meta.get("ai_category", "")).strip() != category.strip():
            return False
        return _tag_matches(meta, tags)

    def _allows(self, idx: int, category: str | None, tags: str | None) -> bool:
        return self._match_filter(self.metas[idx], category, tags)

    def _doc_at(self, idx: int) -> Document:
        return Document(page_content=self.docs[idx], metadata=self.metas[idx] or {})

    # ---------------------------------------------------------------- 五路召回
    def _route_vector(self, query: str, top_n: int, category, tags):
        """第 1 路：向量语义检索。返回 ([(key, idx|None, doc, metric)], vec_best)。

        idx 为 None 表示这条只来自向量路、本地索引里没有对应项（理论上不会发生，
        因为两者同源于 Chroma；保留 None 分支只为容错）。
        """
        try:
            vec_hits = self.vs.search_with_score(query, k=top_n, category=category, tags=tags)
        except Exception as e:  # pragma: no cover - 依赖外部 embedding 服务
            logger.warning("向量路检索失败，本期跳过该路：%s", e)
            return [], None

        # 向量路全局最相似距离（= 向量 top1 距离），供 grade 阈值判定。
        # RRF 重排后的最终 top-k 不一定包含向量 top1，不能用 top-k 内 min 替代，
        # 否则 RRF 选入 BM25 强匹配但向量距离稍大的块时会让阈值判定漂移（误拒答）。
        vec_best = min((float(dist) for _, dist in vec_hits), default=None)

        out = []
        for doc, dist in vec_hits:
            out.append((self._doc_key(doc.page_content), None, doc, float(dist)))
        return out, vec_best

    def _route_bm25(self, query: str, top_n: int, category, tags):
        """第 2 路：BM25 词频检索（jieba 分词）。

        分数已按降序排列，遇到 0 分（词项完全未命中）即提前结束，
        避免把「查询里一个词都没有」的块塞进候选池。
        """
        if self.bm25 is None:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        scores = self.bm25.get_scores(q_tokens)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

        out = []
        for i in order:
            if scores[i] <= 0:
                break
            if not self._allows(i, category, tags):
                continue
            out.append((self._doc_key(self.docs[i]), i, self._doc_at(i), float(scores[i])))
            if len(out) >= top_n:
                break
        return out

    def _route_section(self, query: str, top_n: int, category, tags):
        """第 3 路：节标题匹配。

        节标题是「一.」「二、」这类中文序号切出来的小节名，本身就是压缩摘要。
        用它做匹配，等于给每个块加了一条人工写好的检索线索。
        """
        q_tokens = set(tokenize_structured(query))
        if not q_tokens:
            return []

        scored = []
        for i in range(len(self.docs)):
            if not self._allows(i, category, tags):
                continue
            score = _coverage(q_tokens, self._title_tokens[i])
            if score > 0:
                scored.append((score, i))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            (self._doc_key(self.docs[i]), i, self._doc_at(i), score)
            for score, i in scored[:top_n]
        ]

    def _route_filename(self, query: str, top_n: int, category, tags):
        """第 4 路：文件名匹配。

        本项目笔记文件名形如「2026.11.11--RAG(去重和转化操作)」，
        日期 + 主题的信息密度极高；很多题目的正确答案就是「文件名里
        写了这个词的那篇」。纯正文检索会把这层结构信息浪费掉。
        """
        q_tokens = set(tokenize_structured(query))
        if not q_tokens:
            return []

        scored = []
        for i in range(len(self.docs)):
            if not self._allows(i, category, tags):
                continue
            score = _coverage(q_tokens, self._file_tokens[i])
            if score > 0:
                scored.append((score, i))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            (self._doc_key(self.docs[i]), i, self._doc_at(i), score)
            for score, i in scored[:top_n]
        ]

    def _route_char(self, query: str, top_n: int, category, tags):
        """第 5 路：字符 bigram 模糊匹配（不依赖分词）。

        专门兜住三种情况：jieba 把查询切碎了（「虚拟 环境」）、有少量错字、
        以及「迭代器 / 迭代对象」这类共享大量字符但语义相近的表述。
        """
        q_bg = char_bigrams(query)
        if not q_bg:
            return []

        scored = []
        for i in range(len(self.docs)):
            if not self._allows(i, category, tags):
                continue
            score = _dice(q_bg, self._doc_bigrams[i])
            if score > 0:
                scored.append((score, i))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            (self._doc_key(self.docs[i]), i, self._doc_at(i), score)
            for score, i in scored[:top_n]
        ]

    # ---------------------------------------------------------------- 融合核心
    def _retrieve_candidates(
        self,
        query: str,
        k: int = 4,
        top_n: int = 20,
        per_route_top_n: dict[str, int] | None = None,
        rrf_k: int | None = None,
        weights: dict[str, float] | None = None,
        routes: tuple[str, ...] | list[str] | None = None,
        category: str | None = None,
        tags: str | None = None,
    ) -> tuple[list[dict], float | None]:
        """多路召回 + RRF 融合，返回 (按融合分降序截断到 k 的候选列表, vec_best)。

        每个候选含：doc、rrf、vec_dist、ranks（各路排名，便于诊断哪一路把它拉进来的）。
        """
        query = (query or "").strip()
        if not query or not self.docs:
            return [], None

        rrf_k = rrf_k if rrf_k is not None else self.rrf_k
        active = tuple(routes) if routes else self.routes
        w = {**self.weights, **(weights or {})}
        per_route_top_n = per_route_top_n or {}

        handlers = {
            "vector": self._route_vector,
            "bm25": self._route_bm25,
            "section": self._route_section,
            "filename": self._route_filename,
            "char": self._route_char,
        }

        candidates: dict[str, _Cand] = {}
        vec_best: float | None = None

        for name in active:
            handler = handlers.get(name)
            if handler is None:
                logger.warning("未知检索路：%s，已跳过", name)
                continue

            n = per_route_top_n.get(name, DEFAULT_ROUTE_TOP_N.get(name, top_n))
            try:
                if name == "vector":
                    hits, route_vec_best = handler(query, n, category, tags)
                    if route_vec_best is not None:
                        vec_best = route_vec_best
                else:
                    hits = handler(query, n, category, tags)
            except Exception as e:  # pragma: no cover - 单路失败不拖垮整体
                logger.warning("%s 路检索失败，已跳过：%s", name, e)
                continue

            weight = w.get(name, 1.0)
            for rank, (key, idx, doc, metric) in enumerate(hits, start=1):
                cand = candidates.get(key)
                if cand is None:
                    cand = _Cand(doc=doc)
                    candidates[key] = cand
                elif idx is not None:
                    # 本地路能给出带完整 metadata 的 Document，优先用它
                    cand.doc = doc

                cand.ranks[name] = rank
                cand.rrf += weight / (rrf_k + rank)
                if name == "vector":
                    cand.vec_dist = metric

        ranked = sorted(candidates.values(), key=lambda c: c.rrf, reverse=True)
        rows = [
            {"doc": c.doc, "rrf": c.rrf, "vec_dist": c.vec_dist, "ranks": c.ranks}
            for c in ranked[:k]
        ]
        return rows, vec_best

    # ---------------------------------------------------------------- 对外 API
    def search(
        self,
        query: str,
        k: int = 4,
        top_n: int = 20,
        per_route_top_n: dict[str, int] | None = None,
        rrf_k: int | None = None,
        weights: dict[str, float] | None = None,
        routes: tuple[str, ...] | list[str] | None = None,
        category: str | None = None,
        tags: str | None = None,
        # 兼容旧调用方（双路时代的参数名），内部映射到 top_n
        vector_top_n: int | None = None,
        bm25_top_n: int | None = None,
        vec_weight: float | None = None,
        bm25_weight: float | None = None,
    ) -> list[tuple[Document, float]]:
        """离线评测用：返回 [(Document, rrf_score), ...]，rrf_score 越大越相关。"""
        per_route_top_n = dict(per_route_top_n or {})
        if vector_top_n is not None:
            per_route_top_n.setdefault("vector", vector_top_n)
        if bm25_top_n is not None:
            per_route_top_n.setdefault("bm25", bm25_top_n)

        w = dict(weights or {})
        if vec_weight is not None:
            w["vector"] = vec_weight
        if bm25_weight is not None:
            w["bm25"] = bm25_weight

        ranked, _ = self._retrieve_candidates(
            query, k=k, top_n=top_n, per_route_top_n=per_route_top_n,
            rrf_k=rrf_k, weights=w, routes=routes, category=category, tags=tags,
        )
        return [(c["doc"], c["rrf"]) for c in ranked]

    def search_chat(
        self,
        query: str,
        k: int = 4,
        top_n: int = 20,
        per_route_top_n: dict[str, int] | None = None,
        rrf_k: int | None = None,
        weights: dict[str, float] | None = None,
        routes: tuple[str, ...] | list[str] | None = None,
        category: str | None = None,
        tags: str | None = None,
        vector_top_n: int | None = None,
        bm25_top_n: int | None = None,
        vec_weight: float | None = None,
        bm25_weight: float | None = None,
    ) -> tuple[list[tuple[Document, float | None]], float | None]:
        """主链 retrieve_node 用：返回 (hits, vec_best)。

        - hits：[(Document, 向量余弦距离|None), ...]，顺序为 RRF 融合降序
          （决定喂给生成节点的块顺序）；第二项保留向量路余弦距离，非向量路
          召回的块为 None。
        - vec_best：向量路全局 top1 余弦距离（与纯向量口径一致），
          供 grade_node 做阈值判定；向量路失败或未启用时为 None。
        """
        per_route_top_n = dict(per_route_top_n or {})
        if vector_top_n is not None:
            per_route_top_n.setdefault("vector", vector_top_n)
        if bm25_top_n is not None:
            per_route_top_n.setdefault("bm25", bm25_top_n)

        w = dict(weights or {})
        if vec_weight is not None:
            w["vector"] = vec_weight
        if bm25_weight is not None:
            w["bm25"] = bm25_weight

        ranked, vec_best = self._retrieve_candidates(
            query, k=k, top_n=top_n, per_route_top_n=per_route_top_n,
            rrf_k=rrf_k, weights=w, routes=routes, category=category, tags=tags,
        )
        return [(c["doc"], c["vec_dist"]) for c in ranked], vec_best

    def explain(self, query: str, k: int = 5) -> list[dict]:
        """排障用：这次检索里每个块是被哪几路、在第几名拉进来的。

        面试或调试时用它回答「为什么这条排在前面」，比看总分直观得多。
        """
        ranked, vec_best = self._retrieve_candidates(query, k=k)
        out = []
        for c in ranked:
            meta = c["doc"].metadata or {}
            out.append({
                "file": meta.get("origin_file") or meta.get("file_name"),
                "section": meta.get("section_title", ""),
                "rrf": round(c["rrf"], 6),
                "vec_dist": None if c["vec_dist"] is None else round(c["vec_dist"], 4),
                "routes": c["ranks"],
                "preview": (c["doc"].page_content or "")[:60].replace("\n", " "),
            })
        return out


# ---------- 进程内单例 ----------
_hybrid_instance: HybridRetriever | None = None


def get_hybrid_retriever(
    vector_store: VectorStoreService | None = None,
    routes: tuple[str, ...] | list[str] | None = None,
    weights: dict[str, float] | None = None,
) -> HybridRetriever:
    """进程内复用同一个检索器（四路本地索引只构建一次）。"""
    global _hybrid_instance
    if _hybrid_instance is None:
        kwargs = {}
        if routes is not None:
            kwargs["routes"] = routes
        if weights is not None:
            kwargs["weights"] = weights
        _hybrid_instance = HybridRetriever(vector_store=vector_store, **kwargs)
    return _hybrid_instance


def invalidate_hybrid_index() -> bool:
    """笔记增删后调用：让已存在的检索器重建四路本地索引。

    为什么必须显式调用：四路（BM25 / 节标题 / 文件名 / bigram）的索引是
    在 `_build()` 里一次性从 Chroma 全量读进内存的，不随入库自动更新。
    早期版本写了 `rebuild()` 却没有任何调用点，导致「刚上传的笔记，向量路
    查得到、另外四路查不到」。

    只在检索器已经构建过时才重建：没建过说明进程还没用过混合检索，
    等首次使用时会自然从最新数据构建，这里不必提前付一份分词开销。
    返回是否真的重建了。
    """
    if _hybrid_instance is None:
        return False
    _hybrid_instance.rebuild()
    logger.info("混合检索索引已随笔记变更重建")
    return True