"""混合检索：向量语义检索 + BM25 关键词检索，RRF 融合。

为什么要混合（纯向量的短板）：
- 向量检索擅长语义近义（例如口语「向量库那个类」能联想到向量存储），
  但对精确词面匹配不敏感：`json.loads`、`429`、`insert()`、`Hit@K` 这类
  关键词，以及篇幅很短的笔记，容易被内容更丰富的长笔记挤占排名。
- BM25 是经典词频-逆文档频率关键词检索，擅长精确匹配专有名词、报错码、
  函数名；两路互补，因此做混合召回。

为什么用 RRF（Reciprocal Rank Fusion）：
- 向量路返回的是余弦距离（越小越好，0~2），BM25 路返回的是词频分数
  （越大越好，量纲不同），直接加权求和需要做分数归一化，不稳定。
- RRF 只依赖「排名」：`score(d) = Σ w_r / (rrf_k + rank_r(d))`，
  无需归一化、对两路分数尺度不敏感，是混合检索的标准融合方法。
- 等权（w=1）时两路地位相同；若发现 BM25 词面匹配把向量语义最相关的
  第一名挤下去，可提高 vec_weight（向量主导头部）、降低 bm25_weight
  （BM25 主要负责补召回），用同一评测集 A/B 调参。

两种调用方式：
- `search()`：给离线检索评测脚本用，返回 `[(Document, rrf_score), ...]`，
  rrf_score 越大越相关（评测只取 Document.metadata）。
- `search_chat()`：给 LangGraph 主链 retrieve_node 用，返回
  `[(Document, vec_distance|None), ...]`，顺序是 RRF 融合降序；第二项保留
  该块在向量路的余弦距离（仅 BM25 召回的块为 None），供 grade_node 做
  阈值判定。RRF 排序与向量距离解耦：排序用 RRF，拒答阈值仍用向量距离。

设计与边界：
- 进程内单例；BM25 索引在首次使用时从 Chroma 全量 chunk 构建（库很小，
  186 块级别，毫秒级）。笔记增删后需调用 `rebuild()` 重建索引。
- 向量路复用 `VectorStoreService.search_with_score`（含分类/标签过滤）；
  BM25 路在本地对全量 chunk 打分后按同样的 metadata 条件过滤。
- 两路用 chunk 文本的 md5 作为对齐 key（LangChain 的 Document.metadata
  不保证带 Chroma 内部 id）。
"""
from __future__ import annotations

import hashlib
import logging
import re

from langchain_core.documents import Document

from core.vector_service import VectorStoreService, get_vector_store

logger = logging.getLogger("note_kb.hybrid")

# 中文分词：优先 jieba（标准中文分词）；缺失时回退到「英文数字词 + 中文二元组」，
# 保证即使没装 jieba 也能跑（requirements.txt 已锁定 jieba，正常环境一定可用）。
try:  # pragma: no cover - 依赖存在性分支
    import jieba

    _HAS_JIEBA = True
except ImportError:  # pragma: no cover
    _HAS_JIEBA = False

_EN_NUM_RE = re.compile(r"[a-z0-9_]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
# 至少含一个字母/数字/中文，用于过滤纯标点 token
_MEANINGFUL_RE = re.compile(r"[a-z0-9\u4e00-\u9fff]")


def tokenize(text: str) -> list[str]:
    """把查询/文档切成 BM25 词项。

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


class HybridRetriever:
    """向量 + BM25 的 RRF 混合检索器（进程内单例）。"""

    def __init__(self, vector_store: VectorStoreService | None = None, rrf_k: int = 60):
        self.vs = vector_store or get_vector_store()
        self.rrf_k = rrf_k
        self.ids: list[str] = []
        self.docs: list[str] = []
        self.metas: list[dict] = []
        self.bm25 = None
        self._build_bm25()

    # ---------------------------------------------------------------- 索引
    def _build_bm25(self) -> None:
        """从 Chroma 全量 chunk 构建 BM25 索引。"""
        data = self.vs.vectorstore.get(include=["documents", "metadatas"])
        self.ids = list(data.get("ids") or [])
        self.docs = list(data.get("documents") or [])
        self.metas = list(data.get("metadatas") or [])
        if not self.docs:
            self.bm25 = None
            logger.warning("向量库为空，BM25 索引未构建")
            return
        from rank_bm25 import BM25Okapi

        corpus_tokens = [tokenize(d or "") for d in self.docs]
        self.bm25 = BM25Okapi(corpus_tokens)
        logger.info("BM25 索引构建完成：%d 个 chunk（jieba=%s）", len(self.docs), _HAS_JIEBA)

    def rebuild(self) -> None:
        """笔记增删后调用，重新从向量库加载并构建 BM25 索引。"""
        self._build_bm25()

    # ---------------------------------------------------------------- 工具
    @staticmethod
    def _doc_key(text: str) -> str:
        """用 chunk 文本 md5 作为两路结果的对齐 key。"""
        return hashlib.md5((text or "").encode("utf-8")).hexdigest()

    @staticmethod
    def _match_filter(meta: dict | None, category: str | None, tags: str | None) -> bool:
        """与 VectorStoreService.get_retriever 的过滤语义保持一致：
        ai_category 精确匹配；ai_tags 做子串包含（对应 Chroma $contains）。
        """
        meta = meta or {}
        if category and str(meta.get("ai_category", "")).strip() != category.strip():
            return False
        if tags and tags.strip() not in str(meta.get("ai_tags", "")):
            return False
        return True

    # ---------------------------------------------------------------- 融合核心
    def _retrieve_candidates(
        self,
        query: str,
        k: int = 4,
        vector_top_n: int = 20,
        bm25_top_n: int = 20,
        rrf_k: int | None = None,
        vec_weight: float = 1.0,
        bm25_weight: float = 1.0,
        category: str | None = None,
        tags: str | None = None,
    ) -> list[dict]:
        """双路召回 + RRF 融合，返回按融合分降序、截断到 k 的候选 dict 列表。

        每个候选含：doc(Document)、vec_rank、bm25_rank、vec_dist(向量余弦距离或 None)、rrf。
        """
        query = (query or "").strip()
        if not query or not self.docs:
            return []
        rrf_k = rrf_k if rrf_k is not None else self.rrf_k

        # key -> 融合候选；doc 优先保留向量路返回的 Document（metadata 与库一致）
        candidates: dict[str, dict] = {}

        # 1) 向量语义路（失败时降级为仅 BM25，不让整条检索崩掉）
        try:
            vec_hits = self.vs.search_with_score(
                query, k=vector_top_n, category=category, tags=tags
            )
        except Exception as e:  # pragma: no cover - 依赖外部 embedding 服务
            logger.warning("向量路检索失败，降级为仅 BM25：%s", e)
            vec_hits = []

        for rank, (doc, dist) in enumerate(vec_hits, start=1):
            key = self._doc_key(doc.page_content)
            cand = candidates.setdefault(key, {
                "doc": doc, "vec_rank": None, "bm25_rank": None,
                "vec_dist": None, "rrf": 0.0,
            })
            cand["doc"] = doc
            cand["vec_rank"] = rank
            cand["vec_dist"] = float(dist)
            cand["rrf"] += vec_weight / (rrf_k + rank)

        # 向量路全局最相似距离（= 向量 top1 距离），供 grade 阈值判定。
        # RRF 重排后的最终 top-k 不一定包含向量 top1，不能用 top-k 内 min 替代，
        # 否则 RRF 选入 BM25 强匹配但向量距离稍大的块时会让阈值判定漂移（误拒答）。
        vec_best = min((float(dist) for _, dist in vec_hits), default=None)

        # 2) BM25 关键词路（本地打分，按 metadata 过滤后取 top_n）
        if self.bm25 is not None:
            q_tokens = tokenize(query)
            if q_tokens:
                scores = self.bm25.get_scores(q_tokens)
                order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
                bm25_idx = []
                for i in order:
                    if scores[i] <= 0:
                        break  # 已降序，后面都是 0 分（词项未命中）
                    if self._match_filter(self.metas[i], category, tags):
                        bm25_idx.append(i)
                    if len(bm25_idx) >= bm25_top_n:
                        break

                for rank, idx in enumerate(bm25_idx, start=1):
                    key = self._doc_key(self.docs[idx])
                    cand = candidates.get(key)
                    if cand is None:
                        doc = Document(page_content=self.docs[idx], metadata=self.metas[idx] or {})
                        cand = {"doc": doc, "vec_rank": None, "bm25_rank": None,
                                "vec_dist": None, "rrf": 0.0}
                        candidates[key] = cand
                    cand["bm25_rank"] = rank
                    cand["rrf"] += bm25_weight / (rrf_k + rank)

        # 3) RRF 融合排序
        ranked = sorted(candidates.values(), key=lambda c: c["rrf"], reverse=True)
        return ranked[:k], vec_best

    # ---------------------------------------------------------------- 对外 API
    def search(
        self,
        query: str,
        k: int = 4,
        vector_top_n: int = 20,
        bm25_top_n: int = 20,
        rrf_k: int | None = None,
        vec_weight: float = 1.0,
        bm25_weight: float = 1.0,
        category: str | None = None,
        tags: str | None = None,
    ) -> list[tuple[Document, float]]:
        """离线评测用：返回 [(Document, rrf_score), ...]，rrf_score 越大越相关。"""
        ranked, _ = self._retrieve_candidates(
            query, k=k, vector_top_n=vector_top_n, bm25_top_n=bm25_top_n,
            rrf_k=rrf_k, vec_weight=vec_weight, bm25_weight=bm25_weight,
            category=category, tags=tags,
        )
        return [(c["doc"], c["rrf"]) for c in ranked]

    def search_chat(
        self,
        query: str,
        k: int = 4,
        vector_top_n: int = 20,
        bm25_top_n: int = 20,
        rrf_k: int | None = None,
        vec_weight: float = 1.0,
        bm25_weight: float = 1.0,
        category: str | None = None,
        tags: str | None = None,
    ) -> tuple[list[tuple[Document, float | None]], float | None]:
        """主链 retrieve_node 用：返回 (hits, vec_best)。

        - hits：[(Document, 向量余弦距离|None), ...]，顺序为 RRF 融合降序
          （决定喂给生成节点的块顺序）；第二项保留向量路余弦距离，仅 BM25
          召回的块为 None。
        - vec_best：向量路全局 top1 余弦距离（与纯向量 grade 口径一致），
          供 grade_node 做阈值判定；向量路失败时为 None。
        """
        ranked, vec_best = self._retrieve_candidates(
            query, k=k, vector_top_n=vector_top_n, bm25_top_n=bm25_top_n,
            rrf_k=rrf_k, vec_weight=vec_weight, bm25_weight=bm25_weight,
            category=category, tags=tags,
        )
        hits = [(c["doc"], c["vec_dist"]) for c in ranked]
        return hits, vec_best


# ---------- 进程内单例 ----------
_hybrid_instance: HybridRetriever | None = None


def get_hybrid_retriever(vector_store: VectorStoreService | None = None) -> HybridRetriever:
    """进程内复用同一个混合检索器（BM25 索引只构建一次）。"""
    global _hybrid_instance
    if _hybrid_instance is None:
        _hybrid_instance = HybridRetriever(vector_store=vector_store)
    return _hybrid_instance
