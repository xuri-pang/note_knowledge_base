from langchain_chroma import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from core.config import DASHSCOPE_API_KEY, EMBED_MODEL, PERSIST_DIR


def _tag_matches(meta: dict | None, tags: str | None) -> bool:
    """标签筛选的唯一判据：ai_tags 是逗号拼接的字符串，做子串包含。

    为什么不用 Chroma 的 where：Chroma 只支持 $eq/$ne/$gt/$gte/$lt/$lte/
    $in/$nin/$and/$or，**没有 $contains**。早期版本传 {"$contains": ...}
    不会报错，只会静默返回 0 条，表现为「加了标签就查不到任何东西」。
    这里统一成 Python 侧子串匹配，与 HybridRetriever._match_filter 语义一致。
    """
    tag = (tags or "").strip()
    if not tag:
        return True
    return tag in str((meta or {}).get("ai_tags") or "")


def _category_filter(category: str | None) -> dict | None:
    """分类走 Chroma 原生精确匹配（ai_category 是单值字段）。"""
    if category and category.strip():
        return {"ai_category": category.strip()}
    return None

# metadata 字段约定（三层标注第一层）：
#   原文相关：source_type=original / origin_file / origin_path / ingest_time
#   AI 生成：ai_model / ai_category / ai_tags / ai_toc

class VectorStoreService:
    def __init__(self):
        self.embedding = DashScopeEmbeddings(model=EMBED_MODEL, dashscope_api_key=DASHSCOPE_API_KEY)
        self.vectorstore = Chroma(
            persist_directory=str(PERSIST_DIR),
            embedding_function=self.embedding,
            collection_name="note_kb",
            # 用余弦距离：距离 = 1 - cos，取值 0~2，含义直观且与向量长度无关
            collection_metadata={"hnsw:space": "cosine"},
        )

    def _query_by_file(self, file_name: str) -> dict | None:
        """按文件名查库，兼容 origin_file / file_name 两种历史字段，查不到返回 None"""
        for field in ("origin_file", "file_name"):
            res = self.vectorstore.get(where={field: file_name})
            if res["ids"]:
                return res
        return None

    def is_file_exist(self, file_name: str) -> bool:
        """判断这个文件名是否已经入过库"""
        return self._query_by_file(file_name) is not None

    def get_file_hash(self, file_name: str) -> str | None:
        """取库里这篇笔记的内容指纹（md5）。

        没有指纹说明是旧版本数据（改造前入库的），返回 None，
        上层会退化成「按文件名判重」。
        """
        res = self._query_by_file(file_name)
        if not res:
            return None
        for meta in res["metadatas"]:
            if meta and meta.get("content_md5"):
                return meta["content_md5"]
        return None

    def get_file_chunks(self, file_name: str) -> list[dict]:
        """取某篇笔记切出来的全部片段，按原文顺序返回，供界面上「查看切分效果」"""
        res = self._query_by_file(file_name)
        if not res:
            return []
        rows = [
            {"content": doc, "metadata": meta or {}}
            for doc, meta in zip(res["documents"], res["metadatas"])
        ]
        rows.sort(key=lambda r: r["metadata"].get("chunk_index", 0))
        return rows

    def add_documents(self, docs: list[Document]):
        # 新版 langchain-chroma 自动持久化，无需手动 persist()
        self.vectorstore.add_documents(docs)

    def delete_by_file(self, file_name: str) -> int:
        """删除某个原始文件对应的全部 chunk，返回删掉的条数"""
        res = self._query_by_file(file_name)
        removed = len(res["ids"]) if res else 0
        for field in ("origin_file", "file_name"):
            self.vectorstore.delete(where={field: file_name})
        return removed

    def get_retriever(self, category: str = None, tags: str = None, k: int = 4):
        """支持分类、标签筛选的检索器（筛选字段为 AI 标注字段）。

        返回的是 Runnable（只有 .invoke(query) 一个约定），可以继续参与
        `prompt | retriever | parser` 的管道写法，与 LangChain 原生 retriever 等价。
        之所以不再用 as_retriever：Chroma 没有 $contains，标签只能取回后在
        Python 侧过滤，原生 retriever 做不到这一点。
        """
        def _retrieve(query: str) -> list[Document]:
            return [doc for doc, _ in self.search_with_score(query, k=k, category=category, tags=tags)]

        return RunnableLambda(_retrieve)

    def search_with_score(self, query: str, k: int = 4, category: str = None, tags: str = None):
        """直接检索并返回 [(Document, 距离)]，距离越小越相关。

        用于检索页直接展示结果，不经过大模型，避免模型把推理过程写给用户看。
        标签筛选在 Python 侧做，所以带 tags 时先按分类多取一些候选再过滤。
        """
        flt = _category_filter(category)

        if not (tags and tags.strip()):
            return self.vectorstore.similarity_search_with_score(query, k=k, filter=flt)

        # 标签过滤会丢掉一部分候选，先放大召回量，避免过滤后不足 k 条
        fetch_k = max(k * 5, 20)
        hits = self.vectorstore.similarity_search_with_score(query, k=fetch_k, filter=flt)
        return [(doc, score) for doc, score in hits if _tag_matches(doc.metadata, tags)][:k]

    def get_all_categories(self):
        """获取全部 AI 标注分类，给前端下拉框使用"""
        data = self.vectorstore.get()
        cats = set()
        for meta in data["metadatas"]:
            if meta and meta.get("ai_category"):
                cats.add(meta["ai_category"])
        return sorted(list(cats))

    def get_source_summary(self):
        """返回「原始文件 → chunk 数 → AI 标注」的对照表，用于核对原文与AI标注"""
        data = self.vectorstore.get()
        summary = {}
        for meta in data["metadatas"]:
            if not meta:
                continue
            f = meta.get("origin_file") or meta.get("file_name", "未知")
            item = summary.setdefault(f, {
                "chunks": 0,
                "source_type": meta.get("source_type", "original"),
                "ai_category": meta.get("ai_category", ""),
                "ai_tags": meta.get("ai_tags", ""),
                "ingest_time": meta.get("ingest_time", ""),
            })
            item["chunks"] += 1
        return summary


# ---------- 进程内单例 ----------
# 构造 VectorStoreService 会建立 embedding 客户端与 Chroma 连接，
# 上层（Streamlit 每次交互都会重跑脚本）通过本函数复用同一实例。
_default_instance: "VectorStoreService | None" = None


def get_vector_store() -> "VectorStoreService":
    global _default_instance
    if _default_instance is None:
        _default_instance = VectorStoreService()
    return _default_instance
