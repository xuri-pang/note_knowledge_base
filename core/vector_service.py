from langchain_chroma import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.documents import Document
from core.config import DASHSCOPE_API_KEY, EMBED_MODEL, PERSIST_DIR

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
        """支持分类、标签筛选的检索器（筛选字段为 AI 标注字段）"""
        filter_dict = {}
        if category and category.strip():
            filter_dict["ai_category"] = category.strip()
        if tags and tags.strip():
            filter_dict["ai_tags"] = {"$contains": tags.strip()}
        if filter_dict:
            return self.vectorstore.as_retriever(search_kwargs={"k": k, "filter": filter_dict})
        return self.vectorstore.as_retriever(search_kwargs={"k": k})

    def search_with_score(self, query: str, k: int = 4, category: str = None, tags: str = None):
        """直接检索并返回 [(Document, 距离)]，距离越小越相关。

        用于检索页直接展示结果，不经过大模型，避免模型把推理过程写给用户看。
        """
        filter_dict = {}
        if category and category.strip():
            filter_dict["ai_category"] = category.strip()
        if tags and tags.strip():
            filter_dict["ai_tags"] = {"$contains": tags.strip()}
        return self.vectorstore.similarity_search_with_score(
            query, k=k, filter=filter_dict or None
        )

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
