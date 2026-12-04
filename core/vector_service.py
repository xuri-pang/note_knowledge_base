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
            collection_name="note_kb"
        )

    def is_file_exist(self, file_name: str) -> bool:
        """根据原始文件名判断是否已入库，实现去重"""
        for field in ("origin_file", "file_name"):
            res = self.vectorstore.get(where={field: file_name})
            if len(res["ids"]) > 0:
                return True
        return False

    def add_documents(self, docs: list[Document]):
        # 新版 langchain-chroma 自动持久化，无需手动 persist()
        self.vectorstore.add_documents(docs)

    def delete_by_file(self, file_name: str):
        """删除某个原始文件对应的全部 chunk"""
        for field in ("origin_file", "file_name"):
            self.vectorstore.delete(where={field: file_name})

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
