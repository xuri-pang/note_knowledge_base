"""笔记生命周期：入库 / 更新 / 删除。

页面只负责交互，真正的业务动作放在这里，靠三条顺序保证数据不会脏：

1. 先算后删：切分和 AI 标注都可能失败，失败时旧版本必须原封不动；
2. 先库后目录：向量库写成功之后才写 note_catalog.md，
   目录里不会出现指向空数据的条目；
3. 有日志：删除、更新这类不可逆操作全部留痕到 logs/app.log。
"""
import hashlib
from datetime import datetime
from pathlib import Path

from core.chains import (
    append_to_global_catalog,
    catalog_chain,
    normalize_category,
    remove_from_global_catalog,
)
from core.config import ALLOWED_CATEGORIES, CHAT_MODEL, UPLOAD_TMP, get_logger
from core.document_loader import load_document
from core.vector_service import get_vector_store

logger = get_logger("note_manager")


def safe_file_name(file_name: str) -> str:
    """只保留文件名本身，挡掉路径穿越。

    上传接口拿到的 file_name 来自请求方，可能是 "../../etc/passwd" 或
    "sub/../../x.txt"。直接拼 UPLOAD_TMP / file_name 会写到项目目录外，
    所以统一取 basename 并拒绝空值 / "." / ".."。
    """
    name = Path(str(file_name).replace("\\", "/")).name.strip()
    if not name or name in (".", ".."):
        raise ValueError(f"非法文件名：{file_name!r}")
    return name


def file_md5(raw: bytes) -> str:
    """文件内容指纹，用来区分「同一个名字、不同内容」的更新。"""
    return hashlib.md5(raw).hexdigest()


def _refresh_hybrid_index() -> None:
    """通知混合检索器重建本地索引。

    放在函数内部导入：note_manager → hybrid_retriever 是一条只在上层用得到的
    依赖链（会牵出 jieba / rank_bm25），没必要让所有导入方都跟着付这份成本。
    检索器还没被构建过时 invalidate 直接返回 False，不会白跑一遍分词。
    """
    try:
        from core.hybrid_retriever import invalidate_hybrid_index

        invalidate_hybrid_index()
    except Exception as e:  # 索引刷新失败不能影响入库本身
        logger.warning("混合检索索引刷新失败（不影响入库）：%s", e)


def ingest_file(file_name: str, raw: bytes) -> tuple[str, dict]:
    """把一个文件写进知识库，返回 (动作, AI 标注信息)。

    动作："created" 新建，"updated" 覆盖了旧版本。
    """
    file_name = safe_file_name(file_name)
    vs = get_vector_store()
    md5 = file_md5(raw)

    # 1. 落盘 → 切分 → AI 标注。这三步都可能失败，此时旧版本还没被碰过
    save_path = UPLOAD_TMP / file_name
    save_path.write_bytes(raw)
    chunks = load_document(save_path)
    full_text = "\n".join(c.page_content for c in chunks)
    info = catalog_chain.invoke({
        "content": full_text,
        "allowed_categories": "、".join(ALLOWED_CATEGORIES),
    })
    # 分类收敛：白名单内做大小写/空格规范化；白名单外保留原值并告警，不阻断上传
    info["category"], _ = normalize_category(info.get("category", ""), ALLOWED_CATEGORIES)

    action = "updated" if vs.is_file_exist(file_name) else "created"

    # 2. 旧版本先删干净，否则同名文件会在库里出现两套块
    if action == "updated":
        removed = vs.delete_by_file(file_name)
        logger.info("更新笔记 %s：先清除旧块 %d 个", file_name, removed)

    # 3. 写库。chunk_index 让「查看切分」能按原文顺序还原
    ingest_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for i, chunk in enumerate(chunks):
        chunk.metadata.update({
            # 原文来源（人写的）
            "source_type": "original",
            "origin_file": file_name,
            "origin_path": str(save_path),
            "ingest_time": ingest_time,
            "content_md5": md5,
            "chunk_index": i,
            # AI 生成（模型抽取，字段统一 ai_ 前缀）
            "ai_model": CHAT_MODEL,
            "ai_category": info["category"],
            "ai_tags": ",".join(info["tags"]),
            "ai_toc": info["toc"],
        })
    vs.add_documents(chunks)

    # 4. 库写成功了才动目录；append 内部会先删同名旧条目，天然幂等
    append_to_global_catalog(file_name, info)

    # 5. 混合检索的四路本地索引不随 Chroma 自动更新，必须显式失效，
    #    否则「刚入库的笔记，向量路查得到、BM25/节标题/文件名/bigram 查不到」
    _refresh_hybrid_index()

    logger.info(
        "%s笔记 %s：%d 个片段，分类=%s",
        "新建" if action == "created" else "更新",
        file_name, len(chunks), info["category"],
    )
    return action, info


def delete_note(file_name: str) -> dict:
    """删除一篇笔记：向量库、全局目录、原始文件三处同步清理。

    返回每处实际清理到的内容，方便界面如实告知用户。
    """
    file_name = safe_file_name(file_name)
    vs = get_vector_store()

    removed_chunks = vs.delete_by_file(file_name)
    catalog_removed = remove_from_global_catalog(file_name)

    tmp_path = UPLOAD_TMP / file_name
    file_removed = False
    if tmp_path.exists():
        tmp_path.unlink()
        file_removed = True

    # 删完同样要让四路索引失效，否则被删的块还能被 BM25 等路召回来
    _refresh_hybrid_index()

    logger.info(
        "删除笔记 %s：库内 %d 块｜目录%s｜原始文件%s",
        file_name, removed_chunks,
        "已清除" if catalog_removed else "无条目",
        "已清除" if file_removed else "不存在",
    )
    return {
        "chunks": removed_chunks,
        "catalog": catalog_removed,
        "file": file_removed,
    }