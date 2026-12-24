"""全局配置：路径、模型、密钥。

所有路径都基于项目根目录（本文件的上上级目录）计算，不再依赖进程的
当前工作目录。这样无论用 `streamlit run app.py`、PyCharm 直接运行，
还是从其他目录调用，指向的都是同一份数据。
"""
import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

from dotenv import load_dotenv

# 项目根目录：core/config.py -> core -> 项目根
BASE_DIR = Path(__file__).resolve().parent.parent

# 优先读取项目根目录下的 .env（不存在时静默跳过，不影响系统环境变量）
load_dotenv(BASE_DIR / ".env")

DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "").strip()
if not DASHSCOPE_API_KEY:
    raise RuntimeError(
        "未检测到 DASHSCOPE_API_KEY。\n"
        "请在项目根目录复制 .env.example 为 .env，填入阿里云百炼的 API Key；\n"
        "或在系统环境变量中配置后重启终端 / PyCharm。"
    )

# 模型支持通过环境变量覆盖，默认值与当前运行环境一致
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-v2").strip()
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen-plus").strip()

# 运行时数据（均已在 .gitignore 中排除，不入版本库）
PERSIST_DIR = BASE_DIR / "chroma_db"
CATALOG_FILE = BASE_DIR / "note_catalog.md"
UPLOAD_TMP = BASE_DIR / "upload_tmp"

# 检索参数：召回条数 + 可信阈值
# Chroma 用的是余弦距离（collection_metadata={"hnsw:space": "cosine"}），
# 距离 = 1 - cos，取值 0~2，越小越相关：
#   阈值 0.60 ≈ cos 0.40（宽松，短关键词查询能过）
#   阈值 0.55 ≈ cos 0.45（严格，适合完整问句）
RETRIEVE_K = int(os.getenv("RETRIEVE_K", "4"))
RETRIEVAL_THRESHOLD = float(os.getenv("RETRIEVAL_THRESHOLD", "0.6"))

# 混合检索（多路召回 + RRF 融合）开关。
# 默认关闭，保持纯向量基线与线上行为；评测/演示时设 USE_HYBRID=1 或在评测脚本加 --hybrid。
# 注意：RRF 只决定喂给生成节点的块顺序；grade 拒答阈值仍使用向量余弦距离，二者解耦。
USE_HYBRID = os.getenv("USE_HYBRID", "0").strip() in ("1", "true", "True", "yes")
HYBRID_RRF_K = int(os.getenv("HYBRID_RRF_K", "60"))
# 各路的候选条数。数值来自 80 题离线消融（见 eval/report_5routes.md）：
# RRF 里每路每条候选都投 1/(k+rank) 票，候选多的路总票数就大，
# 低精度路会靠数量压过高精度路的准确命中，所以必须按路的精度分配候选数。
# vector 精度最高，给 20；bm25 给 5；结构化路 5；char 兜底路 3。
HYBRID_VECTOR_N = int(os.getenv("HYBRID_VECTOR_N", "20"))
HYBRID_BM25_N = int(os.getenv("HYBRID_BM25_N", "5"))
HYBRID_SECTION_N = int(os.getenv("HYBRID_SECTION_N", "5"))
HYBRID_FILENAME_N = int(os.getenv("HYBRID_FILENAME_N", "5"))
HYBRID_CHAR_N = int(os.getenv("HYBRID_CHAR_N", "3"))
HYBRID_VEC_WEIGHT = float(os.getenv("HYBRID_VEC_WEIGHT", "1.0"))
HYBRID_BM25_WEIGHT = float(os.getenv("HYBRID_BM25_WEIGHT", "1.0"))

# 多路检索：默认五路（向量 / BM25 / 节标题 / 文件名 / 字符 bigram），
# 用逗号分隔的字符串从环境变量覆盖，方便做消融实验，例如：
#   USE_ROUTES=bm25,section        只跑这两路
#   USE_ROUTES=vector,bm25         退回原来的双路行为
MULTI_ROUTES = tuple(
    x.strip() for x in os.getenv("USE_ROUTES", "vector,bm25,section,filename,char").split(",")
    if x.strip()
)
# 每一路的 RRF 权重；结构化路权重低于向量与 BM25，避免结构化信号抢头部
ROUTE_WEIGHTS = {
    "vector": float(os.getenv("W_VECTOR", "1.0")),
    "bm25": float(os.getenv("W_BM25", "1.0")),
    "section": float(os.getenv("W_SECTION", "0.5")),
    "filename": float(os.getenv("W_FILENAME", "0.5")),
    "char": float(os.getenv("W_CHAR", "0.3")),
}

# 每一路的候选条数，供 graph_chat 传给检索器
ROUTE_TOP_N = {
    "vector": HYBRID_VECTOR_N,
    "bm25": HYBRID_BM25_N,
    "section": HYBRID_SECTION_N,
    "filename": HYBRID_FILENAME_N,
    "char": HYBRID_CHAR_N,
}

# 入库分类收敛：AI 抽取分类时优先从以下规范分类中选择（与库内现有分类保持一致）。
# 若确实无法归入，模型可输出简短新分类，代码会记录 warning 但不阻断上传。
ALLOWED_CATEGORIES = [
    "Python基础",
    "Python",
    "LangChain",
    "RAG",
    "Prompt工程",
    "Streamlit",
    "AI基础",
    "AI工具",
    "AI工程",
    "项目开发",
    "高数",
]

PERSIST_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_TMP.mkdir(parents=True, exist_ok=True)

# 运行日志（已在 .gitignore 中排除）：logs/app.log，单文件 1MB，滚动保留 3 份
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

_logging_ready = False


def get_logger(name: str) -> logging.Logger:
    """项目统一的日志入口。

    Streamlit 每次交互都会从头重跑脚本，所以这里用模块级标记保证只配置一次。
    否则每 rerun 一次就多挂一个 handler，同一条日志会被打印、写入多遍。
    """
    global _logging_ready
    root = logging.getLogger("note_kb")
    if not _logging_ready:
        root.setLevel(logging.INFO)
        fmt = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        file_handler = RotatingFileHandler(
            LOG_DIR / "app.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8"
        )
        file_handler.setFormatter(fmt)
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(fmt)
        root.addHandler(file_handler)
        root.addHandler(console_handler)
        _logging_ready = True
    return root.getChild(name)