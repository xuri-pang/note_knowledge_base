import os

# 从系统环境变量读取，不要再写死，也不要覆盖 os.environ
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "").strip()
if not DASHSCOPE_API_KEY:
    raise RuntimeError("未检测到环境变量 DASHSCOPE_API_KEY，请先配置后重启 PyCharm")

EMBED_MODEL = "text-embedding-v2"
CHAT_MODEL = "qwen-plus"

PERSIST_DIR = "./chroma_db"
CATALOG_FILE = "./note_catalog.md"
UPLOAD_TMP = "./upload_tmp"

os.makedirs(UPLOAD_TMP, exist_ok=True)
