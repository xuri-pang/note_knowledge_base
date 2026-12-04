"""全局配置：路径、模型、密钥。

所有路径都基于项目根目录（本文件的上上级目录）计算，不再依赖进程的
当前工作目录。这样无论用 `streamlit run app.py`、PyCharm 直接运行，
还是从其他目录调用，指向的都是同一份数据。
"""
import os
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

PERSIST_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_TMP.mkdir(parents=True, exist_ok=True)