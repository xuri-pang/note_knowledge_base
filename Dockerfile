# syntax=docker/dockerfile:1
# 说明：本镜像只承载 FastAPI 接口层（api/main.py）。
# Streamlit（app.py）继续用 systemd 跑，不进镜像——两个前端共用一个 core/，
# 但向量库是嵌入式 Chroma（PersistentClient），多进程并发写会坏，必须隔离数据目录。
FROM python:3.13.9-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TZ=Asia/Shanghai

WORKDIR /app

# 依赖层单独一层：只改业务代码时不会重装一遍依赖
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# 非 root 运行：容器内固定 uid=1000，宿主机 docker_data/ 需 chown 成同一 uid，
# 否则 Chroma 的 HNSW 索引文件写不进去（表现是能启动但 /health 返回 0 篇）
RUN useradd -m -u 1000 -s /bin/bash app \
    && mkdir -p /app/chroma_db /app/upload_tmp /app/logs \
    && chown -R app:app /app
USER app

EXPOSE 8000

# 健康检查：能返回 200 说明 FastAPI 活着；返回的篇数/块数才是数据挂载是否成功的证据
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).status == 200 else 1)"

# workers 必须是 1：LangGraph 用 InMemorySaver 做会话记忆，多 worker 之间不共享，
# 会出现同一会话在不同进程里记忆不同步
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
