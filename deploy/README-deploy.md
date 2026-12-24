# 部署手册（阿里云轻量 2核2G / Ubuntu 24.04）

目标：让项目变成一个 7×24 可访问的链接 `http://公网IP:8501`。

---

## 零、先搞清楚：两种部署形态

项目有两个入口，共用同一套 `core/`：

| 形态 | 启动命令 | 提供什么 | 能不能同时跑 |
|---|---|---|---|
| **Streamlit** | `streamlit run app.py` | 只有界面，没有 REST 接口 | 不能 |
| **FastAPI**（推荐） | `uvicorn api.main:app` | 界面 + REST + SSE 流式 + `/docs` | 不能 |

**为什么不能同时跑**：两者都写 `chroma_db`，底层是 SQLite，会出现写锁冲突（`database is locked`）。

**为什么推荐 FastAPI**：`api/main.py` 里自带一个完整操作页（`GET /`，上传 / 检索 / 流式问答 / 笔记管理四块都有），功能和 Streamlit 版对齐。跑它一个进程，页面和接口同时在线，简历上也站得住。

下面的步骤按 FastAPI 为主线写，Streamlit 作为备选放在附录。

---

## 一、部署前检查

| 项目 | 要求 |
|---|---|
| 机器 | 2核2G 以上，系统 **Ubuntu 24.04**（不要应用镜像） |
| 公网 IP | 已分配固定 IPv4 |
| 防火墙 | 轻量控制台 → 防火墙 → 放行 **22**（SSH）、**8501**（对外访问） |
| `.env` | 必须有真实的 `DASHSCOPE_API_KEY`（本地不上传，服务器上单独建） |
| 内存 | 2G 机器必须先有 swap，脚本会自动加 |

---

## 二、代码怎么上传到服务器

> 核心概念：**上传 = 把文件送到 `/root/note_knowledge_base` 这个目录**。
> 服务器上跑的服务读的就是那个目录，所以「改代码」和「上传」是两件事：本地改完必须同步过去，服务重启才生效。

### 方式 A：走 Git（推荐，以后更新最省事）

**本地提交并推送**（PowerShell）：

```powershell
cd D:\develop\PythonProject\note_knowledge_base
git add -A
git commit -m "feat(deploy): FastAPI 上线配置与依赖补齐"
git push
```

**服务器上拉取**：

```bash
cd /root/note_knowledge_base
git pull
```

> `.env`、`chroma_db/`、`venv/`、`logs/` 都在 `.gitignore` 里，`git pull` 不会覆盖服务器上的这些数据，放心。

### 方式 B：只传改动的几个文件（改动小的时候最快）

```powershell
# Windows 本地执行，一次传多个文件
scp "D:\develop\PythonProject\note_knowledge_base\requirements.txt" root@你的IP:/root/note_knowledge_base/
scp "D:\develop\PythonProject\note_knowledge_base\deploy\note-kb-api.service" root@你的IP:/root/note_knowledge_base/deploy/
scp "D:\develop\PythonProject\note_knowledge_base\deploy\nginx-note-kb.conf" root@你的IP:/root/note_knowledge_base/deploy/
scp "D:\develop\PythonProject\note_knowledge_base\deploy\switch-to-api.sh" root@你的IP:/root/note_knowledge_base/deploy/
```

> 目标目录必须写成「文件路径」而不是「目录」，否则 scp 会把文件改名成 `deploy`。

### 方式 C：整包上传（代码还没提交时用）

**千万不要 `scp -r` 整个目录** —— `venv/` 里有上万个文件，传半小时还可能中断。先用 tar 排除掉：

```powershell
cd D:\develop\PythonProject
tar -czf note_kb.tar.gz `
  --exclude=note_knowledge_base/venv `
  --exclude=note_knowledge_base/.git `
  --exclude=note_knowledge_base/.idea `
  --exclude=note_knowledge_base/__pycache__ `
  note_knowledge_base

# 传上去（换成你的 IP）
scp note_kb.tar.gz root@你的IP:/root/
```

服务器上解压覆盖（`venv/` 没打包，所以不会被覆盖）：

```bash
cd /root
tar -xzf note_kb.tar.gz
rm note_kb.tar.gz
```

> 注意脚本是 LF 换行。如果从 Windows 传上去出现 `bash: $'\r': command not found`，执行：
> `sed -i 's/\r$//' /root/note_knowledge_base/deploy/*.sh`

---

## 三、首次部署（机器是空的时候）

```bash
cd /root
git clone https://github.com/xuri-pang/note_knowledge_base.git
cd note_knowledge_base
```

建 `.env`：

```bash
cp .env.example .env
vim .env          # 填 DASHSCOPE_API_KEY=sk-xxxx
chmod 600 .env
```

导入知识库数据（`chroma_db/` 不入库，clone 下来是空的）：

- **A. 本地传上去**（推荐，省 embedding 额度）
  ```powershell
  scp -r "D:\develop\PythonProject\note_knowledge_base\chroma_db" root@你的IP:/root/note_knowledge_base/
  ```
- **B. 上线后在页面「上传笔记」重新批量入库**

一键装环境：

```bash
bash deploy/bootstrap.sh
```

脚本按顺序做 7 件事：检查环境 → 建 4G swap → 装 Python/nginx/git → 建 venv 装依赖 → 校验 `.env` → 校验向量库 → 装 systemd 服务并启动。

预计 8~15 分钟，**卡在 pip 阶段是正常的**（在 swap 上装 chromadb 很慢）。

---

## 四、FastAPI 上线（把服务从 Streamlit 换成 uvicorn）

这一步做的事：停 Streamlit → 启 uvicorn（127.0.0.1:8000）→ nginx 把 8501 转发到 8000。

```bash
cd /root/note_knowledge_base
bash deploy/switch-to-api.sh
```

脚本按顺序做 6 件事：

1. 检查 `venv`
2. 补装依赖（含 **python-multipart**，上传接口必需，缺了会 500）
3. 停掉并禁用 `note-kb`（Streamlit），释放 SQLite 写锁
4. 装 `note-kb-api.service` 并启动 uvicorn
5. 重装 nginx 站点配置（`8501 → 127.0.0.1:8000`）；没有密码就自动生成一个
6. 轮询 `/health` 直到返回 200，打印访问地址

成功后：

| 地址 | 内容 |
|---|---|
| `http://IP:8501` | 简易操作页（上传 / 检索 / 流式问答 / 管理） |
| `http://IP:8501/docs` | Swagger 接口文档 |
| `http://IP:8501/health` | 健康检查 + 库规模 |

> **`--workers 1` 不能改成 2 以上**：多轮会话的 `InMemorySaver` 存在进程内存里，多 worker 会让同一 `thread_id` 落到不同进程，追问时模型「失忆」。要扩多 worker，先把 checkpointer 换成 `SQLiteSaver`。

---

## 五、加/改访问密码

公开链接最大的风险不是被打，是**别人刷光你的 DashScope 额度**。

```bash
# 首次设置（switch-to-api.sh 会自动生成，也可以手动指定）
htpasswd -c /etc/nginx/.htpasswd demo

# 已有密码时改密码（不要加 -c，-c 会清空整个文件）
htpasswd /etc/nginx/.htpasswd demo
```

`switch-to-api.sh` 已经会自动装 nginx 配置并 reload，不需要再单独操作。

---

## 六、日常更新流程

改完代码，标准三步：

```bash
# 1. 本地：提交并推送
git add -A && git commit -m "..." && git push

# 2. 服务器：拉取
cd /root/note_knowledge_base && git pull

# 3. 重启（只在代码变了时，改 .env 也需要）
systemctl restart note-kb-api
```

依赖有变（改了 `requirements.txt`）时，重启前先补装：

```bash
cd /root/note_knowledge_base
source venv/bin/activate
pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/
systemctl restart note-kb-api
```

---

## 七、常用运维命令

| 操作 | 命令 |
|---|---|
| 看服务状态 | `systemctl status note-kb-api` |
| 看实时日志 | `journalctl -u note-kb-api -f` |
| 看应用日志 | `tail -f /root/note_knowledge_base/logs/systemd.log` |
| 看业务审计日志 | `tail -f /root/note_knowledge_base/logs/app.log` |
| 重启 | `systemctl restart note-kb-api` |
| 停服 | `systemctl stop note-kb-api` |
| 开机自启开关 | `systemctl enable/disable note-kb-api` |
| 本地探活 | `curl http://127.0.0.1:8000/health` |
| 看内存 | `free -h` |
| 看端口监听 | `ss -lntp \| grep -E '8000\|8501'` |

---

## 八、报错对照表

| 现象 | 原因 | 处理 |
|---|---|---|
| 浏览器一直转圈超时 | 云防火墙没放行 8501 | 控制台 → 防火墙 → 加规则 |
| `502 Bad Gateway` | uvicorn 没在 8000 监听 | `systemctl status note-kb-api`，看日志 |
| `500` 且日志有 `Form data requires "python-multipart"` | 依赖缺 | `pip install python-multipart==0.0.34` 后重启 |
| `database is locked` | Streamlit 和 FastAPI 同时跑 | `systemctl stop note-kb`，只留一个 |
| `address already in use` | 8000 被占 | `ss -lntp \| grep 8000` 找进程，或改 service 里的端口 |
| `apt install` 报 `Unable to locate` | 源没更新 | `apt-get update -y` 重试 |
| pip 安装中途 `Killed` | 内存不足（swap 没生效） | `free -h` 确认 Swap；`swapon --show` 检查 |
| 服务反复重启 | 启动即崩 | `journalctl -u note-kb-api -n 50 --no-pager` 看 traceback |
| 页面能开、问答报错 | Key 没进环境 | `systemctl show note-kb-api -p Environment` 或 `grep KEY .env` |
| 问答提示 DNS/连接超时 | 服务器出网受限 | `curl -I https://dashscope.aliyuncs.com` |
| 重启后知识库空了 | 数据没挂载 / 传错位置 | `ls -lh chroma_db/`，应看到 sqlite 文件 |
| 流式输出变「一次性出现」 | nginx 开了缓冲 | 确认 `proxy_buffering off`，`nginx -t && systemctl reload nginx` |
| `bash: $'\r': command not found` | 脚本是 Windows 换行 | `sed -i 's/\r$//' deploy/*.sh` |
| 追问时模型不记得上一句 | uvicorn 开了多 worker | 确认 `--workers 1` |

---

## 九、2核2G 专属注意事项

1. **swap 是硬要求**。没 swap，`pip install chromadb` 会被内核 OOM 杀掉，表现是 `Killed`。
2. **首屏慢 10~20 秒正常**：要加载向量库 + 编译 LangGraph，不是服务挂了。`switch-to-api.sh` 的 `/health` 轮询给了 30 秒余量。
3. **绝对不要同时跑 Streamlit 和 FastAPI**。两个进程共用 `chroma_db`（SQLite），会写锁冲突。
4. **`MemoryMax=1600M`** 是保护阈值，超了服务会被杀并自动重启。确实需要更多内存，改 `deploy/note-kb-api.service` 里的数值后 `systemctl daemon-reload`。
5. **上传文件别超过 50M**：2G 内存解析超大 PDF 容易爆。

---

## 十、安全检查清单（上线后逐条过）

- [ ] 已执行 `bash deploy/switch-to-api.sh`（会自动生成访问密码）
- [ ] 访问 `http://IP:8501` 会弹出用户名密码框
- [ ] `.env` 权限是 `600`（`chmod 600 .env`）
- [ ] `.env` 没有出现在 `git status` 里
- [ ] DashScope 后台设了**额度告警**和消费上限
- [ ] `systemctl is-enabled note-kb-api` 返回 `enabled`
- [ ] 手动 `reboot` 一次，1 分钟后链接仍可访问
- [ ] `/docs` 也在密码保护后面（否则接口文档裸奔）

---

## 附录：回滚到 Streamlit

```bash
systemctl stop note-kb-api
systemctl start note-kb
# 把 /etc/nginx/sites-available/note-kb 的 proxy_pass 改回 http://127.0.0.1:8502
sed -i 's#127.0.0.1:8000#127.0.0.1:8502#' /etc/nginx/sites-available/note-kb
nginx -t && systemctl reload nginx
```