# 笔记私有知识库 · Note RAG

把散落在 Markdown / TXT / PDF 里的个人笔记，变成一个**能按分类检索、能多轮追问、每条结论都能回溯到原文**的私有知识库。

面向的是真实痛点：笔记越写越多，靠文件夹和关键词搜索根本找不回来；直接扔给大模型又会出现"答案看着对、但不知道出自哪一段"的幻觉。

---

## 当前状态

| 维度 | 现状 |
| --- | --- |
| 已实现 | 上传解析 → AI 抽取分类/标签/目录 → 分类筛选检索 → 多轮 RAG 问答（带来源、低相关度拒答）→ 笔记管理（查看切分 / 删除 / 增量更新） |
| 数据规模 | 单用户、本地 Chroma；当前 **52 篇笔记 / 226 个 chunk**（cosine 距离，2026-12-26 核对） |
| 数据管理 | 内容指纹（md5）判重：同名同内容跳过，内容有变更则覆盖旧版本；删除时同步清理向量库 / 全局目录 / 原始文件，并写入审计日志 |
| 编排 | LangGraph 6 节点有状态图：改写 → 检索 → 评分 →（生成 / 重试 / 拒答），checkpointer 按 `thread_id` 管多轮 |
| 切分 | 三级：按 `一.` / `一、` 切节（允许行首缩进）→ 节内按「段落 → 句末标点 → 换行 → 逗号」降级装块（550/80）→ **节内合并修复**（短块左吞右、装不下独立并记日志、拼接剥 overlap、表格/代码块不参与合并），块 metadata 带 `section_title` / `chunk_index` |
| 混合检索 | 已实现 **五路 RRF 融合**（向量 / BM25 / 节标题 / 文件名 / 字符 bigram，`core/hybrid_retriever.py`，k=60，候选数按各路精度分配 20/5/5/5/3，权重 1.0/1.0/0.5/0.5/0.3 且可配）；同一 80 题集**纯向量 vs 五路**对照：Hit@1 **67.5% → 71.2%**、Hit@3 **77.5% → 86.2%**、Hit@4 **80.0% → 86.2%**、MRR **0.725 → 0.775**（参数与线上默认一致：bm25 候选 5、权重已进融合层；明细见 `eval/report.md`）；默认关闭，`.env` 设 `USE_HYBRID=1` 开启 |
| 评估 | 自建 **80 题评测集**（72 库内 + 8 库外拒答，覆盖全部笔记、5 类题型），检索侧 Hit@K/MRR 与生成侧引用/拒答率自动评测；生成侧混合 RRF（grade 修复后）Hit@1 76.4% / Hit@3 98.6% / Hit@K **100.0%**、MRR 0.869，库外拒答 100%、引用精确率 100%（详见 `eval/report.md`、`eval/report_generation.md`；五路消融见 `eval/report_5routes.md`） |

> 以上指标均来自 `eval/` 离线评测（rules 裁判，非线上监控），口径与逐题明细见评测报告；项目仍在校准阶段，没有拿未经验证的数字充门面。

---

## 架构

```mermaid
flowchart LR
    subgraph 入库
        A[上传 txt/md/pdf] --> B[解析 + 三级切分<br/>按 一./一、 切节<br/>节内递归装块 550/80<br/>节内合并修复]
        B --> C[LLM 抽取<br/>分类 / 标签 / 目录]
        C --> D[(Chroma<br/>向量 + metadata)]
        C --> E[note_catalog.md<br/>全局目录]
    end

    subgraph 检索
        F[关键词 / 问题] --> G{分类筛选}
        G --> H[向量召回 top-k<br/>或 BM25+向量 RRF 混合]
        H --> I[LLM 校验补漏<br/>剔除无关片段]
        I --> J[标注来源的输出]
    end

    subgraph 问答
        K[用户提问] --> L[rewrite<br/>问题改写]
        L --> M[retrieve<br/>向量 / 混合 RRF]
        M --> N[grade<br/>距离评分]
        N -->|达标| O[generate<br/>仅依据资料作答]
        N -->|不达标| P[retry<br/>放宽查询]
        P --> M
        N -->|重试仍不达标| Q[refuse<br/>明确拒答]
        O --> R[标注来源 + 写入会话]
        Q --> R
    end

    D --> H
    D --> M
    E --> I
```

问答侧用一个 `thread_id` 对应一条会话线，历史由 checkpointer 存取；点「重新提问」就是换一个 `thread_id`，天然开新话题。

---

## 核心设计

### 1. 三层来源标注，压制"AI 标注冒充原文"

RAG 项目最容易出的问题不是答不出，而是答得"很像"却来源错位。这里在三个层面重复声明内容属性：

- **入库层**：metadata 中原文与 AI 生成字段用 `source_type` / `ai_` 前缀严格分开
- **文档层**：`note_catalog.md` 每个字段标注「（AI生成）」，并写明以正文为准
- **提示层**：喂给模型的每段资料前都带 `【内容属性】用户原始笔记` 与 `【来源文件】`

metadata 字段约定：

| 字段 | 归属 | 说明 |
| --- | --- | --- |
| `source_type` | 原文 | 固定为 `original` |
| `origin_file` / `origin_path` | 原文 | 来源文件名与落地路径 |
| `ingest_time` | 原文 | 入库时间 |
| `ai_model` | AI 生成 | 抽取所用模型 |
| `ai_category` / `ai_tags` / `ai_toc` | AI 生成 | 分类、标签、篇内目录 |

### 2. 生成侧强约束

问答提示词里明确四件事：只依据参考资料、无资料直接说"笔记中没有相关内容"、结论必须注明《文件名》、冲突时分别标注来源。宁可不答，也不让模型用外部知识填补。

### 3. 配置与路径

- Key 走 `.env`（`python-dotenv`），代码里不出现明文
- 数据路径基于项目根目录计算，不依赖启动时的工作目录
- 向量库封装在 `VectorStoreService` 单类内，将来换库只改这一处

### 4. 数据生命周期：先算后删、先库后目录

写操作最容易留下脏数据，这里用顺序约束兜住：

```
新建/更新：落盘 → 切分 → AI 标注 →（若是更新）删旧块 → 写库 → 最后写目录
删除：      删库块 → 删目录条目 → 删原始文件 → 写审计日志
```

- **先算后删**：切分和 AI 标注都可能失败，这三步排在删旧数据之前，失败时旧版本原封不动
- **先库后目录**：向量库写成功才写 `note_catalog.md`，目录里不会出现指向空数据的条目
- **目录操作幂等**：写入前先清同名条目，删除时按块精确比对文件名，其余字节原样保留
- **可追溯**：删除、更新都写 `logs/app.log`，事后能查"哪篇、什么时候、清了多少块"

---

## 快速开始

**环境要求**：Python 3.13（本地实测 3.13.9）

```bash
# 1. 克隆后进入项目
cd note_knowledge_base

# 2. 安装依赖
pip install -r requirements.txt

# 3. 配置密钥
copy .env.example .env        # Windows
# 编辑 .env，填入阿里云百炼的 DASHSCOPE_API_KEY

# 4. 启动（两种入口，共用同一套 core/）
streamlit run app.py              # 界面入口
uvicorn api.main:app --port 8000  # 接口入口
```

打开 <http://localhost:8501>，在「上传笔记」页签上传文件即可入库。

**接口入口**：打开 <http://127.0.0.1:8000> 是简易操作页（上传 / 检索 / 流式问答 / 管理），<http://127.0.0.1:8000/docs> 是自动生成的接口文档。

**线上部署**：云服务器上以 **Streamlit 单进程**方式运行。两个入口不能同时跑——共用同一个 `chroma_db`（SQLite）会 `database is locked`。`deploy/` 下备有 systemd 单元与 nginx 反代配置，切到 FastAPI 后必须保持 `--workers 1`（会话 checkpointer 在进程内存，多 worker 会让同一 `thread_id` 落到不同进程），步骤见 `deploy/README-deploy.md`。

**可选：Docker 方式启动接口层**

```bash
# 1. 准备隔离的数据目录：容器版不与 systemd 版共用 chroma_db，
#    避免两边同时写同一个 SQLite 索引；uid=1000 必须与镜像内的非 root 用户对齐，
#    否则 Chroma 的 HNSW 文件写不进去，表现为能启动但 /health 返回 0 篇
mkdir -p docker_data/chroma_db docker_data/upload_tmp docker_data/logs
cp -r chroma_db/. docker_data/chroma_db/
[ -f note_catalog.md ] && cp note_catalog.md docker_data/note_catalog.md || touch docker_data/note_catalog.md
chown -R 1000:1000 docker_data

# 2. 构建并启动（宿主机 8001 → 容器 8000，避开 systemd 版占用的 8000）
docker compose up -d --build

# 3. 验证
curl -s http://127.0.0.1:8001/health
```

镜像只承载 FastAPI 接口层（Streamlit 仍用 systemd），依赖层与代码层分开以便增量构建，非 root 运行并带 `HEALTHCHECK`，`--workers 1` 是硬要求。**注意：本方案配置已就位，但尚未在容器环境完成 build 验证**，`/health` 返回真实篇数/块数才算通过。

**可选：开启混合检索（BM25 + 向量 RRF）**

在 `.env` 中加一行 `USE_HYBRID=1` 后重启；默认 `0` 走纯向量。RRF 只决定喂给生成节点的块顺序，grade 拒答阈值仍使用向量余弦距离，二者解耦。命令行评测可直接加 `--hybrid`（见 `eval/run_eval_generation.py --help`）。

> Key 申请：阿里云百炼控制台 → API-KEY 管理。未配置时启动会直接报错并提示配置方式，不会静默失败。

---

## HTTP 接口

内核与接入层解耦：`core/` 提供切分、检索、LangGraph 编排，`app.py`（Streamlit）和 `api/main.py`（FastAPI）是同一套内核的两个入口。接口层不含业务逻辑，只做协议转换。

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/health` | 健康检查 + 库规模 |
| GET | `/` | 内嵌操作页（上传 / 检索 / 流式问答 / 管理） |
| GET | `/documents` | 列出笔记（支持 `keyword` 筛选） |
| GET | `/documents/{file_name}` | 查看某篇的切分结果 |
| POST | `/documents` | 上传笔记（新建 / 内容变更则覆盖） |
| DELETE | `/documents/{file_name}` | 删除（库 + 目录 + 原始文件） |
| GET | `/search` | 向量检索，返回片段与距离（不调大模型） |
| POST | `/chat` | RAG 问答，一次性返回 |
| POST | `/chat/stream` | 同上，SSE 流式推送 |

调用示例：

```bash
curl -F "file=@笔记.txt" http://127.0.0.1:8000/documents
curl "http://127.0.0.1:8000/search?q=虚拟环境&k=3"
curl -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" \
     -d '{"question":"虚拟环境是什么","thread_id":"demo"}'
```

流式接口的事件序列（每行一个 `data:`）：

```
{"type":"start","thread_id":"..."}                  开始，回传会话 id
{"type":"token","text":"虚拟"}                       逐字
{"type":"end","sources":["..."],"refused":false}    正文结束，带来源
{"type":"error","detail":"..."}                     出错
```

实现上行：图的生成节点用 `get_stream_writer()` 推 custom 事件，接口层用 `astream(stream_mode="custom")` 转发；流式模型与原来的 `llm` 分开（后者被重试包成了 `RunnableLambda`，`.stream()` 只会一次性返回，拿不到逐字 token）。Streamlit 不传 `stream` 标志，走的仍是原来的 `invoke`，互不影响。

---

## 目录结构

```
note_knowledge_base/
├── app.py                  # Streamlit 入口（四个页签：上传 / 检索 / 问答 / 笔记管理）
├── api/
│   ├── __init__.py
│   └── main.py             # FastAPI 接入层：REST + SSE，含简易操作页（GET /）
├── core/
│   ├── config.py           # 路径 / 模型 / 密钥 / 检索与混合检索参数 / 日志
│   ├── document_loader.py  # 解析与切分
│   ├── note_manager.py     # 笔记生命周期：入库、增量更新、删除（含事务顺序）
│   ├── vector_service.py   # Chroma 封装：检索、去重、按文件增删、切分查看
│   ├── hybrid_retriever.py  # BM25 + 向量 RRF 混合检索（search / search_chat）
│   ├── net_guard.py        # 模型调用重试与网络自检
│   ├── chains.py           # 分类抽取链、检索校验链、RAG prompt、目录读写（旧 LCEL 链）
│   └── graph_chat.py       # LangGraph 6 节点问答图（主链，支持混合检索）
├── eval/
│   ├── questions.jsonl         # 旧版 31 题检索回归集
│   ├── questions_v2.jsonl     # 80 题评测集（72 库内 + 8 库外拒答，5 类题型）
│   ├── run_eval.py            # 检索侧评测：Hit@k / MRR，支持 --hybrid 与权重参数
│   ├── run_eval_generation.py # 生成侧评测：引用精确率/覆盖率、拒答率，支持 --hybrid
│   ├── run_eval_chunk.py      # 块级评测：Chunk@k / CtxPrecision / 术语覆盖
│   ├── report.md              # 检索侧历次 A/B 报告
│   ├── report_generation.md   # 生成侧历次对照报告（顶部为最新汇总）
│   └── results/               # 逐题 JSON 与运行日志（本地生成，不入库）
├── scripts/
│   └── normalize_metadata.py  # 元数据归一化 / 分类收敛工具（一次性治理脚本）
├── Dockerfile              # 接口层的容器镜像（非 root、依赖分层、带 HEALTHCHECK）
├── docker-compose.yml      # 单服务编排，数据目录挂 volume，端口 8001
├── .dockerignore
├── requirements.txt
├── .env.example
├── docker_data/            # 容器版专用数据目录（与 systemd 版隔离，不入库）
├── chroma_db/              # 向量库（本地生成，不入库）
├── upload_tmp/             # 上传落地文件（不入库）
├── logs/                   # 运行与审计日志 logs/app.log（不入库）
└── note_catalog.md         # 全局目录（本地生成，不入库）
```

---

## Roadmap

**P0 · 可用性与正确性**

- [x] Chroma 改用 cosine 距离（`collection_metadata={"hnsw:space": "cosine"}`，阈值 0.6 ≈ cos 0.4）
- [ ] 检索加 `similarity_score_threshold` 与空结果判空（`format_docs` 当前缺判空）
- [ ] 元数据表迁 SQLite，替换两处全表 `vectorstore.get()`
- [ ] 目录按命中文件注入，替代整份 `note_catalog.md` 入 prompt
- [x] 路径与配置集中管理，vector store 进程内单例
- [x] Streamlit 资源缓存（`st.cache_resource`）

**P1 · 检索质量**

- [x] 黄金测试集 + Hit Rate@k / MRR / 引用准确率：80 题（72 库内 + 8 库外拒答，5 类题型），检索侧 `run_eval.py`、生成侧 `run_eval_generation.py`
- [x] 块级评估：Chunk@k / CtxPrecision@4 / 术语覆盖（`eval/run_eval_chunk.py`）
- [x] 向量 + BM25 混合召回（RRF 融合）：`core/hybrid_retriever.py`，jieba 分词 + BM25Okapi + RRF（k=60，**按路精度分配候选数与权重**：向量 1.0/20 条、BM25 1.0/5 条、节标题 0.5/5 条、文件名 0.5/5 条、字符 bigram 0.3/3 条），已完成检索侧 6 组与生成侧 A/B；默认关闭，`USE_HYBRID=1` 开启
- [ ] `gte-rerank-v2` 重排 + 按来源文件去重（解决低精度路在 RRF 里靠候选数抢头部的问题，待选型/计费决策）
- [x] 按笔记结构切分（`一.` / `一、` 切节 → 节内按段落 / 句末标点降级），跨主题块 41% → 6%
- [x] 合并规则闭环：节内合并、550 硬上限、装不下独立并记日志、剥重复 overlap、表格/代码块隔离；不再有跨节拼接与超限块
- [x] 分类收敛：入库时给定 11 类白名单（`core/config.py: ALLOWED_CATEGORIES`）+ 入库校验，避免近义分类膨胀

**P2 · 体验与工程**

- [x] LangGraph 扩为多节点：查询改写 → 召回 → 相关性评分 → 生成（不足重试 / 判断拒答）
- [x] 文档管理面板：列表 / 查看切分 / 删除（库 + 目录 + 原始文件三处联动）
- [x] 内容指纹（md5）判重：同名同内容跳过，内容有变更则覆盖旧版本
- [x] 写操作审计日志（`logs/app.log`，1MB 滚动保留 3 份）
- [ ] 自动化测试（切分 / 碎片合并 / 判重 / 目录增删，pytest + CI）
- [x] 多轮会话与 `thread_id` 隔离（LangGraph InMemorySaver，进程内，重启丢失）
- [x] REST 接口层：FastAPI 暴露入库 / 检索 / 问答 / 删除，SSE 流式输出，含简易操作页
- [ ] 会话持久化（SQLite checkpointer，重启保留历史）
- [x] 流式输出（`/chat/stream`，生成节点用 `get_stream_writer` 推 custom 事件）
- [x] 批量上传 + 进度条 + 逐文件失败收集（`app.py` 上传页）；429 指数退避待完善
- [ ] 引用角标可回跳原文 chunk
- [x] FastAPI 接口层（REST + SSE 流式），`api/main.py`
- [ ] 线上切到 FastAPI（当前云服务器上跑的是 Streamlit 版）
- [ ] Docker 容器化（`Dockerfile` / `docker-compose.yml` 已提供，数据经 volume 隔离；**尚未在容器环境完成 build 验证**）

---

## 已知限制

- 单用户单会话，无鉴权、无租户隔离
- 混合检索默认关闭（`USE_HYBRID=0`），且尚未在 Streamlit 界面提供开关；当前线上问答仍走纯向量，混合方案仅完成离线 A/B 验证
- 多轮历史存于 LangGraph `InMemorySaver`（进程内），服务重启后会话丢失；持久化见 Roadmap
- 评测集为自建 80 题、rules 裁判（文件名命中 + 引用正则 + 拒答 marker），能客观衡量检索/引用/拒答，但不评判答案语义忠实度，样本规模有限，结论需结合逐题明细
- 阈值 0.6 对部分口语化查询偏严（如 #49 距离 0.6281 临界误拒），库外 #44（0.64）正确拒答，区分度仍需数据驱动扫参或 rerank
- `add_documents` 未显式传 `batch_size`，chunk 数量大时可能触发 embedding 单批上限
- 入库时的 JSON 抽取有两层防护：**字段缺失/类型错误**已兜底（`tags` 给成字符串、缺 `toc`、整体不是 dict 都会收敛成空值，上传照常完成）；但**模型完全没返回 JSON** 时会抛 `ValueError` 中断本次上传，且文件已落盘
- 尚无自动化测试与 CI

以上均在 Roadmap 中，不隐藏。

---

## 技术栈

`Python 3.13` · `FastAPI` · `Streamlit` · `LangChain` · `LangGraph` · `Chroma` · `DashScope（qwen-plus / text-embedding-v2）` · `BM25（rank_bm25 + jieba）` · `pypdf` · `python-dotenv`

> 已引入：`FastAPI` + `Uvicorn`（`api/`，提供 REST 与 SSE）；`Docker` 已提供 `Dockerfile` + `docker-compose.yml`，但容器环境尚未完成 build 验证（见 Roadmap P2）。