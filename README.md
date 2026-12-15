# 笔记私有知识库 · Note RAG

把散落在 Markdown / TXT / PDF 里的个人笔记，变成一个**能按分类检索、能多轮追问、每条结论都能回溯到原文**的私有知识库。

面向的是真实痛点：笔记越写越多，靠文件夹和关键词搜索根本找不回来；直接扔给大模型又会出现"答案看着对、但不知道出自哪一段"的幻觉。

---

## 当前状态

| 维度 | 现状 |
| --- | --- |
| 已实现 | 上传解析 → AI 抽取分类/标签/目录 → 分类筛选检索 → 多轮 RAG 问答（带来源、低相关度拒答）→ 笔记管理（查看切分 / 删除 / 增量更新） |
| 数据规模 | 单用户、本地 Chroma；当前 36 篇笔记 / 113 个 chunk（余弦距离） |
| 数据管理 | 内容指纹（md5）判重：同名同内容跳过，内容有变更则覆盖旧版本；删除时同步清理向量库 / 全局目录 / 原始文件，并写入审计日志 |
| 编排 | LangGraph 6 节点有状态图：改写 → 检索 → 评分 →（生成 / 重试 / 拒答），checkpointer 按 `thread_id` 管多轮 |
| 切分 | 两级：按 `一.` / `一、` 切节 → 节内按「段落 → 句末标点 → 换行 → 逗号」降级装块（550/80），跨主题块占比 6% |
| 评估 | 文件级 31 题：Hit@1 74.2% / Hit@3 93.5%；块级 26 题：Chunk@1 57.7% / CtxPrecision@4 53.8%（生成侧指标待补，见 Roadmap） |

> 项目仍在校准阶段，没有拿未经验证的数字充门面。指标补全后会更新到本文档。

---

## 架构

```mermaid
flowchart LR
    subgraph 入库
        A[上传 txt/md/pdf] --> B[解析 + 切分<br/>RecursiveCharacterTextSplitter]
        B --> C[LLM 抽取<br/>分类 / 标签 / 目录]
        C --> D[(Chroma<br/>向量 + metadata)]
        C --> E[note_catalog.md<br/>全局目录]
    end

    subgraph 检索
        F[关键词 / 问题] --> G{分类筛选}
        G --> H[向量召回 top-k]
        H --> I[LLM 校验补漏<br/>剔除无关片段]
        I --> J[标注来源的输出]
    end

    subgraph 问答
        K[用户提问] --> L[rewrite<br/>问题改写]
        L --> M[retrieve<br/>向量召回]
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

# 4. 启动
streamlit run app.py
```

打开 <http://localhost:8501>，在「上传笔记」页签上传文件即可入库。

> Key 申请：阿里云百炼控制台 → API-KEY 管理。未配置时启动会直接报错并提示配置方式，不会静默失败。

---

## 目录结构

```
note_knowledge_base/
├── app.py                  # Streamlit 入口（四个页签：上传 / 检索 / 问答 / 笔记管理）
├── core/
│   ├── config.py           # 路径 / 模型 / 密钥 / 检索参数 / 日志
│   ├── document_loader.py  # 解析与切分
│   ├── note_manager.py     # 笔记生命周期：入库、增量更新、删除（含事务顺序）
│   ├── vector_service.py   # Chroma 封装：检索、去重、按文件增删、切分查看
│   ├── net_guard.py        # 模型调用重试与网络自检
│   ├── chains.py           # 分类抽取链、检索校验链、RAG prompt、目录读写
│   └── graph_chat.py       # LangGraph 6 节点问答图
├── eval/
│   ├── questions.jsonl     # 检索评测题库
│   ├── run_eval.py         # 文件级评测：Hit@k / MRR
│   ├── run_eval_chunk.py   # 块级评测：Chunk@k / CtxPrecision / 术语覆盖
│   └── report.md           # 历次评测结果
├── requirements.txt
├── .env.example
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

- [ ] 黄金测试集（40–60 条）+ Hit Rate@k / MRR / 引用准确率
- [x] 块级评估：Chunk@k / CtxPrecision@4 / 术语覆盖（`eval/run_eval_chunk.py`）
- [ ] 向量 + BM25 混合召回（RRF 融合），专有名词场景补齐
- [ ] `gte-rerank-v2` 重排 + 按来源文件去重
- [x] 按笔记结构切分（`一.` / `一、` 切节 → 节内按段落 / 句末标点降级），跨主题块 41% → 6%
- [ ] 分类收敛：入库时给定已有分类列表，避免近义分类膨胀

**P2 · 体验与工程**

- [x] LangGraph 扩为多节点：查询改写 → 召回 → 相关性评分 → 生成（不足重试 / 判断拒答）
- [x] 文档管理面板：列表 / 查看切分 / 删除（库 + 目录 + 原始文件三处联动）
- [x] 内容指纹（md5）判重：同名同内容跳过，内容有变更则覆盖旧版本
- [x] 写操作审计日志（`logs/app.log`，1MB 滚动保留 3 份）
- [ ] 自动化测试（切分 / 碎片合并 / 判重 / 目录增删）
- [ ] 流式输出 + 会话持久化（`session_id` 隔离）
- [ ] 批量上传 + 进度 + 失败重试 + 429 指数退避
- [ ] 引用角标可回跳原文 chunk
- [ ] 部署在线 demo

---

## 已知限制

- 单用户单会话，无鉴权、无租户隔离
- 改造前入库的旧数据没有 `content_md5`，重传这些文件会走「覆盖重建」而不是跳过；重传一次即可补上指纹
- `add_documents` 未显式传 `batch_size`，chunk 数量大时可能触发 embedding 单批上限
- JSON 抽取失败无重试与降级，会中断整次上传
- 尚无自动化测试

以上均在 Roadmap 中，不隐藏。

---

## 技术栈

`Python 3.13` · `Streamlit` · `LangChain` · `LangGraph` · `Chroma` · `DashScope（qwen-plus / text-embedding-v2）` · `pypdf`