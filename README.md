# 笔记私有知识库 · Note RAG

把散落在 Markdown / TXT / PDF 里的个人笔记，变成一个**能按分类检索、能多轮追问、每条结论都能回溯到原文**的私有知识库。

面向的是真实痛点：笔记越写越多，靠文件夹和关键词搜索根本找不回来；直接扔给大模型又会出现"答案看着对、但不知道出自哪一段"的幻觉。

---

## 当前状态

| 维度 | 现状 |
| --- | --- |
| 已实现 | 上传解析 → AI 抽取分类/标签/目录 → 分类筛选检索 → 多轮 RAG 问答（带来源） |
| 数据规模 | 单用户、本地 Chroma；当前 3 篇笔记 / 5 个 chunk（小样本验证阶段） |
| 编排 | LangGraph 有状态图（当前单节点，多节点改造见 Roadmap） |
| 评估 | 黄金测试集与指标脚本开发中，暂无数值指标 |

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
        K[用户提问] --> L[LangGraph<br/>rag_infer 节点]
        L --> M[按问题召回]
        M --> N[拼接参考资料<br/>含文件名]
        N --> O[仅依据资料作答<br/>并标注来自《文件》]
    end

    D --> H
    D --> M
    E --> I
```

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
├── app.py                  # Streamlit 入口（三个页签）
├── core/
│   ├── config.py           # 路径 / 模型 / 密钥
│   ├── document_loader.py  # 解析与切分
│   ├── vector_service.py   # Chroma 封装：检索、去重、统计
│   ├── chains.py           # 分类抽取链、检索校验链、RAG 链
│   └── graph_chat.py       # LangGraph 问答图
├── requirements.txt
├── .env.example
├── chroma_db/              # 向量库（本地生成，不入库）
├── upload_tmp/             # 上传落地文件（不入库）
└── note_catalog.md         # 全局目录（本地生成，不入库）
```

---

## Roadmap

**P0 · 可用性与正确性**

- [ ] Chroma 改用 cosine 距离（当前默认 l2，长笔记分数整体下移，阈值定不住）
- [ ] 检索加 `similarity_score_threshold` 与空结果判空（`format_docs` 当前缺判空）
- [ ] 元数据表迁 SQLite，替换两处全表 `vectorstore.get()`
- [ ] 目录按命中文件注入，替代整份 `note_catalog.md` 入 prompt
- [x] 路径与配置集中管理，vector store 进程内单例
- [x] Streamlit 资源缓存（`st.cache_resource`）

**P1 · 检索质量**

- [ ] 黄金测试集（40–60 条）+ Hit Rate@k / MRR / 引用准确率
- [ ] 向量 + BM25 混合召回（RRF 融合），专有名词场景补齐
- [ ] `gte-rerank-v2` 重排 + 按来源文件去重
- [ ] Markdown 按标题切分，`section_path` 进 metadata
- [ ] 分类收敛：入库时给定已有分类列表，避免近义分类膨胀

**P2 · 体验与工程**

- [ ] LangGraph 扩为多节点：查询改写 → 意图路由 → 召回 → 相关性评分 → 生成（评分不过重试）
- [ ] 流式输出 + 会话持久化（`session_id` 隔离）
- [ ] 文档管理面板：列表 / 删除 / 重新入库（`delete_by_file` 已有，待接 UI）
- [ ] 批量上传 + 进度 + 失败重试 + 429 指数退避
- [ ] 引用角标可回跳原文 chunk
- [ ] 部署在线 demo

---

## 已知限制

- 单用户单会话，无鉴权、无租户隔离
- 去重按文件名判断，文件内容改了重传会被判为已存在
- `add_documents` 未显式传 `batch_size`，chunk 数量大时可能触发 embedding 单批上限
- JSON 抽取失败无重试与降级，会中断整次上传
- 尚无自动化测试

以上均在 Roadmap 中，不隐藏。

---

## 技术栈

`Python 3.13` · `Streamlit` · `LangChain` · `LangGraph` · `Chroma` · `DashScope（qwen-plus / text-embedding-v2）` · `pypdf`