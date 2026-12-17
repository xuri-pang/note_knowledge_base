"""笔记私有知识库 —— 核心逻辑包。

模块划分：
    config             全局配置（路径 / 模型 / 密钥 / 检索参数 / 日志）
    document_loader    文档加载 + 两级切分（按节切分 → 节内降级装块）
    vector_service     Chroma 封装（检索、按文件增删、去重、统计）
    hybrid_retriever   BM25 + 向量 RRF 混合检索（默认关闭，USE_HYBRID=1 开启）
    chains             LangChain 链路（分类抽取、检索校验、RAG prompt、目录读写）
    graph_chat         LangGraph 有状态问答图（改写 → 检索 → 评分 → 生成 / 重试 / 拒答）
    note_manager       笔记生命周期：入库、md5 增量更新、删除（含事务顺序）
    net_guard          网络健壮性：模型调用重试、DNS 自检、统一异常

入口层（不在本包内，二者共用本包的同一套内核）：
    app.py             Streamlit 界面：上传 / 检索 / 问答 / 笔记管理
    api/main.py        FastAPI 接口层：REST + SSE 流式
"""

__version__ = "0.2.0"
