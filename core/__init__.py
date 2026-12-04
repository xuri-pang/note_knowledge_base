"""笔记私有知识库 —— 核心逻辑包。

模块划分：
    config          全局配置（路径 / 模型 / 密钥）
    document_loader 文档解析与切分
    vector_service  向量库封装（检索 / 去重 / 统计）
    chains          LangChain 链路（分类抽取、检索校验、RAG 问答）
    graph_chat      LangGraph 有状态问答图
"""

__version__ = "0.1.0"