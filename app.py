"""Streamlit 入口：上传入库 / 带筛选检索 / RAG 问答 三个页签。

Streamlit 每次交互都会重跑整个脚本，因此把「向量库连接」和「LangGraph 编译结果」
放进 st.cache_resource，保证整个进程只构建一次。
"""
from datetime import datetime

import streamlit as st

from core.chains import catalog_chain, append_to_global_catalog, build_search_chain
from core.config import CHAT_MODEL, UPLOAD_TMP
from core.document_loader import load_document
from core.graph_chat import build_chat_graph
from core.vector_service import get_vector_store

st.set_page_config(page_title="笔记私有知识库", layout="wide")


@st.cache_resource(show_spinner=False)
def load_resources():
    """返回 (向量库服务, 已编译的问答图)，进程内复用。"""
    return get_vector_store(), build_chat_graph()


vs, chat_graph = load_resources()

tab_upload, tab_search, tab_qa = st.tabs(["📁上传笔记", "🔍笔记检索（带筛选+AI补漏）", "💬知识库问答（LangGraph）"])

# 上传笔记
with tab_upload:
    st.header("上传笔记（支持 txt / md / pdf）")
    uploaded_file = st.file_uploader("选择文件", type=["txt", "md", "pdf"])
    if uploaded_file:
        file_name = uploaded_file.name
        if vs.is_file_exist(file_name):
            st.warning(f"文件【{file_name}】已经入库，跳过，防止重复！")
        else:
            if st.button("解析、分类、入库"):
                save_path = UPLOAD_TMP / file_name
                with open(save_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                with st.spinner("AI提取分类、标签、目录..."):
                    chunks = load_document(save_path)
                    full_text = "\n".join([c.page_content for c in chunks])
                    info = catalog_chain.invoke({"content": full_text})
                    append_to_global_catalog(file_name, info)

                    # ===== 第一层标注：入库时把「原文」与「AI生成」写进 metadata =====
                    ingest_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    for chunk in chunks:
                        chunk.metadata.update({
                            # 原文来源（人写的）
                            "source_type": "original",
                            "origin_file": file_name,
                            "origin_path": str(save_path),
                            "ingest_time": ingest_time,
                            # AI 生成（模型抽取，字段统一 ai_ 前缀）
                            "ai_model": CHAT_MODEL,
                            "ai_category": info["category"],
                            "ai_tags": ",".join(info["tags"]),
                            "ai_toc": info["toc"],
                        })
                    vs.add_documents(chunks)
                st.success("入库成功 ✅")
                st.write("分类（AI生成）：", info["category"])
                st.write("标签（AI生成）：", info["tags"])
                st.caption("以上分类、标签、目录由模型自动抽取，正文为你上传的原始笔记，未做改写。")
                st.text_area("本篇目录（AI生成）", info["toc"], height=180)

    # 来源核对：一眼看清哪些是原文、哪些是AI标注
    with st.expander("📋 数据来源核对（原文 vs AI标注）"):
        summary = vs.get_source_summary()
        if not summary:
            st.info("知识库还是空的，先上传一份笔记吧")
        else:
            st.caption("【内容来源】列中 original = 你上传的原始笔记；【AI标注】列为模型抽取结果，不代表原文。")
            rows = [
                {
                    "原始文件": f,
                    "内容来源": "original（你的笔记）" if v["source_type"] == "original" else v["source_type"],
                    "片段数": v["chunks"],
                    "AI标注分类": v["ai_category"],
                    "AI标注标签": v["ai_tags"],
                    "入库时间": v["ingest_time"],
                }
                for f, v in summary.items()
            ]
            st.dataframe(rows, use_container_width=True)

# 检索（支持分类筛选）
with tab_search:
    st.header("关键词检索笔记，支持分类筛选、AI校验补漏")
    all_cats = vs.get_all_categories()
    select_cat = st.selectbox("筛选分类（不选=全部分类）", ["全部"] + all_cats)
    query = st.text_input("输入检索关键词")
    if st.button("检索") and query.strip():
        cat_arg = None if select_cat == "全部" else select_cat
        search_chain = build_search_chain(category_filter=cat_arg)
        with st.spinner("召回 + AI校验补漏..."):
            res = search_chain.invoke(query)
        st.markdown(res)

# LangGraph 多轮问答
with tab_qa:
    st.header("RAG问答（LangGraph管理对话状态）")
    if "msg_history" not in st.session_state:
        st.session_state.msg_history = []
    question = st.text_input("输入你的问题")
    if st.button("发送提问") and question.strip():
        # 拼接历史
        hist_str = "\n".join(st.session_state.msg_history[-8:])
        input_state = {
            "question": question,
            "history_text": hist_str,
            "messages": []
        }
        out = chat_graph.invoke(input_state)
        answer = out["answer"]
        st.session_state.msg_history.append(f"用户：{question}")
        st.session_state.msg_history.append(f"AI：{answer}")
    for msg in st.session_state.msg_history:
        st.markdown(msg)
    if st.button("清空对话历史"):
        st.session_state.msg_history = []
        st.rerun()