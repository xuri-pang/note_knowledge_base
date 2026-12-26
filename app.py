"""Streamlit 入口：上传入库 / 检索 / RAG 问答 / 笔记管理 四个页签。

Streamlit 每次交互都会重跑整个脚本，因此把「向量库连接」和「LangGraph 编译结果」
放进 st.cache_resource，保证整个进程只构建一次。
"""
import uuid

import streamlit as st

from core.chains import build_search_chain
from core.config import RETRIEVAL_THRESHOLD
from core.graph_chat import build_chat_graph
from core.net_guard import LLMCallError, check_dashscope_dns
from core.note_manager import delete_note, file_md5, ingest_file
from core.vector_service import get_vector_store

st.set_page_config(page_title="笔记私有知识库", layout="wide")


@st.cache_resource(show_spinner=False)
def load_resources():
    """返回 (向量库服务, 已编译的问答图)，进程内复用。"""
    return get_vector_store(), build_chat_graph()


@st.cache_data(ttl=60, show_spinner=False)
def net_self_check() -> tuple[bool, str]:
    """每 60 秒最多做一次 DNS 自检，避免网络问题以整屏 traceback 的形式糊在页面上。"""
    return check_dashscope_dns()


vs, chat_graph = load_resources()

net_ok, net_msg = net_self_check()
if not net_ok:
    st.error("网络自检未通过，模型调用会失败：")
    st.code(net_msg, language="text")

tab_upload, tab_search, tab_qa, tab_manage = st.tabs([
    "📁上传笔记",
    "🔍笔记检索（带筛选+AI补漏）",
    "💬知识库问答（LangGraph）",
    "📚笔记管理",
])

# 上传笔记部分
with tab_upload:
    st.header("上传笔记（支持 txt / md / pdf，可一次选多个）")
    uploaded_files = st.file_uploader(
        "选择文件（按住 Ctrl / Shift 可多选）",
        type=["txt", "md", "pdf"],
        accept_multiple_files=True,
    )
    if uploaded_files:
        st.caption(f"已选择 {len(uploaded_files)} 个文件：" + "、".join(f.name for f in uploaded_files))
        if st.button(f"解析、分类、入库（{len(uploaded_files)} 个）"):
            progress = st.progress(0.0)
            created, updated, skipped, failed = [], [], [], []
            total = len(uploaded_files)

            for idx, uploaded_file in enumerate(uploaded_files, 1):
                file_name = uploaded_file.name
                progress.progress((idx - 1) / total, text=f"处理 {idx}/{total}：{file_name}")
                raw = bytes(uploaded_file.getbuffer())

                # 判重看内容指纹，不只看名字：同名但内容改过，应当覆盖旧版本
                old_hash = vs.get_file_hash(file_name) if vs.is_file_exist(file_name) else None
                if old_hash is not None and old_hash == file_md5(raw):
                    skipped.append(file_name)
                    continue

                try:
                    action, info = ingest_file(file_name, raw)
                    (created if action == "created" else updated).append((file_name, info))
                except LLMCallError as e:
                    failed.append((file_name, f"模型调用失败：{e}"))
                except Exception as e:
                    failed.append((file_name, str(e)))

            progress.progress(1.0, text="批量处理完成")

            # ===== 批次结果汇总 =====
            if created:
                st.success(f"新建入库 {len(created)} 个文件 ✅")
            if updated:
                st.success(f"内容有变、已覆盖旧版本 {len(updated)} 个 🔄")
            for name, info in created + updated:
                with st.expander(f"📄 {name}"):
                    st.write("分类（AI生成）：", info["category"])
                    st.write("标签（AI生成）：", info["tags"])
                    st.text_area("本篇目录（AI生成）", info["toc"], height=150, key=f"toc_{name}")
            if skipped:
                st.warning(f"内容未变、跳过 {len(skipped)} 个：" + "、".join(skipped))
            if failed:
                st.error(f"失败 {len(failed)} 个：")
                for name, reason in failed:
                    st.code(f"{name}：{reason}", language="text")
            if created or updated:
                st.caption("以上分类、标签、目录由模型自动抽取，正文为你上传的原始笔记，未做改写。")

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
            st.dataframe(rows, width="stretch")

# 笔记检索部分（支持分类筛选）
with tab_search:
    st.header("关键词检索笔记")
    st.caption("直接列出向量检索命中的笔记片段；需要 AI 帮你筛相关片段时，勾选下方选项。")

    all_cats = vs.get_all_categories()
    col_a, col_b = st.columns([2, 1])
    with col_a:
        select_cat = st.selectbox("分类筛选（不选=全部分类）", ["全部"] + all_cats)
    with col_b:
        top_k = st.number_input("返回条数", min_value=1, max_value=10, value=4, step=1)

    query = st.text_input("输入检索关键词")
    use_ai = st.checkbox("使用 AI 校验补漏（会调用大模型，较慢）", value=False)

    if st.button("检索") and query.strip():
        cat_arg = None if select_cat == "全部" else select_cat

        with st.spinner("检索中..."):
            try:
                results = vs.search_with_score(query, k=int(top_k), category=cat_arg)
            except Exception as e:
                results = []
                st.error("检索失败：")
                st.code(str(e), language="text")

        if results:
            best = min(score for _, score in results)
            st.caption(
                f"命中 {len(results)} 条片段；相关度 = 1 - 余弦距离，"
                f"低于 {1 - RETRIEVAL_THRESHOLD:.2f} 视为不达标"
            )
            if best > RETRIEVAL_THRESHOLD:
                st.warning(
                    f"最接近的一条距离也有 {best:.3f}（相关度 {max(0.0, 1 - best):.2f}），"
                    f"说明笔记库里可能没有直接相关的内容，下面是语义上最接近的片段，仅供参考。"
                )
            for i, (doc, score) in enumerate(results, 1):
                meta = doc.metadata or {}
                fname = meta.get("origin_file") or meta.get("file_name", "未知文件")
                cat = meta.get("ai_category", "")
                with st.expander(
                    f"{i}. {fname}　｜　分类：{cat}　｜　"
                    f"相关度 {max(0.0, 1 - score):.2f}（距离 {score:.3f}）"
                ):
                    if meta.get("ai_tags"):
                        st.caption("标签（AI生成）：" + meta["ai_tags"])
                    st.markdown("**原文片段**")
                    st.write(doc.page_content)
        elif query.strip():
            st.info("没有检索到相关笔记片段，换个关键词或取消分类筛选再试。")

        if use_ai and results:
            st.divider()
            st.markdown("**AI 校验补漏结果**")
            with st.spinner("AI 正在筛选相关片段..."):
                try:
                    res = build_search_chain(category_filter=cat_arg).invoke(query)
                    st.markdown(res)
                except LLMCallError as e:
                    st.error("调用模型失败，请检查网络后重试。")
                    st.code(str(e), language="text")

# LangGraph 多轮问答---知识库部分
with tab_qa:
    st.header("RAG问答（LangGraph管理对话状态）")

    # 结构化历史：[{"role": "user"/"assistant", "content": "..."}]
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []
    if "seg_start" not in st.session_state:
        st.session_state.seg_start = 0  # 当前话题段落的起始下标
    # 一个 thread_id = 一条会话线，LangGraph 的 checkpointer 按它存/取历史
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())

    # 上一轮选了「重新提问」，本轮渲染选项前把选择复位
    if st.session_state.pop("_reset_mode", False):
        st.session_state["qa_mode"] = "紧接着询问"

    # ---------- 对话记录 ----------
    for m in st.session_state.chat_messages:
        if m["role"] == "divider":
            st.divider()
            continue
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("sources"):
                st.caption("📎 参考资料：" + "、".join(m["sources"]))

    has_history = any(m["role"] in ("user", "assistant") for m in st.session_state.chat_messages)

    # ---------- 询问方式：第一轮不给选项，之后给两个 ----------
    if has_history:
        ask_mode = st.radio(
            "这一轮怎么问？",
            ["紧接着询问", "重新提问"],
            horizontal=True,
            key="qa_mode",
            help="紧接着询问：AI 会参考上面的对话；重新提问：开启新话题，本次不参考上文（历史记录仍保留）",
        )
    else:
        ask_mode = "首次提问"

    # ---------- 输入区 ----------
    with st.form("qa_form", clear_on_submit=True):
        question = st.text_input(
            "你的问题",
            placeholder="请输入你要问的问题",
            label_visibility="collapsed",
        )
        send = st.form_submit_button("发送提问")

    if send and not question.strip():
        st.warning("问题不能为空")

    if send and question.strip():
        # 选择「重新提问」时插一条分隔线，并把历史起点移到这里，等于开新话题
        if ask_mode == "重新提问":
            st.divider()
            st.session_state.chat_messages.append({"role": "divider", "content": ""})
            st.session_state.seg_start = len(st.session_state.chat_messages)
            # 换一条会话线：新 thread_id 让图里不带上一话题的历史
            st.session_state.thread_id = str(uuid.uuid4())

        st.session_state.chat_messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        # 历史只取「当前话题段落」内的消息，重新提问后这里就是空的
        seg = [
            m for m in st.session_state.chat_messages[st.session_state.seg_start:-1]
            if m["role"] in ("user", "assistant")
        ]

        def _fmt_history(m: dict) -> str:
            """AI 的每轮回答后面附上它当时真实检索到的文件，方便后续问「来自哪个文件」"""
            if m["role"] == "user":
                return f"用户：{m['content']}"
            text = f"AI：{m['content']}"
            if m.get("sources"):
                text += f"\n（本条回答参考的文件：{'、'.join(m['sources'])}）"
            return text

        hist_str = "\n".join(_fmt_history(m) for m in seg[-8:])

        input_state = {
            "question": question,
            "history_text": hist_str,
            "messages": [],
            # 必须显式归零：rewrite_node 里写的是 state.get("retry", 0)，
            # 带 checkpointer 的图会把上一轮最终状态合并进来，
            # 不传就会继承「上一轮已经重试过」的计数，
            # 导致本轮 route_after_grade 直接判 refuse、跳过重试。
            "retry": 0,
        }

        with st.chat_message("assistant"):
            with st.spinner("检索 + 生成中..."):
                sources = []
                try:
                    out = chat_graph.invoke(
                        input_state,
                        config={"configurable": {"thread_id": st.session_state.thread_id}},
                    )
                    answer = out["answer"]
                    sources = out.get("sources") or []
                except LLMCallError as e:
                    answer = "调用模型失败，请检查网络后重试。"
                    st.code(str(e), language="text")
            st.markdown(answer)
            if sources:
                st.caption("📎 参考资料：" + "、".join(sources))

        st.session_state.chat_messages.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )

        # 新话题已经开启，下一轮默认回到「紧接着询问」
        if ask_mode == "重新提问":
            st.session_state["_reset_mode"] = True

        # 第一轮结束后必须重跑一次，否则「紧接着询问 / 重新提问」选项不会出现在页面上
        if not has_history:
            st.rerun()

    # ---------- 清空 ----------
    if has_history:
        if st.button("清空全部对话"):
            st.session_state.chat_messages = []
            st.session_state.seg_start = 0
            st.session_state.thread_id = str(uuid.uuid4())
            st.rerun()

    if st.session_state.chat_messages:
        if st.button("清空对话历史"):
            st.session_state.chat_messages = []
            st.session_state.thread_id = str(uuid.uuid4())
            st.rerun()

# 笔记管理部分（查看切分效果 / 删除）
with tab_manage:
    st.header("笔记管理")
    st.caption(
        "看清库里到底有哪些笔记、每篇被切成了几块。删错了可以直接删掉，"
        "再回「上传笔记」重传一遍即可（同名文件会覆盖旧版本）。"
    )

    # 删除/切换操作后重跑一次页面，用这条消息把结果告诉用户
    flash = st.session_state.pop("manage_flash", None)
    if flash:
        st.success(flash)

    summary = vs.get_source_summary()
    if not summary:
        st.info("知识库还是空的，先去「上传笔记」传一份吧。")
    else:
        total_chunks = sum(v["chunks"] for v in summary.values())
        col_l, col_r = st.columns([2, 1])
        with col_l:
            keyword = st.text_input(
                "按文件名筛选", placeholder="留空显示全部", key="manage_kw"
            )
        with col_r:
            st.metric("笔记 / 片段", f"{len(summary)} 篇 / {total_chunks} 块")

        names = sorted(n for n in summary if keyword.strip().lower() in n.lower())
        if not names:
            st.info("没有匹配的文件名。")

        for name in names:
            info = summary[name]
            c1, c2, c3, c4, c5, c6 = st.columns([4, 1, 1.4, 1.8, 0.8, 0.8])
            c1.markdown(f"**{name}**")
            c2.caption(f"{info['chunks']} 块")
            c3.caption(info["ai_category"] or "—")
            c4.caption(info["ingest_time"] or "—")

            # 查看 / 删除 二选一：展开一个就收起另一个，避免页面太长
            if c5.button("查看", key=f"view_{name}"):
                opened = st.session_state.get("view_target") == name
                st.session_state["view_target"] = None if opened else name
                st.session_state.pop("del_target", None)
                st.rerun()
            if c6.button("删除", key=f"del_{name}"):
                st.session_state["del_target"] = name
                st.session_state.pop("view_target", None)
                st.rerun()

            # 二次确认：删除不可撤销，必须挡住误点
            if st.session_state.get("del_target") == name:
                st.warning(
                    f"确定删除《{name}》？将清除 {info['chunks']} 个片段、"
                    f"目录里的条目和上传的原始文件，**不可撤销**。"
                )
                ok_col, cancel_col, _ = st.columns([1, 1, 4])
                if ok_col.button("确认删除", key=f"ok_{name}", type="primary"):
                    result = delete_note(name)
                    st.session_state.pop("del_target", None)
                    st.session_state["manage_flash"] = (
                        f"已删除《{name}》：库里清除 {result['chunks']} 个片段，"
                        f"目录{'已清除' if result['catalog'] else '无对应条目'}，"
                        f"原始文件{'已清除' if result['file'] else '不存在'}。"
                    )
                    st.rerun()
                if cancel_col.button("取消", key=f"cancel_{name}"):
                    st.session_state.pop("del_target", None)
                    st.rerun()

            # 展开这篇笔记被切成的每一块，用来核对切分是否合理
            if st.session_state.get("view_target") == name:
                chunks = vs.get_file_chunks(name)
                with st.container(border=True):
                    st.caption(
                        f"共 {len(chunks)} 块，"
                        f"块长 {min((len(c['content']) for c in chunks), default=0)}~"
                        f"{max((len(c['content']) for c in chunks), default=0)} 字"
                    )
                    for i, row in enumerate(chunks, 1):
                        text = row["content"]
                        st.caption(f"第 {i} 块 · {len(text)} 字")
                        st.text(text[:300] + ("…" if len(text) > 300 else ""))