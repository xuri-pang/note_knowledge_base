"""FastAPI 接入层：把 core/ 的能力暴露成 HTTP 接口。

设计原则：这一层不含任何业务逻辑，只做「收请求 → 转交 core → 回 JSON」。
所以 Streamlit（app.py）和本文件可以同时存在，共用同一套 core/。

启动：
    uvicorn api.main:app --reload --port 8000

打开：
    http://127.0.0.1:8000        简易操作页（上传 / 检索 / 问答 / 管理）
    http://127.0.0.1:8000/docs   自动生成的接口文档
"""
from __future__ import annotations

import json
import uuid
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from core.config import RETRIEVAL_THRESHOLD, RETRIEVE_K, get_logger
from core.graph_chat import ask, get_graph
from core.note_manager import delete_note, ingest_file
from core.net_guard import LLMCallError
from core.vector_service import get_vector_store

logger = get_logger("api")

app = FastAPI(
    title="私有笔记知识库 API",
    version="1.0.0",
    description="把个人笔记变成可检索、可问答的私有知识库。内核与接入层解耦，本服务只做协议转换。",
)

# 允许浏览器跨域调用（自己写前端时不用再改这里）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ALLOWED_SUFFIX = (".txt", ".md", ".pdf")


# ---------------------------------------------------------------- 数据模型
class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="用户问题")
    thread_id: Optional[str] = Field(None, description="会话 id；同一 id 的追问会带上历史")


# ---------------------------------------------------------------- 健康检查
@app.get("/health", tags=["运维"], summary="健康检查与库概况")
def health():
    """探活用。同时返回知识库规模，便于确认服务连的是哪个库。"""
    summary = get_vector_store().get_source_summary()
    return {
        "status": "ok",
        "files": len(summary),
        "chunks": sum(v["chunks"] for v in summary.values()),
        "threshold": RETRIEVAL_THRESHOLD,
        "retrieve_k": RETRIEVE_K,
    }


# ---------------------------------------------------------------- 笔记管理
@app.get("/documents", tags=["笔记"], summary="列出全部笔记")
def list_documents(keyword: str = Query("", description="按文件名模糊筛选")):
    summary = get_vector_store().get_source_summary()
    items = [
        {
            "file_name": name,
            "chunks": info["chunks"],
            "category": info["ai_category"],
            "tags": info["ai_tags"],
            "ingest_time": info["ingest_time"],
        }
        for name, info in summary.items()
        if keyword.strip().lower() in name.lower()
    ]
    items.sort(key=lambda x: x["file_name"])
    return {"total": len(items), "total_chunks": sum(i["chunks"] for i in items), "items": items}


@app.get("/documents/{file_name}", tags=["笔记"], summary="查看某篇笔记的切分结果")
def get_document(file_name: str):
    rows = get_vector_store().get_file_chunks(file_name)
    if not rows:
        raise HTTPException(status_code=404, detail=f"未找到笔记：{file_name}")
    return {
        "file_name": file_name,
        "chunks": len(rows),
        "items": [
            {
                "index": r["metadata"].get("chunk_index"),
                "length": len(r["content"]),
                "content": r["content"],
            }
            for r in rows
        ],
    }


@app.post("/documents", tags=["笔记"], summary="上传笔记（新建或覆盖更新）")
def upload_document(file: UploadFile = File(..., description=".txt / .md / .pdf")):
    """同名文件：内容没变直接返回 skipped，内容变了自动覆盖旧版本。

    注意用 def 而不是 async def：切分和打标签都是阻塞调用，
    FastAPI 会把 def 端点丢进线程池，不会卡住事件循环。
    """
    if not file.filename or not file.filename.lower().endswith(ALLOWED_SUFFIX):
        raise HTTPException(status_code=400, detail="仅支持 .txt / .md / .pdf 文件")

    raw = file.file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="文件内容为空")

    try:
        action, info = ingest_file(file.filename, raw)
    except LLMCallError as e:
        raise HTTPException(status_code=502, detail=f"模型调用失败：{e}")
    except Exception as e:
        logger.exception("上传失败：%s", file.filename)
        raise HTTPException(status_code=500, detail=str(e))

    chunk_count = get_vector_store().get_source_summary().get(file.filename, {}).get("chunks", 0)
    return {
        "action": action,          # created / updated
        "file_name": file.filename,
        "chunks": chunk_count,
        "category": info["category"],
        "tags": info["tags"],
    }


@app.delete("/documents/{file_name}", tags=["笔记"], summary="删除笔记（库 + 目录 + 原始文件）")
def remove_document(file_name: str):
    result = delete_note(file_name)
    if result["chunks"] == 0 and not result["catalog"] and not result["file"]:
        raise HTTPException(status_code=404, detail=f"未找到笔记：{file_name}")
    return {"file_name": file_name, **result}


# ---------------------------------------------------------------- 检索（不调大模型）
@app.get("/search", tags=["检索"], summary="向量检索，直接返回片段")
def search(
    q: str = Query(..., min_length=1, description="查询词"),
    k: int = Query(RETRIEVE_K, ge=1, le=20),
    category: Optional[str] = Query(None, description="按 AI 标注分类筛选"),
):
    results = get_vector_store().search_with_score(q, k=k, category=category)
    hits = []
    for doc, distance in results:
        meta = doc.metadata or {}
        hits.append({
            "file_name": meta.get("origin_file") or meta.get("file_name", "未知文件"),
            "category": meta.get("ai_category", ""),
            "distance": round(float(distance), 4),
            "relevance": round(max(0.0, 1 - float(distance)), 4),
            "content": doc.page_content,
        })
    best = min((h["distance"] for h in hits), default=None)
    return {
        "query": q,
        "count": len(hits),
        "best_distance": best,
        "confident": best is not None and best <= RETRIEVAL_THRESHOLD,
        "hits": hits,
    }


# ---------------------------------------------------------------- 问答
@app.post("/chat", tags=["问答"], summary="RAG 问答（一次性返回）")
def chat(req: ChatRequest):
    """跑完整的 LangGraph：改写 → 检索 → 评分 →（生成 / 重试 / 拒答）。"""
    thread_id = req.thread_id or str(uuid.uuid4())
    try:
        result = ask(req.question, thread_id=thread_id)
    except LLMCallError as e:
        raise HTTPException(status_code=502, detail=f"模型调用失败：{e}")
    except Exception as e:
        logger.exception("问答失败")
        raise HTTPException(status_code=500, detail=str(e))
    return {"thread_id": thread_id, **result}


@app.post("/chat/stream", tags=["问答"], summary="RAG 问答（SSE 流式）")
async def chat_stream(req: ChatRequest):
    """按 token 推送。图内生成节点用 get_stream_writer 推 custom 事件，
    这里只负责转发，不重复实现生成逻辑。

    事件格式（每行一个 SSE data）：
        {"type": "start", "thread_id": "..."}                 开始，回传会话 id
        {"type": "token", "text": "..."}                      逐字
        {"type": "end",   "sources": [...], "refused": bool}  正文结束
        {"type": "error", "detail": "..."}                    出错
    """
    thread_id = req.thread_id or str(uuid.uuid4())
    graph = get_graph()

    async def event_gen():
        try:
            yield f"data: {json.dumps({'type': 'start', 'thread_id': thread_id}, ensure_ascii=False)}\n\n"

            async for chunk in graph.astream(
                {"question": req.question, "history_text": "", "retry": 0, "stream": True},
                config={"configurable": {"thread_id": thread_id}},
                stream_mode="custom",
            ):
                if isinstance(chunk, dict) and chunk.get("type") in ("token", "end"):
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

        except LLMCallError as e:
            yield f"data: {json.dumps({'type': 'error', 'detail': f'模型调用失败：{e}'}, ensure_ascii=False)}\n\n"
        except Exception as e:
            logger.exception("流式问答失败")
            yield f"data: {json.dumps({'type': 'error', 'detail': str(e)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------- 简易操作页
PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>私有笔记知识库</title>
<style>
  :root{--fg:#1f2328;--mut:#656d76;--line:#d0d7de;--bg:#f6f8fa;--pri:#0969da}
  *{box-sizing:border-box}
  body{margin:0;font:15px/1.6 -apple-system,"Segoe UI",system-ui,sans-serif;color:var(--fg)}
  header{padding:16px 24px;border-bottom:1px solid var(--line);display:flex;gap:12px;align-items:baseline}
  h1{font-size:17px;margin:0}
  .sub{color:var(--mut);font-size:13px}
  main{max-width:900px;margin:0 auto;padding:20px 24px 60px}
  section{border:1px solid var(--line);border-radius:8px;padding:14px 16px;margin-bottom:16px}
  h2{font-size:14px;margin:0 0 12px;color:var(--mut);letter-spacing:.04em;text-transform:uppercase}
  input[type=text],textarea{width:100%;padding:8px 10px;border:1px solid var(--line);border-radius:6px;font:inherit;background:#fff}
  textarea{resize:vertical;min-height:60px}
  button{padding:7px 14px;border:1px solid var(--line);border-radius:6px;background:#fff;font:inherit;cursor:pointer}
  button:hover{background:var(--bg)}
  button.pri{background:var(--pri);border-color:var(--pri);color:#fff}
  .row{display:flex;gap:8px;align-items:center;margin-top:8px;flex-wrap:wrap}
  .item{border-top:1px solid var(--line);padding:10px 0}
  .item:first-child{border-top:0;padding-top:0}
  .meta{color:var(--mut);font-size:12px;margin-bottom:4px}
  .body{white-space:pre-wrap;font-size:14px}
  .ans{white-space:pre-wrap;background:var(--bg);padding:12px;border-radius:6px;margin-top:10px;min-height:20px}
  .src{color:var(--mut);font-size:12px;margin-top:8px}
  .err{color:#cf222e}
  .doc{display:flex;justify-content:space-between;align-items:center;padding:8px 0;border-top:1px solid var(--line)}
  .doc:first-child{border-top:0}
  .doc small{color:var(--mut)}
  code{background:var(--bg);padding:1px 5px;border-radius:4px;font-size:12px}
</style></head><body>
<header><h1>私有笔记知识库</h1>
<span class="sub">/docs 看接口文档 · FastAPI + LangGraph + Chroma</span></header>
<main>

<section><h2>① 上传笔记</h2>
  <input type="file" id="f" multiple accept=".txt,.md,.pdf">
  <div class="row"><button class="pri" onclick="upload()">上传入库</button>
  <span id="upMsg" class="sub"></span></div>
</section>

<section><h2>② 检索片段</h2>
  <div class="row" style="margin-top:0">
    <input type="text" id="q" placeholder="输入关键词，例如 虚拟环境" style="flex:1">
    <button onclick="search()">检索</button>
  </div>
  <div id="hits"></div>
</section>

<section><h2>③ 问答（流式）</h2>
  <textarea id="ask" placeholder="输入问题，会调用 LangGraph 改写→检索→评分→生成"></textarea>
  <div class="row"><button class="pri" onclick="chat()">提问</button>
  <label class="sub"><input type="checkbox" id="keep" checked> 沿用同一会话</label>
  <button onclick="newThread()">开新话题</button></div>
  <div id="ans" class="ans"></div>
  <div id="src" class="src"></div>
</section>

<section><h2>④ 已有笔记</h2>
  <div class="row" style="margin-top:0"><span id="stat" class="sub"></span>
  <button onclick="loadDocs()">刷新</button></div>
  <div id="docs"></div>
</section>

</main>
<script>
let thread = null;
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));

async function upload(){
  const files = $('f').files;
  if(!files.length){ $('upMsg').textContent = '先选文件'; return; }
  const out = [];
  for(const file of files){
    $('upMsg').textContent = '处理中：' + file.name;
    const fd = new FormData(); fd.append('file', file);
    try{
      const r = await fetch('/documents', {method:'POST', body:fd});
      const j = await r.json();
      out.push(r.ok ? (file.name + ' → ' + j.action + '，' + j.chunks + ' 块') : (file.name + ' → 失败：' + j.detail));
    }catch(e){ out.push(file.name + ' → 失败：' + e); }
  }
  $('upMsg').textContent = out.join('；');
  loadDocs();
}

async function search(){
  const q = $('q').value.trim(); if(!q) return;
  $('hits').innerHTML = '<p class="sub">检索中…</p>';
  const r = await fetch('/search?q=' + encodeURIComponent(q) + '&k=5');
  const j = await r.json();
  if(!j.hits.length){ $('hits').innerHTML = '<p class="sub">没有命中</p>'; return; }
  $('hits').innerHTML = j.hits.map((h,i) =>
    '<div class="item"><div class="meta">' + (i+1) + '. ' + esc(h.file_name)
    + ' ｜ ' + esc(h.category||'未分类') + ' ｜ 距离 ' + h.distance
    + ' ｜ 相关度 ' + h.relevance + '</div><div class="body">'
    + esc(h.content.slice(0,400)) + '</div></div>').join('');
}

async function chat(){
  const q = $('ask').value.trim(); if(!q) return;
  $('ans').textContent = ''; $('src').textContent = '';
  const r = await fetch('/chat/stream', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({question:q, thread_id: $('keep').checked ? thread : null})
  });
  const reader = r.body.getReader(); const dec = new TextDecoder(); let buf = '';
  while(true){
    const {value, done} = await reader.read(); if(done) break;
    buf += dec.decode(value, {stream:true});
    const parts = buf.split('\\n\\n'); buf = parts.pop();
    for(const p of parts){
      const line = p.trim(); if(!line.startsWith('data:')) continue;
      const ev = JSON.parse(line.slice(5));
      if(ev.type === 'start') thread = ev.thread_id;
      else if(ev.type === 'token') $('ans').textContent += ev.text;
      else if(ev.type === 'end') $('src').textContent = ev.sources.length ? '来源：' + ev.sources.join('、') : (ev.refused ? '笔记里没有相关内容' : '');
      else if(ev.type === 'error') $('ans').innerHTML = '<span class="err">' + esc(ev.detail) + '</span>';
    }
  }
}

function newThread(){ thread = null; $('ans').textContent = ''; $('src').textContent = ''; }

async function loadDocs(){
  const r = await fetch('/documents'); const j = await r.json();
  $('stat').textContent = j.total + ' 篇 / ' + j.total_chunks + ' 块';
  $('docs').innerHTML = j.items.map(d =>
    '<div class="doc"><span>' + esc(d.file_name) +
    ' <small>' + (d.chunks) + ' 块 · ' + esc(d.category||'未分类') + '</small></span>' +
    '<button onclick="del(\\'' + esc(d.file_name).replace(/'/g,'') + '\\')">删除</button></div>').join('') || '<p class="sub">库是空的</p>';
}

async function del(name){
  if(!confirm('确定删除《' + name + '》？不可撤销')) return;
  const r = await fetch('/documents/' + encodeURIComponent(name), {method:'DELETE'});
  if(!r.ok){ alert('删除失败'); return; }
  loadDocs();
}

loadDocs();
</script></body></html>"""


@app.get("/", response_class=HTMLResponse, tags=["运维"], summary="简易操作页")
def index():
    return PAGE


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
