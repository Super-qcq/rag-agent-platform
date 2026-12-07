# -*- coding: utf-8 -*-
"""
================================================================
routes_docs.py —— 知识库管理接口
================================================================
【FastAPI 技术点】
  - APIRouter + @router.get/post/delete 路径操作
  - 文件上传（UploadFile / File）
  - 路径/查询参数（Path / Query）
  - response_model 响应契约 + HTTPException 业务错误
================================================================
接口设计：
  GET    /kb-api/documents            知识库文件列表（含是否已索引）
  POST   /kb-api/documents/index      把 data/knowledge 下所有文件建索引
  POST   /kb-api/documents/upload     上传新文件并建索引（multipart）
  DELETE /kb-api/documents/{name}     删除知识库文件（含其索引数据）
  POST   /kb-api/retrieve             检索测试（返回命中 + 分数，供前端调参）
================================================================
"""
from __future__ import annotations

import logging
import os
import time

from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile

from app import config
from app.core.session import tracker
from app.schemas import IndexResult, KnowledgeFile
from app.state import app_state

logger = logging.getLogger("rag_agent")

router = APIRouter(prefix="/kb-api", tags=["documents"])

# 允许上传的扩展名白名单
ALLOWED_EXT = {
    ".txt", ".md", ".markdown", ".pdf", ".csv",
    ".json", ".jsonl", ".html", ".htm", ".docx", ".doc",
}


# =================================================================
# 1. 知识库文件列表（目录中文件 + 是否已入库）
# =================================================================
@router.get("/documents", response_model=list[KnowledgeFile])
def list_documents() -> list[KnowledgeFile]:
    state = app_state
    engine = state.engine
    assert engine is not None, "应用未初始化"
    indexed_sources = set(engine.stats().get("sources", []))
    files = []
    for name in sorted(os.listdir(config.KNOWLEDGE_DIR)):
        path = os.path.join(config.KNOWLEDGE_DIR, name)
        if os.path.isfile(path):
            files.append(
                KnowledgeFile(
                    name=name,
                    size=os.path.getsize(path),
                    indexed=name in indexed_sources,
                )
            )
    return files


# =================================================================
# 2. 全量建索引（data/knowledge 目录下所有文件）
# =================================================================
# 全局索引状态（异步任务用）
_index_status = {"running": False, "progress": 0, "result": None}

def _do_index_all():
    """后台执行全量索引（不阻塞 HTTP 响应，切页面不中断）。"""
    global _index_status
    _index_status["running"] = True
    _index_status["progress"] = 0
    try:
        state = app_state
        engine = state.engine
        assert engine is not None, "应用未初始化"
        config.ensure_dirs()
        paths = [
            os.path.join(config.KNOWLEDGE_DIR, n)
            for n in os.listdir(config.KNOWLEDGE_DIR)
            if os.path.isfile(os.path.join(config.KNOWLEDGE_DIR, n))
            and os.path.splitext(n)[1].lower() in ALLOWED_EXT
        ]
        res = engine.index_files(paths)
        # 全量后重建全量 stats 缓存，避免"只显示最后处理的文件已索引"
        try:
            engine.refresh_stats_now()
        except Exception as e:  # noqa: BLE001
            logger.warning("全量索引后刷新统计失败: %s", e)
        tracker.record(
            {"user_id": "system", "question": "[批量建索引]", "mode": "index",
             "hit_count": res["inserted"], "elapsed_ms": 0, "ok": not res["failed"]}
        )
        _index_status["result"] = IndexResult(
            indexed_files=[os.path.basename(p) for p in paths if os.path.basename(p) not in [f.split("(")[0] for f in res["failed"]]],
            inserted_chunks=res["inserted"],
            failed=res["failed"],
        )
        _index_status["progress"] = 100
    except Exception as e:
        _index_status["result"] = IndexResult(indexed_files=[], inserted_chunks=0, failed=[str(e)])
    finally:
        _index_status["running"] = False

@router.post("/documents/index")
def index_all(background_tasks: BackgroundTasks) -> dict:
    """【异步】把知识库目录下的全部文件批量向量化写入 Milvus。
    立即返回任务状态，后台执行，切页面不中断。"""
    if _index_status["running"]:
        return {"status": "already_running", "message": "索引正在进行中"}
    background_tasks.add_task(_do_index_all)
    return {"status": "started", "message": "全量索引已开始，后台执行中"}

@router.get("/documents/index/status")
def index_status() -> dict:
    """查询全量索引任务状态。"""
    return _index_status


# =================================================================
# 3. 上传新文件并建索引
# =================================================================
@router.post("/documents/upload", response_model=IndexResult)
def upload_document(file: UploadFile = File(...)) -> IndexResult:
    """接收前端上传的知识库文件，保存到 data/knowledge 并立即向量化入库。
    【FastAPI】UploadFile/File：multipart 文件上传；HTTPException 返回业务错误（400/404）。"""
    state = app_state
    engine = state.engine
    assert engine is not None, "应用未初始化"
    config.ensure_dirs()

    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(status_code=400, detail=f"不支持的文件类型 {ext}")
    if not file.filename:
        raise HTTPException(status_code=400, detail="文件名不能为空")

    # 安全：仅取文件名（防路径穿越）
    safe_name = os.path.basename(file.filename)
    dest = os.path.join(config.KNOWLEDGE_DIR, safe_name)
    with open(dest, "wb") as f:
        f.write(file.file.read())

    res = engine.index_files([dest])
    # 【数据一致性】index_files 会把 stats 缓存更新成"仅本次上传的这个文件"；
    # 必须同步重查一次 Milvus 重建全量缓存，否则列表里其它已入库文件会误显"未索引"。
    engine.refresh_stats_now()
    return IndexResult(
        indexed_files=[safe_name] if not res["failed"] else [],
        inserted_chunks=res["inserted"],
        failed=res["failed"],
    )


# =================================================================
# 3.5 单文件重建索引（企业级：目录中已有文件单独重索引）
#    场景：某个文件漏索引 / 本地内容更新后想单独刷新，无需对全部文件重建。
#    复用 engine.index_files 的"按 source 先删后插"幂等逻辑，重复执行无脏数据。
# =================================================================
@router.post("/documents/{name}/reindex", response_model=IndexResult)
def reindex_document(name: str) -> IndexResult:
    """重建指定文件的索引：删除旧向量 → 重新 加载/切割/向量化 → 写入 Milvus。

    只处理 data/knowledge 下的这一个文件，其余已入库文件完全不受影响。

    【为什么需要单文件重建索引】
      全量建索引成本高（所有文件重新嵌入），而日常高频场景是：
        1. 某个文件当时加载/解析失败漏了索引；
        2. 本地源文件被修改，想单独刷新它对应的向量。
      提供按文件名重索引后，这类修补不必再付出全量索引的代价。

    【幂等与安全】
      - engine.index_files 内部先 delete(source=该文件) 再 upsert，重复执行不会产生重复向量；
      - 路径安全：仅取 basename（防路径穿越），与上传/删除接口同一套做法；
      - 与全量索引任务互斥（409），避免两个任务并发写同一 source 造成数据竞争。
    """
    state = app_state
    engine = state.engine
    assert engine is not None, "应用未初始化"

    # 路径安全：仅取文件名（防路径穿越），只允许处理 knowledge 目录里的文件
    safe_name = os.path.basename(name)
    path = os.path.join(config.KNOWLEDGE_DIR, safe_name)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="文件不存在")
    ext = os.path.splitext(safe_name)[1].lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(status_code=400, detail=f"不支持的文件类型 {ext}")
    # 全量索引进行中时拒绝，避免两个任务交叉写同一 source
    if _index_status["running"]:
        raise HTTPException(status_code=409, detail="全量索引正在进行中，请稍后再试")

    # 同步执行（单文件块数有限，嵌入耗时可接受；由前端按钮 loading 反馈）
    res = engine.index_files([path])

    # 【数据一致性】index_files 会把 stats 缓存更新成"仅本次文件"；
    # 这里同步重查一次 Milvus 重建全量缓存，避免知识库列表里其它已入库文件误显"未索引"。
    engine.refresh_stats_now()

    tracker.record(
        {"user_id": "system", "question": f"[重建索引] {safe_name}", "mode": "index",
         "hit_count": res["inserted"], "elapsed_ms": 0, "ok": not res["failed"]}
    )
    return IndexResult(
        indexed_files=[safe_name] if not res["failed"] else [],
        inserted_chunks=res["inserted"],
        failed=res["failed"],
    )


# =================================================================
# 4. 删除知识库文件（软删除：Milvus 删索引 + 本地移入回收站）
# =================================================================
@router.delete("/documents/{name}")
def delete_document(name: str) -> dict:
    """删除知识库文件。

    【软删除设计】（用户需求：本地源文件应保留，只删数据库索引）
      1. 从 Milvus 删除该 source 的所有向量（filter 元数据删除）；
      2. 本地文件不真正删除，而是移入 data/trash 回收站（随时可恢复）；
      3. 回收站不参与全量建索引，因此删除真实生效、不会被"全量建索引"复活。
    """
    state = app_state
    engine = state.engine
    assert engine is not None, "应用未初始化"

    safe_name = os.path.basename(name)
    path = os.path.join(config.KNOWLEDGE_DIR, safe_name)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="文件不存在")

    # 1. 从 Milvus 删除该 source 的所有向量（filter 元数据删除）
    try:
        expr = f'source == "{safe_name.replace(chr(34), "")}"'
        engine.client.delete(collection_name=engine.collection_name, filter=expr)
        engine.client.flush(collection_name=engine.collection_name)
    except Exception as e:  # noqa: BLE001
        logger.warning("Milvus 删除失败: %s", e)

    # 2. 本地文件移入回收站（软删除，不物理销毁）
    config.ensure_dirs()
    trash_path = os.path.join(config.TRASH_DIR, safe_name)
    if os.path.exists(trash_path):
        # 回收站已有同名文件：追加时间戳避免覆盖
        base, ext = os.path.splitext(safe_name)
        trash_path = os.path.join(
            config.TRASH_DIR, f"{base}_{time.strftime('%Y%m%d%H%M%S')}{ext}"
        )
    os.replace(path, trash_path)
    # 删除后重建 stats 缓存（该 source 已不在 Milvus），避免残留"已入库"的旧统计
    try:
        engine.refresh_stats_now()
    except Exception as e:  # noqa: BLE001
        logger.warning("删除后刷新统计失败: %s", e)
    return {"deleted": safe_name, "moved_to_trash": os.path.basename(trash_path)}


# =================================================================
# 5. 检索测试接口（前端调参与展示）
# =================================================================
@router.post("/retrieve")
def retrieve_test(payload: dict) -> dict:
    """给定问题，返回检索命中片段及其相似度分数（用于调阈值/观察分布）。
    【FastAPI】请求体直接注入为 dict（非 Pydantic 模型的轻量写法）。"""
    state = app_state
    engine = state.engine
    assert engine is not None, "应用未初始化"
    query = str(payload.get("query", ""))
    top_k = int(payload.get("top_k", 4))
    threshold = payload.get("score_threshold", config.SCORE_THRESHOLD)
    if not query:
        raise HTTPException(status_code=400, detail="query 不能为空")
    hits = engine.search(query=query, top_k=top_k, score_threshold=None)  # 不过滤，观察原始分
    # 标注是否通过阈值
    for h in hits:
        h["pass_threshold"] = h["score"] >= float(threshold)
    return {"hits": hits, "threshold": float(threshold)}
