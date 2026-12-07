# -*- coding: utf-8 -*-
"""
================================================================
main.py —— FastAPI 应用入口（【FastAPI 技术集中点，复习用】）
================================================================
本文件是 FastAPI 框架的核心使用示例，涉及：
  [FastAPI] FastAPI() 应用实例
  [FastAPI] lifespan 生命周期（asynccontextmanager：启动初始化/关闭清理）
  [FastAPI] CORSMiddleware 跨域中间件
  [FastAPI] include_router 注册 APIRouter 子路由
  [FastAPI] @app.exception_handler 全局异常处理器
  [FastAPI] @app.get(...) 路径操作装饰器（路由 + HTTP 方法）
  [FastAPI] uvicorn 启动入口（见 run.py）

启动流程（lifespan）：
  1. 确保业务目录存在
  2. 初始化全局状态（RAG 引擎 + 记忆 + 双 Agent）
  3. 可选：启动时自动把 data/knowledge 下的知识库文件建索引（开箱即用）
================================================================
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import config
from app.api import routes_chat, routes_docs, routes_memory, routes_monitor, routes_sessions
from app.state import app_state

# 日志配置
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("rag_agent")

AUTO_INDEX = os.getenv("AUTO_INDEX", "true").lower() in ("1", "true", "yes")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期：启动初始化 / 关闭清理。"""
    config.ensure_dirs()
    app_state.init()

    # 分层改造数据层：幂等建表/加列/回填（user/thread 分层，见 docs/记忆与会话分层设计.md）
    try:
        from app.core.db_schema import ensure_and_migrate
        ensure_and_migrate()
    except Exception as e:  # noqa: BLE001
        logger.warning("[init] 分层数据层初始化失败: %s", e)

    # 启动时物理清理已过期的语义缓存行（cache_entries 无自动过期，见 cleanup_expired_cache_entries 注释）
    try:
        from app.core.middleware.cache import cleanup_expired_cache_entries
        _cleaned = cleanup_expired_cache_entries()
        if _cleaned:
            logger.info("[init] 启动清理：删除过期语义缓存行 %s 条", _cleaned)
    except Exception as e:  # noqa: BLE001
        logger.warning("[init] 过期语义缓存清理失败: %s", e)

    # 启动时自动建索引（把知识库目录下已有文件向量化入库）
    if AUTO_INDEX:
        try:
            paths = [
                os.path.join(config.KNOWLEDGE_DIR, n)
                for n in os.listdir(config.KNOWLEDGE_DIR)
                if os.path.isfile(os.path.join(config.KNOWLEDGE_DIR, n))
            ]
            if paths:
                res = app_state.engine.index_files(paths)
                logger.info(
                    "[init] 知识库自动建索引完成：入库 %s 块，失败 %s",
                    res["inserted"],
                    res["failed"] or "无",
                )
        except Exception as e:  # noqa: BLE001
            logger.warning("[init] 自动建索引失败（可稍后手动建索引）：%s", e)

    yield
    app_state.close()


app = FastAPI(
    title=f"{config.SCHOOL_NAME}{config.APP_LABEL}平台 · RAG Agent API",
    description=f"{config.SCHOOL_NAME}{config.APP_LABEL}平台：LangChain 1.x · Milvus · PostgreSQL · 新版 Agent + 中间件",
    version="1.0.0",
    lifespan=lifespan,
)

# 跨域（本地开发直连时使用；生产建议走 webpack proxy / nginx）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
app.include_router(routes_chat.router)
app.include_router(routes_docs.router)
app.include_router(routes_memory.router)
app.include_router(routes_monitor.router)
app.include_router(routes_sessions.router)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    """全局异常兜底：任何未捕获异常都返回可读 JSON，而不是裸 500。

    日志里始终保留完整 traceback 便于排查；响应体给前端统一错误结构，
    前端可据此提示用户，而不是看到空白/浏览器默认错误页。
    """
    logger.exception("未捕获异常: %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "服务内部错误，请稍后重试", "path": request.url.path},
    )


@app.get("/kb-api/health")
def health() -> dict:
    """健康检查。"""
    return {"status": "ok", "service": "rag-agent", "collection": config.MILVUS_COLLECTION_DEFAULT}
