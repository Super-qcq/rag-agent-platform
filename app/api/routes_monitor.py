# -*- coding: utf-8 -*-
"""
================================================================
routes_monitor.py —— 监控台接口
================================================================
【FastAPI 技术点】APIRouter + @router.get 路径操作 + response_model 响应契约；
数据来源：内存环形日志（审计中间件）+ 内存会话追踪器（重启清零，非持久化）。
================================================================
  GET /kb-api/monitor/overview   总览：知识库统计 + 会话统计 + 审计调用链 + 配置
================================================================
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app import config
from app.core.session import tracker
from app.schemas import MonitorOverview
from app.state import app_state
from app.core.middleware.cache import semantic_threshold_effective, set_semantic_threshold

router = APIRouter(prefix="/kb-api", tags=["monitor"])


@router.get("/monitor/overview", response_model=MonitorOverview)
def overview(user_id: str | None = None) -> MonitorOverview:
    """汇总监控数据：向量库状态、会话统计、最近审计调用链、运行配置。

    user_id：可选。给定时"响应缓存/命中统计"只统计该用户（缓存跟着用户走）。
    """
    state = app_state
    engine = state.engine
    assert engine is not None, "应用未初始化"

    kb = engine.stats()

    # 从自定义审计中间件实例中读取环形日志（由 build_agents 显式返回，
    # 编译后的 agent 不再暴露 .middleware，直接走 AppState 持有的实例）
    audit_logs = []
    if state.audit_middleware is not None:
        audit_logs = state.audit_middleware.snapshot()

    # 读取缓存中间件统计（监控台展示缓存命中情况）；可只统计某用户
    cache_stats = {}
    if state.cache_middleware is not None:
        cache_stats = state.cache_middleware.stats(user_id=user_id)

    return MonitorOverview(
        collection=kb["collection"],
        chunk_count=kb["chunk_count"],
        sources=kb["sources"],
        session_stats=tracker.stats(),
        audit_logs=audit_logs[:50],
        cache_stats=cache_stats,
        config={
            "chat_model": config.CHAT_MODEL,
            "chat_provider": config.CHAT_MODEL_PROVIDER,
            "embed_model": config.EMBED_MODEL,
            "embed_dim": config.EMBED_DIM,
            "milvus_uri": config.MILVUS_URI,
            "milvus_collection": config.MILVUS_COLLECTION_DEFAULT,
            "chunk_size": config.CHUNK_SIZE,
            "chunk_overlap": config.CHUNK_OVERLAP,
            "retrieve_top_k": config.RETRIEVE_TOP_K,
            "score_threshold": config.SCORE_THRESHOLD,
            "model_call_limit": config.AGENT_MODEL_CALL_LIMIT,
            "summary_trigger_tokens": config.SUMMARY_TOKEN_TRIGGER,
            "db_url": config.DB_URL.split("@")[-1],  # 脱敏展示
            # 【企业级缓存配置】Redis 缓存相关参数
            "cache_enabled": config.CACHE_ENABLED,
            "cache_ttl": f"{config.CACHE_TTL_SECONDS}s",
            "cache_max_entries": config.CACHE_MAX_ENTRIES,
            "redis_host": f"{config.REDIS_HOST}:{config.REDIS_PORT}",
            "redis_db": config.REDIS_DB,
            "semantic_threshold": str(semantic_threshold_effective()),  # 当前生效阈值（.env 默认 或 页面热调覆盖）
        },
    )


# =================================================================
# 缓存管理接口（企业级缓存管理：删除单条 / 清空全部）
# 【FastAPI 技术点】@router.delete 路径参数 + 响应字典
# =================================================================
@router.delete("/cache/{cache_key}")
def delete_cache(cache_key: str) -> dict:
    """删除单条 Redis 缓存（企业级缓存管理功能）。
    cache_key: 完整的 MD5 哈希值（不带前缀），也支持截断的 "xxxx..." 格式
    """
    state = app_state
    if state.cache_middleware is None:
        return {"ok": False, "error": "缓存中间件未初始化"}
    import redis as _redis
    from app import config as app_config
    try:
        r = _redis.Redis(
            host=app_config.REDIS_HOST,
            port=app_config.REDIS_PORT,
            password=app_config.REDIS_PASSWORD,
            db=app_config.REDIS_DB,
            decode_responses=True,
            socket_connect_timeout=5,
        )
        prefix = app_config.REDIS_CACHE_PREFIX
        # 如果传的是截断的 key（带...），用 SCAN 模糊匹配找完整 key
        if cache_key.endswith("..."):
            partial = cache_key[:-3]  # 去掉 "..."
            cursor = 0
            full_key = None
            while True:
                cursor, keys = r.scan(cursor=cursor, match=prefix + partial + "*", count=100)
                if keys:
                    full_key = keys[0]
                    break
                if cursor == 0:
                    break
            if full_key:
                r.delete(full_key)
                return {"ok": True, "deleted": 1}
            return {"ok": False, "error": "未找到匹配的缓存"}
        else:
            # 完整 key，直接删除
            result = state.cache_middleware.delete_interface_cache(cache_key)
            return {"ok": result, "deleted": 1 if result else 0}
    except Exception as e:
        return {"ok": False, "error": str(e)}


@router.delete("/cache")
def clear_cache(user_id: str | None = None) -> dict:
    """清空接口缓存。

    user_id 为空 → 清【全部】用户的缓存（企业级全局清空，二次确认由前端处理）；
    user_id 给定 → 只清【该用户】的缓存（PG 语义 + Redis 精确 + 其命中/未命中统计）。
    """
    if user_id:
        try:
            cleared = _clear_user_interface_cache(user_id)
            return {"ok": True, "deleted": cleared}
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": str(e)}

    state = app_state
    if state.cache_middleware is None:
        return {"ok": False, "error": "缓存中间件未初始化"}
    deleted = state.cache_middleware.clear_interface_cache()
    return {"ok": True, "deleted": deleted}


def _clear_user_interface_cache(user_id: str) -> int:
    """清某用户的接口缓存（PG cache_entries + Redis 精确 key + 其命中/未命中统计事件）。"""
    cleared = 0
    import psycopg
    import redis as _redis
    from app import config as app_config
    # 1) PG：拿该用户所有 cache_key，并删除语义行
    conn = psycopg.connect(app_config.DB_URL, connect_timeout=5)
    cur = conn.cursor()
    cur.execute("SELECT cache_key FROM cache_entries WHERE user_id = %s", (user_id,))
    keys = [r[0] for r in cur.fetchall()]
    cur.execute("DELETE FROM cache_entries WHERE user_id = %s", (user_id,))
    cleared += cur.rowcount
    conn.commit()
    cur.close()
    conn.close()
    # 2) Redis：删精确 key
    r = _redis.Redis(
        host=app_config.REDIS_HOST, port=app_config.REDIS_PORT,
        password=app_config.REDIS_PASSWORD, db=app_config.REDIS_DB,
        decode_responses=True, socket_connect_timeout=5,
    )
    if keys:
        cleared += r.delete(*[app_config.REDIS_CACHE_PREFIX + k for k in keys])
    # 3) 统计事件按 user 前缀清（member = user|…）
    for tag in ("hit", "miss"):
        evt = app_config.REDIS_STAT_PREFIX + "evt:" + tag
        c = 0
        while True:
            c, mems = r.zscan(evt, cursor=c, match=user_id + "|*", count=200)
            if mems:
                r.zrem(evt, *[m[0] for m in mems])
            if c == 0:
                break
    return cleared


# =================================================================
# 语义缓存阈值热调（企业级 runtime tunable）
#   页面可动态调整"同义命中灵敏度"，立即生效；写入 Redis 覆盖 .env 默认值。
#   说明：阈值越低 → 同义问题越容易命中缓存(省钱)，但误命中风险越高；
#        阈值越高 → 越严谨，宁可重新生成也不给错答案。
# =================================================================
class ThresholdPayload(BaseModel):
    threshold: float = Field(0.85, ge=0.0, le=1.0, description="语义缓存命中阈值")


@router.post("/monitor/cache-threshold")
def update_cache_threshold(payload: ThresholdPayload) -> dict:
    """运行时调整语义缓存命中阈值（页面热调）。

    写入 Redis(rag_cache_cfg:semantic_threshold) 覆盖 .env 默认，立即对后续提问生效；
    .env(CACHE_SEMANTIC_THRESHOLD) 仍是重启后的基线默认值。
    """
    try:
        current = set_semantic_threshold(payload.threshold)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return {"ok": True, "current": current}
