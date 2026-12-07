# -*- coding: utf-8 -*-
"""
================================================================
routes_memory.py —— 长期记忆 store 管理接口（按用户可视化）
================================================================
【笔记对应】(重点)基于 PostgresStore 的长期记忆：
  - store 是跨会话的长期记忆（PostgresStore），结构：namespace → key → value；
  - 本项目偏好统一写进 namespace = ("users", user_id, "preferences")，
    因此库表 store 里的 prefix 形如 users.<user_id>.preferences。

设计（页面"可视化 store 长期记忆"的配套接口）：
  GET    /kb-api/memory/preferences          列出所有用户已保存的偏好（可按 ?user_id= 过滤）
  POST   /kb-api/memory/preferences          手动写入/更新一条偏好（便于页面直观演示）
  DELETE /kb-api/memory/preferences          删除某用户某条偏好

这些偏好既可以由【AI 自动】在对话里调用 save_user_preference 写入，
也可以由页面这里【手动】维护；监控台据此展示"这个用户被记住了什么"。
================================================================
"""
from __future__ import annotations

import json
import logging

import psycopg
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app import config

logger = logging.getLogger("rag_agent")

router = APIRouter(prefix="/kb-api", tags=["memory"])


def _pref_prefix(user_id: str) -> str:
    """偏好 namespace 对应的库表 prefix：users.<user_id>.preferences"""
    return f"users.{user_id}.preferences"


def _user_from_prefix(prefix: str) -> str:
    """由 prefix 反解出 user_id：users.<id>.preferences -> <id>；解析失败原样返回"""
    if prefix.startswith("users.") and prefix.endswith(".preferences"):
        return prefix[len("users."): -len(".preferences")]
    return prefix


def _display_value(raw) -> str:
    """偏好 value 的展示文本：save_user_preference 存的是 {"value": 内容}，取内层；否则 JSON 序列化"""
    if isinstance(raw, dict):
        if "value" in raw and len(raw) == 1:
            return str(raw["value"])
        return json.dumps(raw, ensure_ascii=False)
    return str(raw)


class PrefWrite(BaseModel):
    """手动写入一条偏好（监控台"手动新增"用）。"""
    user_id: str = Field(..., min_length=1, max_length=64, description="用户标识（thread/输入框的 id）")
    key: str = Field(..., min_length=1, max_length=64, description="偏好键名，如 college / major / nickname")
    value: str = Field(..., max_length=2000, description="偏好内容")


class PrefDelete(BaseModel):
    """删除一条偏好。"""
    user_id: str = Field(..., min_length=1, max_length=64)
    key: str = Field(..., min_length=1, max_length=64)


def _conn():
    return psycopg.connect(config.DB_URL, connect_timeout=5)


def _purge_user_stat(user_id: str) -> None:
    """清某用户的接口缓存统计事件（命中/未命中 ZSET，按 member 的 user 前缀）。"""
    try:
        import redis as _redis
        r = _redis.Redis(
            host=config.REDIS_HOST, port=config.REDIS_PORT,
            password=config.REDIS_PASSWORD, db=config.REDIS_DB,
            decode_responses=True, socket_connect_timeout=5,
        )
        for tag in ("hit", "miss"):
            key = config.REDIS_STAT_PREFIX + "evt:" + tag
            cursor = 0
            while True:
                cursor, members = r.zscan(key, cursor=cursor, match=user_id + "|*", count=200)
                if members:
                    r.zrem(key, *[m[0] for m in members])
                if cursor == 0:
                    break
    except Exception as e:  # noqa: BLE001
        logger.warning(f"[memory] 清用户 {user_id} 统计事件失败: {e}")


def _clear_user_cache(user_id: str) -> int:
    """偏好变动后清该用户的接口缓存（PG cache_entries + Redis 精确 key）。

    【为什么】每轮回答会把该用户偏好注入提示词；偏好若被改，旧缓存是旧画像生成的，
    必须清掉，否则"改了记忆还命中旧答案"。
    """
    cleared = 0
    try:
        conn = _conn()
        cur = conn.cursor()
        cur.execute("SELECT cache_key FROM cache_entries WHERE user_id = %s", (user_id,))
        keys = [r[0] for r in cur.fetchall()]
        cur.execute("DELETE FROM cache_entries WHERE user_id = %s", (user_id,))
        cleared += cur.rowcount
        conn.commit()
        cur.close()
        conn.close()
        if keys:
            try:
                import redis as _redis
                r = _redis.Redis(
                    host=config.REDIS_HOST, port=config.REDIS_PORT,
                    password=config.REDIS_PASSWORD, db=config.REDIS_DB,
                    decode_responses=True, socket_connect_timeout=5,
                )
                cleared += r.delete(*[config.REDIS_CACHE_PREFIX + k for k in keys])
            except Exception as _e:  # noqa: BLE001
                logger.warning("[memory] 清用户 Redis 缓存失败: %s", _e)
        if cleared:
            logger.info("[memory] 用户 %s 偏好变更 → 清接口缓存 %s 条", user_id, cleared)
        return cleared
    except Exception as e:  # noqa: BLE001
        logger.warning(f"[memory] 清用户缓存失败: {e}")
        return 0


@router.get("/memory/users")
def list_users() -> dict:
    """返回"已存在的用户"列表（供监控台「长期记忆」手动设置下拉使用）。

    【为什么不能手填 user】演示环境没有登录，为避免"凭空造一个用户"去存偏好，
    这里只列【真实出现过】的身份：在 session_index 有会话(聊过/新建过) 或 已在 store
    users.* 里存过偏好的用户。手动设置长期记忆只能从这些人里选。
    """
    users: set[str] = set()
    conn = _conn()
    try:
        cur = conn.cursor()
        cur.execute("SELECT DISTINCT user_id FROM session_index")
        users.update(r[0] for r in cur.fetchall() if r[0])
        # 兼容：某些用户可能只有偏好、还没被迁移/登记会话（理论上少），也纳入
        cur.execute("SELECT DISTINCT prefix FROM store WHERE prefix LIKE 'users.%'")
        for (prefix,) in cur.fetchall():
            u = _user_from_prefix(prefix)
            if u:
                users.add(u)
        cur.close()
    except Exception as e:  # noqa: BLE001
        logger.exception("[memory] 读取用户列表失败")
        raise HTTPException(status_code=500, detail=f"读取用户列表失败: {e}") from e
    finally:
        conn.close()
    return {"ok": True, "users": sorted(users)}


@router.get("/memory/preferences")
def list_preferences(user_id: str | None = None) -> dict:
    """列出长期记忆 store 里保存的用户偏好（PostgresStore，按 user_id 隔离）。

    可选 ?user_id=xxx 只看某用户；不带则返回所有用户（演示多用户更直观）。
    """
    conn = _conn()
    try:
        cur = conn.cursor()
        if user_id:
            cur.execute(
                "SELECT prefix, key, value, updated_at FROM store WHERE prefix = %s "
                "ORDER BY updated_at DESC",
                (_pref_prefix(user_id),),
            )
        else:
            cur.execute(
                "SELECT prefix, key, value, updated_at FROM store "
                "WHERE prefix LIKE 'users.%' ORDER BY updated_at DESC"
            )
        items = []
        for prefix, key, value, updated_at in cur.fetchall():
            items.append({
                "user_id": _user_from_prefix(prefix),
                "key": key,
                "value": _display_value(value),
                "updated_at": updated_at.strftime("%Y-%m-%d %H:%M:%S") if updated_at else "",
            })
        cur.close()
        return {"ok": True, "total": len(items), "items": items}
    except Exception as e:  # noqa: BLE001
        logger.exception("[memory] 读取偏好失败")
        raise HTTPException(status_code=500, detail=f"读取偏好失败: {e}") from e
    finally:
        conn.close()


@router.post("/memory/preferences")
def upsert_preference(payload: PrefWrite) -> dict:
    """手动写入/更新一条长期偏好（等价于 Agent 调 save_user_preference 的效果）。

    便于在页面上直观演示：填 user_id + key + value 保存后，下次 AI 个性化问答能看到。
    """
    try:
        # value 按项目约定存 {"value": 内容}，读取端用 inner 值展示
        value_json = json.dumps({"value": payload.value}, ensure_ascii=False)
        conn = _conn()
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO store (prefix, key, value, created_at, updated_at)
            VALUES (%s, %s, %s::jsonb, now(), now())
            ON CONFLICT (prefix, key) DO UPDATE
                SET value = EXCLUDED.value, updated_at = now()
            """,
            (_pref_prefix(payload.user_id), payload.key, value_json),
        )
        conn.commit()
        cur.close()
        conn.close()
        logger.info("[memory] 手动保存偏好: %s.%s = %s", payload.user_id, payload.key, payload.value)
        return {"ok": True, "user_id": payload.user_id, "key": payload.key}
    except Exception as e:  # noqa: BLE001
        logger.exception("[memory] 写入偏好失败")
        raise HTTPException(status_code=500, detail=f"写入偏好失败: {e}") from e


@router.delete("/memory/preferences")
def delete_preference(payload: PrefDelete) -> dict:
    """删除某用户的某条长期偏好（监控台逐条删除）。"""
    try:
        conn = _conn()
        cur = conn.cursor()
        cur.execute(
            "DELETE FROM store WHERE prefix = %s AND key = %s",
            (_pref_prefix(payload.user_id), payload.key),
        )
        deleted = cur.rowcount
        conn.commit()
        cur.close()
        conn.close()
        return {"ok": True, "deleted": deleted}
    except Exception as e:  # noqa: BLE001
        logger.exception("[memory] 删除偏好失败")
        raise HTTPException(status_code=500, detail=f"删除偏好失败: {e}") from e


@router.delete("/memory/users/{user_id}")
def delete_user(user_id: str) -> dict:
    """级联删除一个"身份(用户)"的全部数据（删除权语义）。

    与"删除单条会话"（只清短期历史、保留长期偏好）不同：
    身份都没了，就要把他的一切清干净——
      1) 长期偏好 store（users.<uid>.preferences 前缀所有 key）
      2) 名下所有会话的短期历史（chat_messages + checkpoint 三表）
      3) 会话归属登记 session_index
      4) 【2026-09-07】该用户的接口缓存（PG cache_entries + Redis 精确 key）——
         否则"删了用户，监控台还挂着 TA 的旧答案/命中"（删除权：数据应连缓存一起抹掉）。
    幂等：删除不存在的用户不报错；二次确认由前端负责。
    """
    try:
        conn = _conn()
        cur = conn.cursor()
        # 收集该用户名下线程：优先 session_index，兼容只有 chat_messages.user_id 的零散记录
        threads: set[str] = set()
        cur.execute("SELECT thread_id FROM session_index WHERE user_id = %s", (user_id,))
        threads.update(r[0] for r in cur.fetchall() if r[0])
        cur.execute("SELECT DISTINCT thread_id FROM chat_messages WHERE user_id = %s", (user_id,))
        threads.update(r[0] for r in cur.fetchall() if r[0])

        # 0) 先取该用户的接口缓存 key（PG 里的 cache_key 与 Redis 精确 key 同源），用于删 Redis
        cur.execute("SELECT cache_key FROM cache_entries WHERE user_id = %s", (user_id,))
        cache_keys = [r[0] for r in cur.fetchall()]

        # 1) 长期偏好 store
        cur.execute("DELETE FROM store WHERE prefix LIKE %s", (_pref_prefix(user_id) + "%",))
        store_del = cur.rowcount
        # 2) 名下会话的短期历史
        cm_del = 0
        if threads:
            tl = list(threads)
            cur.execute("DELETE FROM chat_messages WHERE thread_id = ANY(%s)", (tl,))
            cm_del += cur.rowcount
            for tbl in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                cur.execute(f"DELETE FROM {tbl} WHERE thread_id = ANY(%s)", (tl,))
        # 冗余保险：直接按 user_id 清 chat_messages
        cur.execute("DELETE FROM chat_messages WHERE user_id = %s", (user_id,))
        cm_del += cur.rowcount
        # 3) 会话归属登记
        cur.execute("DELETE FROM session_index WHERE user_id = %s", (user_id,))
        s_del = cur.rowcount
        # 4) 该用户的接口缓存（PG 语义本体）
        cur.execute("DELETE FROM cache_entries WHERE user_id = %s", (user_id,))
        cache_del = cur.rowcount

        conn.commit()
        cur.close()
        conn.close()
        # 4b) 同步清 Redis 精确 key（失败不阻断，仅告警）
        redis_del = 0
        if cache_keys:
            try:
                import redis as _redis
                from app import config as app_config
                r = _redis.Redis(
                    host=app_config.REDIS_HOST, port=app_config.REDIS_PORT,
                    password=app_config.REDIS_PASSWORD, db=app_config.REDIS_DB,
                    decode_responses=True, socket_connect_timeout=5,
                )
                full = [app_config.REDIS_CACHE_PREFIX + k for k in cache_keys]
                if full:
                    redis_del = r.delete(*full)
            except Exception as _e:  # noqa: BLE001
                logger.warning("[memory] 删除用户 Redis 缓存失败: %s", _e)
        _purge_user_stat(user_id)  # 命中/未命中统计也随用户清（口径跟着用户走）
        logger.info(
            "[memory] 级联删除用户 %s：store=%s chat_messages=%s cache_entries=%s redis=%s session_index=%s threads=%s",
            user_id, store_del, cm_del, cache_del, redis_del, s_del, len(threads),
        )
        return {"ok": True, "deleted": {"store": store_del, "chat_messages": cm_del, "session_index": s_del, "threads": len(threads)}}
    except Exception as e:  # noqa: BLE001
        logger.exception("[memory] 删除用户失败")
        raise HTTPException(status_code=500, detail=f"删除用户失败: {e}") from e
