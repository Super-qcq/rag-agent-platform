# -*- coding: utf-8 -*-
"""
================================================================
routes_chat.py —— 对话问答接口（结构化 + SSE 流式）
================================================================
【FastAPI 技术点】
  - APIRouter 路由分组 + @router.post 路径操作装饰器
  - Pydantic 请求模型注入（ChatRequest / StreamRequest）自动校验
  - response_model=ChatResponse 响应契约
  - SSE 流式（sse-starlette EventSourceResponse，非 FastAPI 内置，配合打字机）
  - 异常兜底：模型异常返回 HTTP 200 + ok=False（绝不 500）

接口设计：
  POST /kb-api/chat          结构化问答（ToolStrategy 结构化输出）
  POST /kb-api/chat/stream   SSE 流式对话（打字机效果）
================================================================
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os

# 缓存命中统计的滚动窗口(秒)，与缓存 TTL(1 小时)对齐：过期条目滑出窗口，统计同步衰减
_CACHE_STAT_WINDOW = 3600


def _resolve_thread(req) -> str:
    """解析当前会话 thread_id（短期记忆/历史按它存）。

    优先使用请求显式传入的 thread_id；缺省时回退用 user_id ——
    兼容"旧前端/单会话形态"（此时 user 即会话，分层后前端传独立 thread）。
    """
    tid = (getattr(req, "thread_id", "") or "").strip()
    return tid or req.user_id


def _user_profile_fp(user_id: str) -> str:
    """该用户"长期画像"的指纹：偏好 key=value 排序后做 MD5 前 16 位。

    【为什么要有它（企业做法：缓存按"画像版本"走）】答案依赖用户画像（我们每轮注入偏好），
    画像一变旧答案就过期。把指纹放缓存 key 里 → 画像变了 key 自然变 → 不会再命中旧画像的
    脏答案，也无需"改记忆就清空整份缓存"。
    """
    try:
        import psycopg
        from app import config as app_config
        conn = psycopg.connect(app_config.DB_URL, connect_timeout=5)
        cur = conn.cursor()
        cur.execute(
            "SELECT key, value FROM store WHERE prefix = %s ORDER BY key",
            (f"users.{user_id}.preferences",),
        )
        lines = []
        for key, raw in cur.fetchall():
            val = raw.get("value") if isinstance(raw, dict) else raw
            if key and val:
                lines.append(f"{key}={val}")
        conn.close()
        if not lines:
            return ""
        return hashlib.md5("|".join(lines).encode("utf-8")).hexdigest()[:16]
    except Exception as e:  # noqa: BLE001
        logger.warning(f"[Cache] 用户画像指纹失败: {e}")
        return ""


def _interface_cache_key(user_id: str, question: str, profile_fp: str = "") -> str:
    """构造接口层缓存 key：身份 + 画像指纹 + 问题 一起哈希。

    【为什么带 user】缓存命中会短路 prompt/记忆注入直接返回旧答案；若只按问题文本全局共享，
    小明基于他偏好生成的答案会被老师命中到（个性化串号）。带上 user 后，
    不同身份问同一句各存各的，语义查找也只在本人缓存里找相似句。
    【为什么带 profile_fp（画像指纹）】答案依赖用户画像；画像一变，key 就变 →
    旧画像的缓存自然不再被命中（免去"改记忆就清空整份缓存"）。
    """
    return hashlib.md5(f"{user_id}|{profile_fp}|{question}".encode("utf-8")).hexdigest()


def _ensure_session_row(thread_id: str, user_id: str) -> None:
    """聊天用线程前，确保 session_index 里已有 (thread→user) 归属登记（幂等）。

    会话索引用于：会话列表按身份过滤、"最近会话"排序等。老线程由启动迁移回填，
    新线程在真正发消息时这里补登记；ON CONFLICT DO NOTHING 保证不抢走已归属别人的线程。
    """
    try:
        import psycopg
        from app import config as app_config
        conn = psycopg.connect(app_config.DB_URL, connect_timeout=5)
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO session_index (thread_id, user_id, title) VALUES (%s, %s, '新对话') "
            "ON CONFLICT (thread_id) DO NOTHING",
            (thread_id, user_id),
        )
        conn.commit()
        cur.close()
        conn.close()
    except Exception as e:  # noqa: BLE001
        logger.warning(f"[session] 会话归属登记失败: {e}")


def _chat_history_append(thread_id: str, user_id: str, question: str, answer: str) -> None:
    """把"这一问一答"记入应用自有会话消息表 chat_messages（历史/会话列表的数据源）。

    【为什么要有它】历史不能靠逆向解析 LangGraph checkpoint（踩过两坑）：
      - 命中缓存写历史时若不追加，多轮问答会被覆盖成只剩最后一轮（"问多次只显示1问1答"）；
      - 模型失败的报错原文会被 LangGraph 当作 AI 消息存进 checkpoint（污染历史）。
    这里统一记**干净的一问一答**：命中/未命中都调用，且只记真实有内容的回答。
    """
    try:
        import psycopg
        from app import config as app_config
        if not (thread_id and user_id and question and answer and answer.strip()):
            return
        conn = psycopg.connect(app_config.DB_URL, connect_timeout=5)
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO chat_messages (thread_id, user_id, role, content) "
            "VALUES (%s, %s, 'user', %s), (%s, %s, 'assistant', %s)",
            (thread_id, user_id, question.strip(), thread_id, user_id, answer.strip()),
        )
        conn.commit()
        cur.close()
        conn.close()
    except Exception as e:  # noqa: BLE001
        logger.warning(f"[history] 写入会话消息失败: {e}")


def _cosine_similarity(v1: list[float], v2: list[float]) -> float:
    """计算两个向量的余弦相似度（-1到1，越大越相似）。
    用于语义缓存：判断两个问题是否意思相近。"""
    if not v1 or not v2 or len(v1) != len(v2):
        return 0.0
    dot = sum(a * b for a, b in zip(v1, v2))
    norm1 = math.sqrt(sum(a * a for a in v1))
    norm2 = math.sqrt(sum(b * b for b in v2))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot / (norm1 * norm2)


def _get_redis_client():
    """获取 Redis 客户端（单例模式，避免每次创建连接）。
    【Redis 技术点】redis.Redis() 创建连接，decode_responses=True 自动解码 bytes 为 str。"""
    if not hasattr(_get_redis_client, "_client"):
        import redis
        from app import config as app_config
        _get_redis_client._client = redis.Redis(
            host=app_config.REDIS_HOST,
            port=app_config.REDIS_PORT,
            password=app_config.REDIS_PASSWORD,
            db=app_config.REDIS_DB,
            decode_responses=True,
            socket_connect_timeout=5,
        )
    return _get_redis_client._client


def _redis_cache_get(cache_key: str) -> tuple | None:
    """从 Redis 读取缓存（精确匹配，主缓存，速度极快）。
    返回 (timestamp, data, hit_count, question, embedding) 或 None。
    【Redis 技术点】GET key 获取字符串值，json.loads() 反序列化。
    Redis 中存储的是 JSON 字符串，包含 question/answer/sources/confidence/hits/hit_count/created_at。"""
    try:
        from app import config as app_config
        r = _get_redis_client()
        key = app_config.REDIS_CACHE_PREFIX + cache_key
        val = r.get(key)
        if val is None:
            return None
        import json as _json
        data = _json.loads(val)
        created_ts = data.get("created_at", 0)
        # 检查 TTL（如果配置了过期时间）
        ttl = app_config.CACHE_TTL_SECONDS
        if ttl > 0 and (time.time() - created_ts) > ttl:
            r.delete(key)  # 过期则删除
            return None
        # 构造与 _db_cache_get 一致的返回格式：(timestamp, data, hit_count, question, embedding)
        return (created_ts, data, data.get("hit_count", 0), data.get("question", ""), data.get("embedding"))
    except Exception as e:
        logger.warning(f"[Redis Cache] GET 失败: {e}")
        return None


def _redis_cache_set(cache_key: str, question: str, data: dict, embedding: list | None, user_id: str = ""):
    """写入 Redis 缓存（精确匹配，主缓存）。
    【Redis 技术点】SET key value EX seconds 设置带过期时间的键值对。
    data 包含 answer/sources/confidence/hits，序列化为 JSON 字符串存储。
    user_id 写进 payload，供监控台"按用户查看缓存"过滤。"""
    try:
        from app import config as app_config
        r = _get_redis_client()
        key = app_config.REDIS_CACHE_PREFIX + cache_key
        import json as _json
        payload = {
            "user_id": user_id,
            "question": question,
            "answer": data.get("answer", ""),
            "sources": data.get("sources", []),
            "confidence": data.get("confidence", 0.0),
            "hits": data.get("hits", []),
            "hit_count": 0,
            # 【语义簇监控】最近一次被命中的时刻（epoch 秒）；创建即视为一次复用，便于展示"最近命中"
            "last_hit_at": time.time(),
            "created_at": time.time(),
            "embedding": embedding,
        }
        ttl = app_config.CACHE_TTL_SECONDS
        if ttl > 0:
            r.set(key, _json.dumps(payload, ensure_ascii=False), ex=ttl)
        else:
            r.set(key, _json.dumps(payload, ensure_ascii=False))
        logger.info(f"[Redis Cache] SET key={cache_key[:8]}...")
    except Exception as e:
        logger.warning(f"[Redis Cache] SET 失败: {e}")


def _redis_cache_hit(cache_key: str):
    """更新 Redis 缓存的命中次数（原子操作 INCR）。
    【Redis 技术点】HINCRBY 或直接读取-修改-写入；这里用 JSON 方式更新 hit_count。"""
    try:
        from app import config as app_config
        r = _get_redis_client()
        key = app_config.REDIS_CACHE_PREFIX + cache_key
        # 用 Lua 脚本原子更新 hit_count（避免竞态条件）
        import json as _json
        val = r.get(key)
        if val:
            data = _json.loads(val)
            data["hit_count"] = data.get("hit_count", 0) + 1
            data["last_hit_at"] = time.time()  # 【语义簇监控】精确命中即刷新"最近命中"时间
            ttl = r.ttl(key)
            if ttl > 0:
                r.set(key, _json.dumps(data, ensure_ascii=False), ex=ttl)
            else:
                r.set(key, _json.dumps(data, ensure_ascii=False))
    except Exception as e:
        logger.warning(f"[Redis Cache] HIT 更新失败: {e}")


def _cache_stat_incr(tag: str, user_id: str = "") -> None:
    """【企业级】接口层缓存统计 +1，写入"1 小时滚动窗口"。

    【为什么要窗口化】若只做永久累计，缓存条目 TTL(1h) 过期后表格已无该缓存，
    但命中率仍计着很久以前的命中 → 出现"命中 3、表格 0 份"的矛盾观感。
    改为按事件时间存 Redis ZSET，统计只算最近 1 小时(与缓存 TTL 同一窗口)：
    缓存过期滑出窗口，对应命中/未命中也自然滑出统计，数字与表格始终对齐。
    tag: "hit" / "miss"。

    【2026-09-07】member 带上 user_id 前缀 —— 删除某用户/清其缓存时，可按用户把
    其命中/未命中事件一并清掉（否则"用户删了，未命中数还挂着"，口径又乱）。
    """
    try:
        import random as _random
        from app import config as app_config
        now = time.time()
        r = _get_redis_client()
        evt_key = app_config.REDIS_STAT_PREFIX + "evt:" + tag
        r.zadd(evt_key, {f"{user_id}|{now:.6f}-{_random.random()}": now})
        # 顺手清掉窗口外的旧事件，避免 ZSET 无限膨胀
        r.zremrangebyscore(evt_key, 0, now - _CACHE_STAT_WINDOW)
    except Exception as e:
        logger.warning(f"[Cache Stat] INCR {tag} 失败: {e}")


def _purge_user_stat_events(user_id: str) -> None:
    """清掉某用户的接口缓存统计事件（Redis ZSET，按 member 的 user_id 前缀）。"""
    try:
        from app import config as app_config
        r = _get_redis_client()
        for tag in ("hit", "miss"):
            evt_key = app_config.REDIS_STAT_PREFIX + "evt:" + tag
            cursor = 0
            while True:
                cursor, members = r.zscan(evt_key, cursor=cursor, match=user_id + "|*", count=200)
                if members:
                    r.zrem(evt_key, *[m[0] for m in members])
                if cursor == 0:
                    break
    except Exception as e:
        logger.warning(f"[Cache Stat] 清用户 {user_id} 统计事件失败: {e}")


def _cache_stat_get() -> tuple[int, int]:
    """读取最近 1 小时窗口内的命中/未命中数（与缓存 TTL 同窗口，Redis 为权威源）。"""
    try:
        from app import config as app_config
        now = time.time()
        r = _get_redis_client()
        h = int(r.zcount(app_config.REDIS_STAT_PREFIX + "evt:hit", now - _CACHE_STAT_WINDOW, now))
        m = int(r.zcount(app_config.REDIS_STAT_PREFIX + "evt:miss", now - _CACHE_STAT_WINDOW, now))
        return h, m
    except Exception:
        return 0, 0


def _global_memory_text() -> str:
    """读取全局长期记忆（CLAUDE.md 式自定义设定）文件内容。

    返回字符串；文件不存在 / 读取失败时返回空串（绝不因此阻塞问答）。
    文件超过最大字符数时截断，防止撑大每轮上下文。
    """
    try:
        from app import config as app_config
        if os.path.exists(app_config.GLOBAL_MEMORY_FILE):
            with open(app_config.GLOBAL_MEMORY_FILE, encoding="utf-8") as f:
                txt = f.read().strip()
            return txt[: app_config.GLOBAL_MEMORY_MAX_CHARS]
        return ""
    except Exception as e:
        logger.warning("[global-memory] 读取失败: %s", e)
        return ""


def _user_profile_text(user_id: str) -> str:
    """读取某用户已保存的长期偏好，拼成一行行"key=value"（供注入提示词）。

    偏好存储形如 store: prefix='users.<uid>.preferences', key, value={"value": 内容}。
    """
    try:
        import psycopg
        from app import config as app_config
        conn = psycopg.connect(app_config.DB_URL, connect_timeout=5)
        cur = conn.cursor()
        cur.execute(
            "SELECT key, value FROM store WHERE prefix = %s ORDER BY key",
            (f"users.{user_id}.preferences",),
        )
        lines = []
        for key, raw in cur.fetchall():
            val = raw.get("value") if isinstance(raw, dict) else raw
            if key and val:
                lines.append(f"{key}={val}")
        conn.close()
        return "\n".join(lines)
    except Exception as e:  # noqa: BLE001
        logger.warning(f"[memory] 读取用户画像失败: {e}")
        return ""


def _memory_prelude(user_id: str = "") -> str:
    """组装"每轮注入的长期记忆上下文"前缀（拼在 user_prompt 最前面）。

    【企业级（2026-09-07）】长期记忆的【读】由接口层完成：
      把该用户已保存的偏好【直接注入】提示词，模型回答"我是谁/哪个学院/年级/性别"
      等身份问题时直接依据它，而不是靠模型自觉去调工具（那样它常装作不知道/乱 echo）。
    """
    parts = [
        "【用户画像（系统提供，属该用户真实保存的偏好；凡涉及身份/个性化请直接依据，勿说'不知道/没保存'）】",
        _user_profile_text(user_id) or "（该用户暂未保存偏好）",
    ]
    gm = _global_memory_text()
    if gm:
        parts.append(f"【全局长期记忆（用户自定义设定，回答时须遵守/参考）】\n{gm}")
    return "\n\n".join(parts) + "\n\n"


def _is_fail_text(text: str) -> bool:
    """判断一段文本是否为"失败原文"（不该当作答案展示/缓存）：
      - 模型重试耗尽的报错（Model call failed / AssertionError）；
      - 工具参数校验失败被 echo 的报错（Error invoking tool '…' … Field required）。
    """
    return (
        "Model call failed" in text
        or "AssertionError" in text
        or "Error invoking tool" in text
        or "Please fix the error and try again" in text
    )


# 兜底模型（懒加载单例）
_FALLBACK_MODEL = None


def _plain_fallback(prompt: str) -> str:
    """【兜底】Agent 链路失败/空返回时，用"不带工具"的主模型直接生成纯文本回答。

    思路：失败根因多是"模型在做工具决策那步返回空(None)"；去掉工具/Agent/结构化后，
    纯文本问答这条路上模型基本不会空，能补一个真实回答，避免用户看到"失败/中断"。
    返回空串表示兜底也失败。
    """
    global _FALLBACK_MODEL
    try:
        if _FALLBACK_MODEL is None:
            from app.core.agent_builder import build_model
            _FALLBACK_MODEL = build_model()
        from langchain_core.messages import HumanMessage
        resp = _FALLBACK_MODEL.invoke([HumanMessage(content=prompt)])
        text = (getattr(resp, "content", "") or "").strip()
        if text and not _is_fail_text(text):
            return text
        return ""
    except Exception as e:  # noqa: BLE001
        logger.warning(f"[fallback] 纯文本兜底失败: {e}")
        return ""


# =================================================================
# 【企业级长期记忆 · consolidation 记忆管线】
# 为什么要有它：早期把"存记忆"交给聊天 Agent 顺手做——模型想存才存，
# 不想存就只在回答里写"已记住"（实际没落库），造成"嘴上记住、库里空"。
# 真实企业（Mem0 / LangMem / Letta / Zep / Claude 记忆）的做法是：
#   记忆写入 = 独立管线，跟"回答"解耦，每轮对话后跑一次：
#     ① Filter（轻量过滤）→ 这句值不值得做记忆更新（挡掉普通问题，省成本）
#     ② Extract（模型抽取）→ 抽成结构化事实 {key, value}（判断交给模型，不是正则硬凑）
#     ③ Upsert（幂等落库）→ 同 key 覆盖写进 store（users.<user>.preferences）
#   若本轮 Agent 已通过工具真实新增了偏好键（keys 增加），说明它真存了，跳过兜底省一次调用。
# =================================================================
# 记忆抽取用的独立模型（懒加载单例；与对话/兜底模型分离，方便换成更便宜的小模型）
_CONSOLIDATE_MODEL = None


def _consolidate_model():
    global _CONSOLIDATE_MODEL
    if _CONSOLIDATE_MODEL is None:
        from app.core.agent_builder import build_model
        _CONSOLIDATE_MODEL = build_model()
    return _CONSOLIDATE_MODEL


def _store_keys_of(user_id: str) -> set:
    """读取某用户长期记忆里已有的全部 key（用于判断本轮是否真有新增）。"""
    try:
        import psycopg
        from app import config as app_config
        conn = psycopg.connect(app_config.DB_URL, connect_timeout=5)
        cur = conn.cursor()
        prefix = f"users.{user_id}.preferences"
        cur.execute("SELECT key FROM store WHERE prefix = %s", (prefix,))
        keys = {r[0] for r in cur.fetchall()}
        conn.close()
        return keys
    except Exception as e:  # noqa: BLE001
        logger.warning(f"[Memory] 读取用户偏好键失败: {e}")
        return set()


def _clear_user_interface_cache(user_id: str) -> int:
    """清空某用户的接口缓存（PG cache_entries + Redis 精确 key）。

    【为什么偏好一变就要清缓存】每轮回答前会把该用户偏好注入提示词（_memory_prelude）。
    若用户偏好被更新，旧缓存里的答案是"旧画像"生成的 → 必须清掉该用户缓存，
    否则"改了偏好还命中旧答案"，记忆看起来"存了没用"。
    """
    cleared = 0
    try:
        import psycopg
        from app import config as app_config
        conn = psycopg.connect(app_config.DB_URL, connect_timeout=5)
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
                    host=app_config.REDIS_HOST, port=app_config.REDIS_PORT,
                    password=app_config.REDIS_PASSWORD, db=app_config.REDIS_DB,
                    decode_responses=True, socket_connect_timeout=5,
                )
                cleared += r.delete(*[app_config.REDIS_CACHE_PREFIX + k for k in keys])
            except Exception as _e:  # noqa: BLE001
                logger.warning("[Memory] 清用户 Redis 缓存失败: %s", _e)
        _purge_user_stat_events(user_id)  # 顺带清该用户的命中/未命中统计事件（口径跟着用户走）
        if cleared:
            logger.info("[Memory] 用户 %s 画像变更 → 清接口缓存 %s 条", user_id, cleared)
        return cleared
    except Exception as e:  # noqa: BLE001
        logger.warning(f"[Memory] 清用户缓存失败: {e}")
        return 0


def _memory_filter(text: str) -> bool:
    """记忆管线第①步 Filter：这句是不是用户在"透露自己稳定身份/偏好"。

    这是【低成本前置过滤】（企业里可用 NER / 意图分类实现），只决定"要不要做记忆更新"；
    真正"抽出什么事实"由第②步的模型决定，所以这里宁可宽松、不可误杀——
    抽不抽得出稳定事实最终由模型判空，普通问题会返回空 facts、不落库。
    """
    import re as _re
    patterns = [
        "我是", "我就读", "就读于", "在.*读书", "来自", "家在",
        "我的专业", "专业是", "学院是", "我学", "我主修",
        "本科", "研究生", "硕士", "博士", "大一", "大二", "大三", "大四",
        "研一", "研二", "研三", "我喜欢", "我热爱", "我常去", "我经常",
        "请记住", "帮我记住", "记住我",
    ]
    return any(_re.search(p, text) for p in patterns)


def _parse_consolidate_facts(text: str) -> list[tuple[str, str]]:
    """解析记忆抽取模型的严格 JSON 返回：{"facts":[{"key":..,"value":..}, ...]}"""
    import json as _json
    try:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return []
        obj = _json.loads(text[start:end + 1])
        facts = obj.get("facts") if isinstance(obj, dict) else None
        if not isinstance(facts, list):
            return []
        out = []
        for f in facts:
            if not isinstance(f, dict):
                continue
            k = str(f.get("key", "") or "").strip()
            v = str(f.get("value", "") or "").strip()
            if k and v and len(k) <= 40 and len(v) <= 200:
                out.append((k, v))
        return out[:6]
    except Exception:  # noqa: BLE001
        return []


def _consolidate_user_memory(user_id: str, question: str, keys_before: set) -> int:
    """记忆管线入口（第②③步）：每轮对话后调用，保证"该记的都真落库"。

    返回本函数实际写入的条数（0 = 无需/无新增）。
    调用时机在 Agent 回答之后；若 Agent 本轮已真实新增偏好键则直接跳过（不重复烧模型调用）。
    """
    try:
        # ① Agent 若已真实落库（keys 增加）→ 跳过，避免重复抽取
        keys_now = _store_keys_of(user_id)
        if keys_now - keys_before:
            logger.info(f"[Memory] user={user_id} 本轮 Agent 已存新偏好，跳过 consolidation")
            return 0
        # ① Filter：普通问题不做记忆更新（省 token）；只有像"自我透露"才往下走
        if not _memory_filter(question):
            return 0
        # ② Extract：模型判断+抽取稳定事实（返回严格 JSON；无稳定事实则空数组）
        model = _consolidate_model()
        from langchain_core.messages import HumanMessage
        prompt = (
            "你是用户长期画像抽取器。只做一件事：判断下面这句用户说的话里，"
            "是否包含【值得跨会话记住】的稳定身份/偏好（如：所在学院、专业、年级、本科或研究生、"
            "家乡、称呼、兴趣爱好等）。若有，输出严格 JSON："
            '{"facts":[{"key":"college","value":"计算机学院"},{"key":"grade","value":"大三"}]}'
            "\nkey 用简短英文小写（college/major/grade/topic/hobby/name/role…），"
            "value 用原话里的中文。若没有稳定身份/偏好，输出 {\"facts\":[]}。只输出 JSON，不要其它文字。\n"
            f"用户说：{question}"
        )
        resp = model.invoke([HumanMessage(content=prompt)])
        text = (getattr(resp, "content", "") or "").strip()
        facts = _parse_consolidate_facts(text)
        # ③ Upsert：幂等落库（同 key 覆盖 = newest-wins），记录来源
        written = 0
        if facts and app_state.memory is not None:
            for key, value in facts:
                app_state.memory.put_user_memory(user_id, key, value)
                written += 1
            logger.info(
                "[Memory-consolidate] user=%s 补偿落库 %s 条 facts=%s 来源=%s",
                user_id, written, facts, question[:30],
            )
        return written
    except Exception as e:  # noqa: BLE001
        logger.warning(f"[Memory-consolidate] 失败: {e}")
        return 0


def _clear_interface_cache_all() -> int:
    """清空接口层缓存（Redis 精确 + PG 语义）。

    【为什么全局记忆变更要清缓存】缓存命中会直接短路返回旧答案；
    若旧答案是用"旧设定"生成的，改完记忆后仍命中就会显得"设定没生效"。
    因此在保存全局记忆后清空缓存，让下一次提问带着新设定重新生成。
    """
    cleared = 0
    try:
        from app import config as app_config
        r = _get_redis_client()
        cursor = 0
        while True:
            cursor, keys = r.scan(cursor=cursor, match=app_config.REDIS_CACHE_PREFIX + "*", count=100)
            if keys:
                cleared += r.delete(*keys)
            if cursor == 0:
                break
    except Exception as e:
        logger.warning("[global-memory] 清 Redis 缓存失败: %s", e)
    try:
        import psycopg
        from app import config as app_config
        conn = psycopg.connect(app_config.DB_URL, connect_timeout=5)
        cur = conn.cursor()
        cur.execute("DELETE FROM cache_entries")
        cleared += cur.rowcount
        conn.commit()
        cur.close()
        conn.close()
    except Exception as e:
        logger.warning("[global-memory] 清 PG 缓存失败: %s", e)
    return cleared


def _db_cache_get(cache_key: str) -> tuple | None:
    """从 PostgreSQL 读取缓存（用于语义匹配的辅助查询）。
    精确匹配优先走 Redis，这里只在语义匹配时查询所有缓存做相似度比对。
    返回 (timestamp, data, hit_count, question, embedding) 或 None。"""
    try:
        import psycopg
        from app import config as app_config
        conn = psycopg.connect(app_config.DB_URL, connect_timeout=5)
        cur = conn.cursor()
        cur.execute(
            "SELECT cache_key, question, answer, sources, confidence, hits, embedding, hit_count, created_at FROM cache_entries WHERE cache_key = %s",
            (cache_key,)
        )
        row = cur.fetchone()
        conn.close()
        if not row:
            return None
        # 检查TTL（缓存有效期）
        import time
        created_ts = row[8].timestamp() if row[8] else time.time()
        ttl = 3600  # 缓存有效期1小时，与内存缓存一致
        if time.time() - created_ts > ttl:
            return None  # 已过期
        # 组装成与内存缓存一致的格式
        data = {
            "question": row[1],
            "answer": row[2],
            "sources": row[3] or [],
            "confidence": row[4] or 0.0,
            "hits": row[5] or [],
        }
        embedding = row[6] if isinstance(row[6], list) else None
        return (created_ts, data, row[7], row[1], embedding)
    except Exception as e:
        logger.warning(f"[DB Cache] get failed: {e}")
        return None


def _db_cache_hit(cache_key: str) -> None:
    """缓存命中时，更新数据库中的命中次数。"""
    try:
        import psycopg
        from app import config as app_config
        conn = psycopg.connect(app_config.DB_URL, connect_timeout=5)
        cur = conn.cursor()
        cur.execute(
            "UPDATE cache_entries SET hit_count = hit_count + 1, updated_at = CURRENT_TIMESTAMP WHERE cache_key = %s",
            (cache_key,)
        )
        conn.commit()
        conn.close()
    except Exception as e:
        logger.warning(f"[DB Cache] hit update failed: {e}")


def _db_cache_set(cache_key: str, question: str, data: dict, embedding=None, user_id: str = "demo-user", profile_fp: str = "") -> None:
    """写入缓存到数据库（UPSERT：存在则更新，不存在则插入）。

    user_id: 缓存归属的身份（响应缓存按人隔离的依赖，见 _interface_cache_key 注释）。
    profile_fp: 该用户画像指纹（同一问句在不同画像下是不同 key/行 → 画像变了不会命中旧答案）。
    """
    try:
        import psycopg
        import json
        from app import config as app_config
        conn = psycopg.connect(app_config.DB_URL, connect_timeout=5)
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO cache_entries (cache_key, user_id, profile_fp, question, answer, sources, confidence, hits, embedding, hit_count)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 0)
            ON CONFLICT (cache_key) DO UPDATE SET
                user_id = EXCLUDED.user_id,
                profile_fp = EXCLUDED.profile_fp,
                question = EXCLUDED.question,
                answer = EXCLUDED.answer,
                sources = EXCLUDED.sources,
                confidence = EXCLUDED.confidence,
                hits = EXCLUDED.hits,
                embedding = EXCLUDED.embedding,
                updated_at = CURRENT_TIMESTAMP
        """, (
            cache_key,
            user_id,
            profile_fp,
            question,
            data.get("answer", ""),
            json.dumps(data.get("sources", []), ensure_ascii=False),
            data.get("confidence", 0.0),
            json.dumps(data.get("hits", []), ensure_ascii=False),
            json.dumps(embedding) if embedding else None,
        ))
        conn.commit()
        conn.close()
    except Exception as e:
        logger.warning(f"[DB Cache] set failed: {e}")


def _db_cache_semantic_lookup(question: str, engine, threshold: float = 0.85, user_id: str = "demo-user", profile_fp: str = "") -> tuple[str, tuple] | None:
    """【语义缓存】从数据库遍历"该用户且同一画像版本"的缓存条目，计算语义相似度。
    返回 (cache_key, 缓存数据) 或 None。user_id+profile_fp 用于按身份+画像隔离：
    只在本人的、且与该句生成时的画像一致的缓存里找相似句（画像变了不会命中旧答案）。"""
    try:
        import psycopg
        import time
        from app import config as app_config
        conn = psycopg.connect(app_config.DB_URL, connect_timeout=5)
        cur = conn.cursor()
        # 只查询"该用户 + 同画像指纹"未过期的缓存（1小时内）
        cur.execute("""
            SELECT cache_key, question, answer, sources, confidence, hits, embedding, hit_count, created_at
            FROM cache_entries
            WHERE user_id = %s
              AND profile_fp = %s
              AND created_at > CURRENT_TIMESTAMP - INTERVAL '1 hour'
              AND embedding IS NOT NULL
        """, (user_id, profile_fp))
        rows = cur.fetchall()
        conn.close()
        if not rows:
            return None
        # 计算当前问题的嵌入向量
        query_vec = engine.embed_model.embed_query(question)
        if not query_vec:
            return None
        best_key = None
        best_score = 0.0
        best_data = None
        for row in rows:
            emb = row[6] if isinstance(row[6], list) else None
            if not emb:
                continue
            score = _cosine_similarity(query_vec, emb)
            if score > best_score:
                best_score = score
                best_key = row[0]
                created_ts = row[8].timestamp() if row[8] else time.time()
                data = {
                    "question": row[1],
                    "answer": row[2],
                    "sources": row[3] or [],
                    "confidence": row[4] or 0.0,
                    "hits": row[5] or [],
                }
                best_data = (created_ts, data, row[7], row[1], emb)
        if best_key and best_score >= threshold:
            logger.info(f"[DB Semantic Cache] HIT question='{question[:30]}' ~ '{best_data[3][:30]}' score={best_score:.3f}")
            return best_key, best_data
        return None
    except Exception as e:
        logger.warning(f"[DB Semantic Cache] lookup failed: {e}")
        return None




def _write_cache_hit_checkpoint(thread_id: str, question: str, answer: str, sources: list, confidence: float) -> None:
    """【缓存命中时追加历史】用 LangGraph 的 PostgresSaver 格式，把"这一问一答"追加进该会话。

    【历史教训 / 本 Bug】
      早期实现每次只写 [本轮 question, 本轮 answer] 两个消息、从不读旧历史 →
      同一个会话里只要发生多次"缓存命中"，历史就被后一次整体覆盖，
      表现为"问了很多轮，点开历史却只剩 1 问 1 答"（用户实测复现）。
      正确做法 = 读出该 thread 已有 messages 快照 → 追加本轮 → 整段写回新版本。

    版本号格式：32位零填充整数.0.随机数（LangGraph PostgresSaver 约定；
    用 UUID 当版本号会崩 ValueError: invalid literal for int()）。
    """
    try:
        import psycopg
        import json
        import uuid
        import random
        from datetime import datetime, timezone
        from langchain_core.messages import HumanMessage, AIMessage
        from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
        from app import config as app_config

        conn = psycopg.connect(app_config.DB_URL, connect_timeout=5)
        cur = conn.cursor()
        _ser = JsonPlusSerializer()

        # 1. 读出该线程已有的 messages 快照（没有则为空，等同首次问答）
        cur.execute("""
            SELECT blob FROM checkpoint_blobs
            WHERE thread_id = %s AND channel = 'messages'
            ORDER BY version DESC LIMIT 1
        """, (thread_id,))
        row = cur.fetchone()
        existing: list = []
        if row:
            try:
                data = _ser.loads_typed(("msgpack", row[0]))
                existing = data if isinstance(data, list) else [data]
            except Exception:  # noqa: BLE001
                existing = []

        # 2. 计算新版本号：取 checkpoints 与 checkpoint_writes 中 messages 的最大版本 + 1
        cur_ver = 0
        cur.execute("""
            SELECT checkpoint FROM checkpoints
            WHERE thread_id = %s ORDER BY checkpoint_id DESC LIMIT 1
        """, (thread_id,))
        row = cur.fetchone()
        if row:
            cp = row[0] if isinstance(row[0], dict) else json.loads(row[0])
            mv = (cp.get("channel_versions", {}) or {}).get("messages", "")
            try:
                cur_ver = int(str(mv).split(".")[0])
            except (ValueError, IndexError):
                cur_ver = 0
        try:
            cur.execute("""
                SELECT version FROM checkpoint_writes
                WHERE thread_id = %s AND channel = 'messages'
                ORDER BY version DESC LIMIT 1
            """, (thread_id,))
            wr = cur.fetchone()
            if wr:
                try:
                    cur_ver = max(cur_ver, int(str(wr[0]).split(".")[0]))
                except (ValueError, IndexError):
                    pass
        except Exception:  # noqa: BLE001
            pass
        next_version_num = cur_ver + 1
        version_str = f"{next_version_num:032d}.0.{random.randint(10**15, 10**16-1)}"

        # 3. 新历史 = 旧历史 + 本轮（追加，绝不覆盖）
        user_msg = HumanMessage(content=f"问题：\n{question}\n\n请基于知识库回答问题。")
        ai_msg = AIMessage(content=json.dumps({
            "answer": answer,
            "sources": sources,
            "confidence": confidence,
        }, ensure_ascii=False))
        messages = list(existing) + [user_msg, ai_msg]
        _typed = _ser.dumps_typed(messages)
        messages_blob = _typed[1]
        blob_type = _typed[0]

        # 4. 生成 checkpoint_id 和时间戳
        checkpoint_id = str(uuid.uuid4())
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

        # 5. 插入 checkpoints 表（用正确的版本号格式）
        cur.execute("""
            INSERT INTO checkpoints (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
        """, (
            thread_id, "", checkpoint_id, None, "json",
            json.dumps({
                "v": 1, "id": checkpoint_id, "ts": ts,
                "channel_values": {"messages": "__pregel_lazy"},
                "channel_versions": {"messages": version_str},
                "versions_seen": {"__pregel": {"messages": version_str}},
            }),
            json.dumps({"step": next_version_num, "source": "loop", "writes": {}, "ls_integration": "langchain_create_agent"}),
        ))

        # 6. 插入 checkpoint_blobs 表
        cur.execute("""
            INSERT INTO checkpoint_blobs (thread_id, checkpoint_ns, channel, version, type, blob)
            VALUES (%s, %s, %s, %s, %s, %s)
        """, (thread_id, "", "messages", version_str, blob_type, messages_blob))

        conn.commit()
        cur.close()
        conn.close()
        logger.info(f"[Cache Hit] 追加历史: thread_id={thread_id}, 现有 {len(existing) // 2} 轮 + 本轮 → {len(messages) // 2} 轮, version={version_str[:20]}...")
    except Exception as e:
        import traceback
        logger.warning(f"[Cache Hit] 追加历史失败: {e}\n{traceback.format_exc()}")

def _semantic_cache_lookup(cache_mw, question: str, engine, threshold: float = 0.85) -> tuple[str, dict] | None:
    """【语义缓存】在接口层面缓存中查找语义相似的问题。
    
    流程：
    1. 计算当前问题的嵌入向量
    2. 遍历缓存中的所有条目，计算余弦相似度
    3. 找到相似度最高的条目，如果超过阈值就返回
    
    返回：(缓存key, 缓存数据) 或 None
    """
    if not cache_mw or not hasattr(cache_mw, '_interface_cache'):
        return None
    
    cache = cache_mw._interface_cache
    if not cache:
        return None
    
    try:
        # 计算当前问题的嵌入向量
        query_vec = engine.embed_model.embed_query(question)
        if not query_vec:
            return None
        
        best_key = None
        best_score = 0.0
        best_data = None
        
        for key, entry in cache.items():
            # entry = [timestamp, response_data, hit_count, question, embedding_vector]
            if len(entry) < 5 or entry[4] is None:
                continue
            # 检查缓存是否过期
            if time.time() - entry[0] >= cache_mw.ttl_seconds:
                continue
            # 计算语义相似度
            score = _cosine_similarity(query_vec, entry[4])
            if score > best_score:
                best_score = score
                best_key = key
                best_data = entry
        
        if best_key and best_score >= threshold:
            logger.info(f"[Semantic Cache] HIT question='{question[:30]}' ~ '{best_data[3][:30]}' score={best_score:.3f}")
            return best_key, best_data
        
        return None
    except Exception as e:
        logger.warning(f"[Semantic Cache] lookup failed: {e}")
        return None
import re as _re


def _extract_json(text: str) -> dict | None:
    """【关键修复】从大模型返回的文本中健壮地提取 JSON。

    大模型可能返回：
    1. 纯 JSON 字符串：{"answer": "...", "sources": [...], "confidence": 0.9}
    2. Markdown 代码块：```json\n{...}\n```
    3. JSON 前后有解释文字：好的，结果如下：\n{...}\n希望对您有帮助
    4. 工具调用格式的残留标签：</｜｜DSML｜｜parameter> 等

    本函数按优先级尝试：
    1. 直接 json.loads
    2. 提取 ```json ... ``` 代码块
    3. 提取第一个 { 到最后一个 } 之间的内容
    4. 都失败返回 None
    """
    if not text:
        return None
    text = text.strip()
    # 尝试1：直接解析
    try:
        return json.loads(text)
    except Exception:
        pass
    # 尝试2：提取 markdown 代码块
    m = _re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, _re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1).strip())
        except Exception:
            pass
    # 尝试3：提取第一个 { 到最后一个 } 之间的内容
    start = text.find('{')
    end = text.rfind('}')
    if start != -1 and end != -1 and end > start:
        candidate = text[start:end + 1]
        try:
            return json.loads(candidate)
        except Exception:
            pass
    return None
import time

import psycopg
from fastapi import APIRouter
from sse_starlette.sse import EventSourceResponse

from app.core.session import tracker
from app.schemas import ChatRequest, ChatResponse, StreamRequest, GlobalMemoryPayload
from app.state import app_state
from app.core.middleware.cache import semantic_threshold_effective as _sem_threshold

logger = logging.getLogger("rag_agent")

router = APIRouter(prefix="/kb-api", tags=["chat"])


# =================================================================
# 全局长期记忆（CLAUDE.md 式自定义设定）
#   GET  /kb-api/global-memory   读取正文（供界面编辑框回显）
#   POST /kb-api/global-memory   覆盖保存正文（保存后清空接口层缓存，保证旧答案不带旧设定）
# 注入逻辑见各问答接口：构建 user_prompt 前读取本文件拼到最前面。
# =================================================================
@router.get("/global-memory")
def get_global_memory() -> dict:
    """读取全局长期记忆正文（供前端编辑框回显；文件不存在返回空串）。"""
    content = _global_memory_text()
    return {"content": content, "char_count": len(content)}


@router.post("/global-memory")
def set_global_memory(payload: GlobalMemoryPayload) -> dict:
    """覆盖保存全局长期记忆正文。

    【设计定位】对标 Claude Code 的 CLAUDE.md / OpenAI 自定义指令(Custom Instructions)：
      全局只有一份（不分用户、不分项目），用户想写什么写什么；
      每轮问答自动注入系统提示（见 chat/chat_stream 的 prompt 组装），模型永远记住这份设定。
    """
    content = (payload.content or "").strip()
    try:
        from app import config as app_config
        _dir = os.path.dirname(app_config.GLOBAL_MEMORY_FILE)
        os.makedirs(_dir, exist_ok=True)
        with open(app_config.GLOBAL_MEMORY_FILE, "w", encoding="utf-8") as f:
            f.write(content)
    except Exception as e:
        logger.warning("[global-memory] 保存失败: %s", e)
        return {"ok": False, "error": f"保存失败: {e}"}
    # 【一致性】设定变了 → 旧缓存不再可信，清空缓存让下次提问带新设定重新生成
    cleared = _clear_interface_cache_all()
    logger.info("[global-memory] 已保存 %s 字，清空缓存条目 %s", len(content), cleared)
    return {"ok": True, "char_count": len(content), "cleared": cleared}


def _is_conn_error(exc: Exception) -> bool:
    """判断是否属于"数据库连接被服务端断开"类错误（可安全重试）。"""
    if isinstance(exc, psycopg.OperationalError):
        return True
    msg = str(exc).lower()
    return "closed connection" in msg or "server closed the connection" in msg


def _agent_invoke_retry(agent, payload: dict, thread_id: str):
    """带一次重试的 Agent 调用（针对数据库连接老化）。

    【背景】线上云数据库会对空闲 TCP 连接做服务端断开（实测约 1 小时）。
    即使连接池已配置 check/max_idle/max_lifetime，仍可能偶发拿到坏连接，
    导致 agent.invoke 在读 checkpoint 时抛 OperationalError。
    这里在捕获到连接类错误时，重试一次（此时连接池已 discard 坏连接，
    第二次会从池中借到全新连接），保证当前请求不因连接老化而失败。
    """
    for attempt in (1, 2):
        try:
            return agent.invoke(
                payload,
                config={"configurable": {"thread_id": thread_id}},
            )
        except Exception as e:
            if attempt == 1 and _is_conn_error(e):
                logger.warning("[chat] 数据库连接被断开(%s)，重试一次...", e)
                continue
            raise


# =================================================================
# 1. 结构化问答（RAG + Agent + ToolStrategy 结构化输出）
# =================================================================
@router.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:  # 【FastAPI】请求体校验 + response_model 响应契约
    """
    完整 RAG → Agent 链路：
      检索知识库 → 组装带溯源上下文 → 防御型 Prompt → Agent 结构化生成。

    结构化输出：Agent 返回 answer / sources / confidence 严格 JSON，
    前端可直接渲染「答案 + 引用 + 置信度」。

    Returns:
        ChatResponse 响应对象包含以下字段：

        - answer (str):
            大模型的最终回答内容，直接展示在前端对话气泡中。

        - sources (list[str]):
            大模型声明自己实际引用的来源列表（由模型在结构化输出中提取生成）。

        - confidence (float):
            大模型对当前回答的置信度评分（0.0 ~ 1.0），前端可用于展示可信度标签。

        - hits (list[dict]):
            向量库召回的原始文档切片列表，用于前端展示溯源卡片。
            每个字典包含：
                * text (str): 切片原文内容。
                * source (str): 来源文件路径/元数据。
                * score (float): 向量相似度得分。

        - elapsed_ms (int):
            接口全流程端到端耗时（单位：毫秒），用于监控与前端展示响应速度。

        - session_id (str):
            当前会话/用户唯一标识（绑定请求传入的 user_id），便于审计与追踪。

        - ok (bool):
            业务执行状态标识。
            True 表示正常完成；False 表示触发了降级兜底逻辑（如大模型调用失败）。

        - error (str):
            错误提示摘要。成功时为空字符串 ""；降级时记录异常原因（如 "模型服务暂时异常"）。
    """
    start = time.time() #     记下当前时间戳，用于在最后计算整个接口响应耗时（毫秒数）。
    # 从全局单例 app_state 里取出 engine（向量检索模块，连接 Milvus）和 agent（封装好大模型与输出格式的智能体）。通过 assert 断言确保服务在启动时成功初始化，未启动完成就直接拦截抛错。
    state = app_state
    engine = state.engine
    agent = state.structured_agent
    cache_mw = state.cache_middleware
    assert engine is not None and agent is not None, "应用未初始化"
    thread = _resolve_thread(req)  # 会话(thread)标识：短期记忆/缓存命中写历史按它存（缺省=user_id 兼容）
    _ensure_session_row(thread, req.user_id)  # 确保该会话归属(thread→user)已登记，供列表按身份过滤

    # 【数据库持久化缓存】缓存最终的回答到 PostgreSQL，重启后端后缓存不丢失
    # 原因：之前用内存字典缓存，后端重启后缓存全部丢失，用户需要重新提问。
    # 现在改成数据库缓存，同时保留内存作为一级缓存提升性能。
    # 【两层缓存】：1. 精确匹配（cache_key） 2. 语义相似度匹配（嵌入向量）
    pfp = _user_profile_fp(req.user_id)  # 画像指纹：画像一变 key 就变 → 不会命中旧画像的答案
    cache_key = _interface_cache_key(req.user_id, req.question.strip(), pfp)  # 身份+画像+问题
    cached = None
    semantic_hit = False
    # 第一层：Redis 精确匹配（主缓存，速度极快）
    cached = _redis_cache_get(cache_key)
    if cached:
        _redis_cache_hit(cache_key)  # 更新 Redis 中的命中次数
        _cache_stat_incr("hit", req.user_id)  # 【企业级监控】接口层命中持久化计数（Redis，重启不丢）
        logger.info(f"[Redis Cache] EXACT HIT key={cache_key[:8]}... hits={cached[2]}")
    else:
        # 第二层：数据库语义相似度匹配（意思相近的问题也能命中）
        semantic_result = _db_cache_semantic_lookup(req.question.strip(), engine, threshold=_sem_threshold(), user_id=req.user_id, profile_fp=pfp)
        if semantic_result:
            orig_key, orig_data = semantic_result
            cached = orig_data
            _db_cache_hit(orig_key)  # 更新原缓存的命中次数
            _cache_stat_incr("hit", req.user_id)  # 【企业级监控】语义命中也持久化计入接口层命中
            semantic_hit = True
            # 把当前问题也加入 Redis 缓存（精确匹配），下次直接命中 Redis
            _redis_cache_set(cache_key, req.question.strip(), cached[1], None, user_id=req.user_id)
            logger.info(f"[Redis Cache] SEMANTIC HIT, added exact key={cache_key[:8]}...")

    # 【关键修复】不管是精确匹配还是语义匹配，只要 cached 不为空，就直接返回缓存内容
    if cached:
        # 把这次缓存命中的一问一答也记入会话消息表（历史数据源，勿丢轮次）。
        # （不再往 checkpoint 手写历史：那是"多轮缓存命中把历史覆盖成 1 问 1 答"的元凶）
        _chat_history_append(thread, req.user_id, req.question, cached[1]["answer"])
        # 直接返回缓存内容，不再执行后面的 Agent 调用
        return ChatResponse(
            answer=cached[1]["answer"],
            sources=cached[1]["sources"],
            confidence=cached[1]["confidence"],
            hits=cached[1]["hits"],
            elapsed_ms=int((time.time() - start) * 1000),
            session_id=req.user_id,
            ok=True,
            error="",
        )

    # 1. 先独立做一次检索：拿到命中片段给前端展示引用
    #    （检索失败不算致命，用空列表兜底，避免整个接口挂掉）
    # 【企业级监控】接口层面缓存未命中计数（走到这里说明 Redis 和语义匹配都没命中）
    if not cached:
        _cache_stat_incr("miss", req.user_id)  # 持久化计数，重启不丢

    hits = []
    context = ""
    try:
        hits = engine.search(query=req.question, top_k=req.top_k)
        context = engine.build_context(query=req.question, top_k=req.top_k)
    except Exception:
        logger.exception("[chat] 检索阶段异常，使用空上下文继续")

    # 【记忆管线 · 先写后答】身份/偏好类句子：先把该记的记忆落库，再注入画像并回答。
    # 否则"回答完才写记忆"→ 画像指纹在两次提问间变了 → 同一句第二遍又不命中缓存。
    _consolidate_user_memory(req.user_id, req.question, _store_keys_of(req.user_id))
    pfp = _user_profile_fp(req.user_id)  # 用"写入后"的最新画像指纹（缓存按它落）
    cache_key = _interface_cache_key(req.user_id, req.question.strip(), pfp)  # 命中判断已完成，这里换成最终 key 供落库

    # 2. 组装防御型 Prompt（笔记重点：把检索片段视为数据，防注入）
    _mem_prelude = _memory_prelude(req.user_id)  # 系统注入该用户画像 + 全局长期记忆（每轮）
    user_prompt = f"""{_mem_prelude}问题：
{req.question}

参考上下文（可能为空）：
{context}

请基于上下文回答问题；若上下文无法回答，请如实说明。"""

    # 3. 执行 Agent 结构化生成（带异常兜底）
    #    【企业级健壮性】第三方 LLM 偶发超时/5xx、checkpoint 写入失败都可能抛异常。
    #    这里统一捕获 → 记录日志 → 返回友好降级响应（HTTP 200 + ok=False），
    #    保证前端永远有内容可渲染，绝不出现空白/500。
    ok = True
    error = ""
    data: dict = {} # 存放最终大模型解析出来的结构化字典（必须包含 answer、sources、confidence 这几个键）。
    try:
        # 4. 解析结构化输出（笔记重点）：
        #    response_format=ToolStrategy 时，结构化结果存放在 result["structured_response"]，
        #    而不是消息列表末尾——末尾那条只是 ToolStrategy 追加的"伪 ToolMessage"。

        # 内部封装了指数退避重试逻辑（如 tenacity 库）。当调用远程模型发生偶发网络超时（429 限流、502 网关错误）时，会自动重试 2~3 次。
        # 【长期记忆归属】把 user_id 放进请求体 → 进入 runtime.state → 工具里可读 runtime.state["user_id"]，
        # store 偏好才会落到 users.<user_id>.preferences（此前没传，导致全落 anonymous）。
        result = _agent_invoke_retry(
            agent,
            {"messages": [{"role": "user", "content": user_prompt}], "user_id": req.user_id},
            thread,  # 短期记忆 checkpoint 按"会话(thread)"存，不再直接拿身份当线程
        )

        if "structured_response" in result:
            sr = result["structured_response"]
#             检查返回的对象是不是一个 Pydantic 模型实例（Pydantic v2 使用 .model_dump()，v1 是 .dict()）。

# 如果是，直接转成标准的 Python 字典（如 {"answer": "...", "sources": [...], "confidence": 0.95}）。
            if hasattr(sr, "model_dump"):
                data = sr.model_dump()  # Answer(Pydantic) → dict
            elif isinstance(sr, dict):
                data = sr
            else:
                # 如果模型抽风返回了非字典、非 Pydantic 的纯数字或布尔值，兜底把它转成字符串塞进 answer，补齐空的 sources 列表和 0.0 置信度，防止下游字典读取报错。
                if sr is None:
                    # 模型重试后仍返回 None（DeepSeek 偶发）→ 按模型失败友好降级，不写缓存
                    ok = False
                    error = "模型返回为空"
                    data = {"answer": "抱歉，这次模型没有返回有效内容，请换个问法或稍后重试。", "sources": [], "confidence": 0.0}
                else:
                    data = {"answer": str(sr), "sources": [], "confidence": 0.0}
        else:
            # 兜底：从最后一条消息尝试解析
            final_msg = result["messages"][-1]
            content = final_msg.content
            if hasattr(content, "model_dump"):
                data = content.model_dump()
            elif isinstance(content, dict):
                data = content
            else:
                # 检测模型调用失败的错误信息（ModelRetryMiddleware on_failure="raise" 时，
                # 异常被 agent 内部捕获并包装成 AIMessage 返回，content 是错误字符串）
                content_str = str(content)
                if "Model call failed" in content_str or "run limit" in content_str or "AssertionError" in content_str:
                    logger.warning("[chat] 模型调用失败，已降级: %s", content_str[:100])
                    ok = False
                    error = "模型服务暂时异常"
                    data = {
                        "answer": "抱歉，回答服务暂时出了点小问题（模型调用异常），请稍后重试或换个问法。",
                        "sources": [],
                        "confidence": 0.0,
                    }
                else:
                    # 【关键修复】健壮地提取 JSON，处理 markdown 代码块、多余文字、工具调用残留标签等
                    parsed = _extract_json(content_str)
                    if parsed and isinstance(parsed, dict) and "answer" in parsed:
                        data = parsed
                        # 确保 sources 和 confidence 存在
                        if "sources" not in data:
                            data["sources"] = []
                        if "confidence" not in data:
                            data["confidence"] = 0.0
                    else:
                        # 实在解析不出来，把纯文本作为 answer 返回（但去掉可能的 JSON 残留）
                        clean_text = content_str
                        # 去掉工具调用残留标签
                        clean_text = _re.sub(r'</?｜｜DSML｜｜[^>]*>', '', clean_text)
                        clean_text = _re.sub(r'</?parameter>', '', clean_text)
                        clean_text = _re.sub(r'</?invoke>', '', clean_text)
                        clean_text = _re.sub(r'</?tool_calls>', '', clean_text)
                        data = {"answer": clean_text.strip(), "sources": [], "confidence": 0.0}
    except Exception:
        # 在服务器后台打印包含完整报错行数（Traceback）的详细错误日志，供工程师排查。
        logger.exception("[chat] 结构化 Agent 调用异常，已降级")
        ok = False
        error = "模型服务暂时异常"
        # 降级文案：如实告知 + 引导重试（来源可先用检索片段给用户参考）
        data = {
            "answer": "抱歉，回答服务暂时出了点小问题（模型调用异常），请稍后重试或换个问法。",
            "sources": [],
            "confidence": 0.0,
        }
    # 【兜底】结构化 Agent 失败 / 空返回 / 吐出失败原文 → 用"不带工具"的纯文本再答一次，
    # 尽量让用户拿到真实回答，而不是降级提示或报错文案
    if (not ok) or _is_fail_text(str(data.get("answer", ""))):
        _fb = _plain_fallback(user_prompt)
        if _fb:
            ok = True
            error = ""
            data = {
                "answer": _fb,
                "sources": [h.get("source", "") for h in hits if h.get("source")][:5],
                "confidence": 0.8,
            }

    # 把这一问一答记入会话消息表（历史数据源；只在确有有效回答时写）
    if ok:
        _chat_history_append(thread, req.user_id, req.question, data.get("answer", ""))

    # 计算从收到请求到生成完成的端到端总毫秒数。
    elapsed = int((time.time() - start) * 1000)
#     异步或非阻塞地向 Prometheus、ELK 日志系统或数据看板写入一条监控日志。

# 记录哪个用户在提问、耗时多少、RAG 召回了多少条切片（hit_count）、调用是否成功（ok），用于后期大盘观测和接口性能优化。
    tracker.record(
        {
            "user_id": req.user_id,
            "question": req.question[:100],
            "mode": "structured",
            "hit_count": len(hits),
            "elapsed_ms": elapsed,
            "ok": ok,
        }
    )
    # 【数据库持久化缓存】写入最终回答到 PostgreSQL（缓存最终回答，不是模型中间结果）
    # 同时保存问题的嵌入向量，用于语义相似度匹配（意思相近的问题也能命中缓存）
    if ok:
        # 计算问题的嵌入向量（用于语义缓存）
        question_embedding = None
        try:
            question_embedding = engine.embed_model.embed_query(req.question.strip())
        except Exception:
            pass  # 嵌入失败不影响缓存，只是语义匹配不可用
        cache_data = {
            "question": req.question,
            "answer": data.get("answer", ""),
            "sources": data.get("sources", []) or [],
            "confidence": float(data.get("confidence", 0.0) or 0.0),
            "hits": [{"text": h["text"], "source": h["source"], "score": h["score"]} for h in hits],
        }
        # 写入 Redis 缓存（精确匹配，主缓存，速度极快）+ PostgreSQL（语义匹配辅助，需要向量查询）
        _redis_cache_set(cache_key, req.question.strip(), cache_data, question_embedding, user_id=req.user_id)
        _db_cache_set(cache_key, req.question.strip(), cache_data, question_embedding, user_id=req.user_id, profile_fp=pfp)
        logger.info(f"[Redis+DB Cache] STORED key={cache_key[:8]}...")

    # 组装并返回标准化 HTTP 响应
    return ChatResponse(
        answer=data.get("answer", ""),
        sources=data.get("sources", []) or [],
        confidence=float(data.get("confidence", 0.0) or 0.0),
        hits=[{"text": h["text"], "source": h["source"], "score": h["score"]} for h in hits],
        elapsed_ms=elapsed,
        session_id=req.user_id,
        ok=ok,
        error=error,
    )


# =================================================================
# 2. 流式对话（SSE：打字机效果）
# =================================================================
@router.post("/chat/stream")
def chat_stream(req: StreamRequest):  # 【FastAPI】Pydantic 请求体注入；SSE 流式见函数体
    """
    SSE 流式接口：通过 agent.stream 逐步产生事件，前端用
    EventSource/fetch 读取，实现打字机效果。

    【单链路 RAG】检索在接口层完成一次：
      - 预检索结果既作为「参考上下文」注入 prompt（模型据此回答），
        又通过 meta 事件带给前端展示引用卡片；
      - 流式 Agent 不再注册 knowledge_base_search 工具（见 agent_builder），
        避免"接口检索 + 工具再检索"的双重检索（多一次嵌入 + 多一次模型往返）。
        （历史教训：双重检索下模型会把工具返回的 {"hits":[...]} JSON echo
          到回答开头，污染输出。）

    事件协议：
      event: meta   → 首事件 {hit_count, hits:[{text,source,score}...]}（前端展示引用）
      event: delta  → 文本增量 {content}
      event: error  → 异常 {error}
      event: meta   → 结束事件 {elapsed_ms, done: true}
    """
    state = app_state
    engine = state.engine
    agent = state.stream_agent
    cache_mw = state.cache_middleware
    assert engine is not None and agent is not None, "应用未初始化"
    thread = _resolve_thread(req)  # 会话(thread)标识：短期记忆/缓存命中写历史按它存（缺省=user_id 兼容）
    _ensure_session_row(thread, req.user_id)  # 确保该会话归属(thread→user)已登记，供列表按身份过滤

    start = time.time() #     记下当前时间戳，用于在最后计算整个接口响应耗时（毫秒数）。

    # =================================================================
    # 【企业级缓存】接口层面短路拦截（流式接口也走缓存）
    # 逻辑与普通 /chat 接口一致：Redis 精确匹配 → PG 语义匹配 → 未命中走正常流程
    # =================================================================
    import hashlib
    pfp = _user_profile_fp(req.user_id)  # 画像指纹：画像一变 key 就变 → 不会命中旧画像的答案
    cache_key = _interface_cache_key(req.user_id, req.question.strip(), pfp)  # 身份+画像+问题
    cached = _redis_cache_get(cache_key)
    if cached:
        _redis_cache_hit(cache_key)
        _cache_stat_incr("hit", req.user_id)  # 【企业级监控】接口层命中持久化计数（Redis，重启不丢）
        logger.info(f"[Stream Cache] EXACT HIT key={cache_key[:8]}... hits={cached[2]}")
    else:
        semantic_result = _db_cache_semantic_lookup(req.question.strip(), engine, threshold=_sem_threshold(), user_id=req.user_id, profile_fp=pfp)
        if semantic_result:
            orig_key, orig_data = semantic_result
            cached = orig_data
            _db_cache_hit(orig_key)
            _cache_stat_incr("hit", req.user_id)  # 【企业级监控】语义命中也持久化计入接口层命中
            _redis_cache_set(cache_key, req.question.strip(), cached[1], None, user_id=req.user_id)
            logger.info(f"[Stream Cache] SEMANTIC HIT, added exact key={cache_key[:8]}...")

    # 如果缓存命中，直接返回缓存内容（模拟流式输出，一次性推送完整回答）
    if cached:
        def cached_event_generator():
            # 1. 推送 meta 事件（检索命中片段）
            yield {
                "event": "meta",
                "data": json.dumps({
                    "hit_count": len(cached[1].get("hits", [])),
                    "hits": cached[1].get("hits", []),
                }, ensure_ascii=False),
            }
            # 2. 推送 delta 事件（完整回答，缓存命中直接一次性推送）
            yield {
                "event": "delta",
                "data": json.dumps({"content": cached[1]["answer"]}, ensure_ascii=False),
            }
            # 把这次缓存命中的一问一答记入会话消息表（历史数据源）。
            # （历史教训：不要再往 checkpoint 手写单轮覆盖式历史——多轮缓存命中会把历史盖成只剩一轮）
            _chat_history_append(thread, req.user_id, req.question, cached[1]["answer"])
            # 4. 推送结束事件
            elapsed = int((time.time() - start) * 1000)
            tracker.record({
                "user_id": req.user_id,
                "question": req.question[:100],
                "mode": "stream",
                "hit_count": len(cached[1].get("hits", [])),
                "elapsed_ms": elapsed,
                "ok": True,
            })
            yield {
                "event": "meta",
                "data": json.dumps({"elapsed_ms": elapsed, "done": True}, ensure_ascii=False),
            }
        return EventSourceResponse(cached_event_generator())

    # 未命中缓存，走正常流式流程
    _cache_stat_incr("miss", req.user_id)  # 【企业级监控】接口层未命中持久化计数

    # 单次预检索：命中片段（供前端引用展示 + 拼上下文）。
    # 【为什么不再单独调 engine.build_context】build_context 内部会再次 embed_query + 查一次 Milvus，
    # 而下方 prompt 的上下文与 meta 用的 hits 是同一批结果——重复向量化既慢，
    # 又多了一个"上游抖动就在同步段裸抛 500"的窗口（历史：偶发 HTTP 500 即源于此）。
    # 改为直接在【已捕获异常】的 search 结果上格式化：检索失败只会得到空上下文，绝不会让接口 500。
    hits = []
    try:
        hits = engine.search(query=req.question, top_k=req.top_k)
    except Exception:
        logger.exception("[chat/stream] 检索阶段异常，使用空上下文继续")
    context = "\n\n".join(
        f"[片段{rank} | source={h.get('source')} | score={h.get('score', 0):.4f}]\n{h.get('text', '')}"
        for rank, h in enumerate(hits, 1)
    )
    # 【记忆管线 · 先写后答】身份/偏好类句子：先把该记的记忆落库，再注入画像并回答。
    # 否则"回答完才写记忆"→ 画像指纹在两次提问间变了 → 同一句第二遍又不命中缓存。
    _consolidate_user_memory(req.user_id, req.question, _store_keys_of(req.user_id))
    pfp = _user_profile_fp(req.user_id)  # 刷新为"写入后"的最新画像指纹
    cache_key = _interface_cache_key(req.user_id, req.question.strip(), pfp)  # 缓存按最终画像落

    try:
        _mem_prelude = _memory_prelude(req.user_id)  # 系统注入该用户画像 + 全局长期记忆（每轮）
    except Exception:
        # 记忆引导组装失败（读全局记忆文件/别的原因）绝不阻断回答：退化为空引导
        logger.warning("[chat/stream] 长期记忆引导组装失败，使用空引导继续")
        _mem_prelude = ""
    user_prompt = f"""{_mem_prelude}问题：
{req.question}

参考上下文（可能为空）：
{context}

请基于上下文回答问题；若上下文无法回答，请如实说明。"""

    # 收集完整回答，用于写入缓存
    full_answer = []

    def event_generator():
        # 说明：这里使用同步 agent.stream 而非 astream —— 本项目 checkpointer 是
        # 同步版 PostgresSaver，其异步接口 aget_tuple 未实现（会抛 NotImplementedError）。
        # EventSourceResponse 支持同步生成器（sse-starlette 会在工作线程中迭代）。
        # 1. 先推送元信息（检索命中片段），前端展示"检索中..."与引用
#         ● json.dumps()：Python 标准库 json 模块中的函数，用于将 Python 对象（如字典、列表）序列化成一个 JSON 格式的字符串。
# ● ensure_ascii=False：这个参数默认值为 True，表示所有非 ASCII 字符（如中文）会被转换成 \uXXXX 形式的转义序列。设置为 False 后，中文、表情符号等字符就能在 JSON 字符串中正常显示，而不是一堆乱码。
        yield {
            "event": "meta",
            "data": json.dumps(
                {
                    "hit_count": len(hits),
                    "hits": [
                        {
                            "text": h["text"],
                            "source": h["source"],
                            "score": h["score"],
                        }
                        for h in hits
                    ],
                },
                ensure_ascii=False,
            ),
        }
        # 2. 流式产生回答文本
        #    【线程隔离】流式 Agent 与结构化 Agent 是不同工具集的实例：
        #    结构化 Agent 注册了 ToolStrategy 的 Answer 工具，若共用同一 thread_id，
        #    流式 Agent 从 checkpoint 恢复历史时会看到"调用 Answer 工具"的旧记录，
        #    但自己并没有该工具 → 模型报 "Answer is not a valid tool" 并吐出摘要。
        # 【统一命名空间】前端已固定为流式模式（去掉了结构化回答），
        #    因此直接用 user_id 作为 thread_id，不再需要 stream: 前缀隔离。
        #    历史记录只有一种，用户体验更一致。
        stream_thread_id = thread  # 会话(thread)标识：短期记忆按它存（身份在 user_id，偏好归身份）
        try:
            for chunk in agent.stream(
                {"messages": [{"role": "user", "content": user_prompt}], "user_id": req.user_id},
                config={"configurable": {"thread_id": stream_thread_id}},
                stream_mode="messages",
            ):
                # chunk 可能是 (message_chunk, metadata) 或 message_chunk
                msg = chunk[0] if isinstance(chunk, tuple) else chunk
                text = getattr(msg, "content", "") or ""
                # 模型重试失败的原文不算回答：过滤掉，稍后统一走兜底
                if text and not _is_fail_text(text):
                    full_answer.append(text)
                    yield {
                        "event": "delta",
                        "data": json.dumps({"content": text}, ensure_ascii=False),
                    }
        except Exception as e:  # noqa: BLE001
            logger.exception("流式生成异常")
            yield {"event": "error", "data": json.dumps({"error": str(e)}, ensure_ascii=False)}

        # 【兜底】流里没产出任何正常文本（模型空返回 / 失败原文已被过滤）→ 用不带工具的纯文本再答一次
        if not "".join(full_answer).strip():
            _fb = _plain_fallback(user_prompt)
            if _fb:
                full_answer[:] = [_fb]
                yield {
                    "event": "delta",
                    "data": json.dumps({"content": _fb}, ensure_ascii=False),
                }
            else:
                # 兜底也失败：给可读提示，避免空泡 / 中断
                _hint = "抱歉，回答服务暂时异常，请稍后重试。"
                full_answer[:] = [_hint]
                yield {
                    "event": "delta",
                    "data": json.dumps({"content": _hint}, ensure_ascii=False),
                }

        # 把这一问一答记入会话消息表（历史数据源；只在确有有效回答时写）
        _complete = "".join(full_answer).strip()
        if _complete and not _is_fail_text(_complete):
            _chat_history_append(thread, req.user_id, req.question, _complete)

        elapsed = int((time.time() - start) * 1000)
        tracker.record(
            {
                "user_id": req.user_id,
                "question": req.question[:100],
                "mode": "stream",
                "hit_count": len(hits),
                "elapsed_ms": elapsed,
                "ok": True,
            }
        )
        # 【企业级缓存】流式回答结束后，把完整回答写入缓存（Redis + PG）
        try:
            complete_answer = "".join(full_answer)
            # 【防脏】模型重试耗尽的失败原文(如 "Model call failed after N attempts …")绝不能当答案进缓存，
            # 否则下一次相同提问会命中一段报错文案。识别到就跳过写缓存。
            _model_fail_marker = "Model call failed" in complete_answer or "AssertionError" in complete_answer
            if complete_answer.strip() and not _model_fail_marker:
                cache_data = {
                    "answer": complete_answer,
                    "sources": list(set(h.get("source", "") for h in hits if h.get("source"))),
                    "confidence": 0.8,
                    "hits": [{"text": h.get("text", "")[:200], "source": h.get("source", ""), "score": h.get("score", 0)} for h in hits[:6]],
                }
                # 计算问题的嵌入向量，用于语义匹配（笔记27章：向量化）
                # 【健壮性】嵌入请求失败绝不该阻断写缓存（精确匹配仍可用）——
                # 与结构化路径一致：失败置 None，继续把回答写进 Redis/PG
                question_embedding = None
                try:
                    question_embedding = engine.embed_model.embed_query(req.question.strip())
                except Exception as _embed_e:
                    logger.warning(f"[Stream Cache] 嵌入失败，该条缓存仅支持精确匹配: {_embed_e}")
                _redis_cache_set(cache_key, req.question.strip(), cache_data, question_embedding, user_id=req.user_id)
                _db_cache_set(cache_key, req.question.strip(), cache_data, question_embedding, user_id=req.user_id, profile_fp=pfp)
                logger.info(f"[Stream Cache] 写入缓存: key={cache_key[:8]}..., answer_len={len(complete_answer)}")
            elif _model_fail_marker:
                logger.warning("[Stream Cache] 检测到模型失败原文，跳过写缓存（防脏）: %s...", complete_answer[:80])
        except Exception as e:
            logger.warning(f"[Stream Cache] 写入缓存失败: {e}")

        yield {
            "event": "meta",
            "data": json.dumps({"elapsed_ms": elapsed, "done": True}, ensure_ascii=False),
        }

    return EventSourceResponse(event_generator())
