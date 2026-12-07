# -*- coding: utf-8 -*-
"""
================================================================
middleware/cache.py —— 自定义中间件：响应缓存（命中缓存短路）
================================================================
【笔记对应】(重点)自定义中间件 → Wrap-style hooks 用法 → 场景2：响应缓存
  核心原理（笔记原文要点）：
    Wrap 风格钩子拥有对执行链路的"生杀大权"：
      1. 如果缓存命中，直接 return 历史结果，彻底跳过 handler(request)
         —— 不消耗 Token、0 延迟（短路机制 Short-circuit）；
      2. 如果缓存未命中，才显式执行 handler(request) 调起真实大模型，
         并将结果写入缓存字典。

【笔记写法 vs 本项目写法】
  笔记基于【装饰器】实现：@wrap_model_call 包在闭包工厂 create_hook() 里。
  本项目基于【类】实现：AuditMiddleware 已验证——新版 LangChain 中
  Wrap-style 钩子必须使用基类约定的裸方法名 wrap_model_call / wrap_tool_call，
  装饰器 + 下划线命名可能导致钩子不触发。故本中间件用类方法实现，
  语义与笔记完全一致（缓存 key = 消息 + 系统提示 的 MD5）。

【FastAPI】本文件为纯 LangChain 中间件，与 FastAPI 无关；
  由 app/api 层通过 agent 间接驱动。
================================================================
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from collections import OrderedDict
from typing import Any, Callable

from langchain.agents.middleware import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
)

from app import config

# 模块级日志（清缓存等类方法也打日志）
logger = logging.getLogger("rag_agent.cache")
# 缓存统计滚动窗口(秒)：与 CACHE_TTL_SECONDS(1h) 对齐，保证"命中率口径"跟随缓存存活窗口
_STAT_WINDOW = 3600


# =================================================================
# 【语义簇监控】缓存统计聚合纯函数
#   (企业级缓存监控：统计单元从"存储 key/问法"提升为"一份答案/语义簇")
# =================================================================
def cluster_signature(answer: str) -> str:
    """【语义簇监控】答案内容指纹：同一份答案的 MD5 前 12 位。
    缓存监控以"一份答案"为统计单元，而非存储 key：同义问题（如
    "学校地址在哪里？" / "学校在哪里？"）命中同一份 answer，
    归并到同一个语义簇，命中次数累加，避免面板误读为"没命中"。"""
    return hashlib.md5((answer or "").strip().encode("utf-8")).hexdigest()[:12]


def semantic_threshold_effective() -> float:
    """返回当前生效的"语义缓存命中阈值"。

    【优先级】Redis 运行时覆盖(rag_cache_cfg:semantic_threshold) > .env(CACHE_SEMANTIC_THRESHOLD)。
    设计（企业级 runtime tunable）：
      - .env 提供默认值/基线；
      - 页面可在监控台热调并写入 Redis（持久化，后端重启不丢）；
      - 要还原默认，页面调回或删除该 Redis key 即可。
    """
    try:
        import redis as _redis
        from app import config as app_config
        r = _redis.Redis(
            host=app_config.REDIS_HOST, port=app_config.REDIS_PORT,
            password=app_config.REDIS_PASSWORD, db=app_config.REDIS_DB,
            decode_responses=True, socket_connect_timeout=5,
        )
        v = r.get(app_config.REDIS_CFG_PREFIX + "semantic_threshold")
        if v:
            f = float(v)
            if 0.0 <= f <= 1.0:
                return f
    except Exception:
        pass
    from app import config as app_config
    return float(app_config.CACHE_SEMANTIC_THRESHOLD)


def set_semantic_threshold(value: float) -> float:
    """把语义缓存命中阈值写入 Redis 运行时覆盖；返回生效值。非法值抛 ValueError。"""
    v = float(value)
    if not (0.0 <= v <= 1.0):
        raise ValueError("语义缓存阈值必须在 0~1 之间")
    import redis as _redis
    from app import config as app_config
    r = _redis.Redis(
        host=app_config.REDIS_HOST, port=app_config.REDIS_PORT,
        password=app_config.REDIS_PASSWORD, db=app_config.REDIS_DB,
        decode_responses=True, socket_connect_timeout=5,
    )
    r.set(app_config.REDIS_CFG_PREFIX + "semantic_threshold", str(v))
    return v


def cleanup_expired_cache_entries(ttl_hours: int = 1) -> int:
    """物理删除 PG cache_entries 里已过期的语义缓存行，返回删除行数。

    【为什么要清】cache_entries 表没有"过期自动删除"机制：
      - 语义查找 / 监控展示都按 created_at 过滤最近 1 小时内（看不见过期行）；
      - 但过期行会一直躺在表里（"幽灵行"），问法一多就持续累积。
    在【后端启动】时轻量调用一次即可（行数小、开销可忽略），把超 TTL 的行物理清掉。
    """
    try:
        import psycopg
        from app import config as app_config
        conn = psycopg.connect(app_config.DB_URL, connect_timeout=5)
        cur = conn.cursor()
        # created_at 为 timestamp 无时区(存墙上时间) → 与 LOCALTIMESTAMP 比较；make_interval 便于传参
        cur.execute(
            "DELETE FROM cache_entries WHERE created_at < LOCALTIMESTAMP - make_interval(hours => %s)",
            (ttl_hours,),
        )
        n = cur.rowcount
        conn.commit()
        cur.close()
        conn.close()
        if n:
            logger.info("[cache-cleanup] 已清理过期语义缓存行 %s 条", n)
        return n
    except Exception as e:  # noqa: BLE001
        logger.warning("[cache-cleanup] 清理失败: %s", e)
        return 0


def aggregate_cache_clusters(redis_entries: list[dict], pg_rows: list[dict], pg_now: float = 0.0) -> list[dict]:
    """【语义簇监控】把 Redis 精确 key 与 PG cache_entries 本体按 answer 内容归并为簇。

    为什么能求和（Redis.hit 与 PG.hit 不重叠）：
      - 精确命中（Redis）：只调 _redis_cache_hit → 记在该 Redis key 上；
      - 语义命中（另一问法命中 PG 本体）：只调 _db_cache_hit → 记在 PG 行上。
      同一条首次生成的缓存会同时落 Redis 与 PG（key 相同），但两套计数
      源自不同命中事件，相加 = 该份答案被复用的总次数，不会重复计一次请求。

    【时间基准统一】PG(cache_entries) 的 created_at/updated_at 用的是远端数据库时钟，
    与本机(Redis 用 time.time())可能差数小时。传入 pg_now = 远端 DB 的
    EXTRACT(EPOCH FROM now())，函数据此把 PG 时间归一化到本机时钟再参与
    min/max，避免"纯 PG 记录"的存入/剩余/最近命中跑到未来或异常。

    参数:
      redis_entries: scan 出的每条 {key, question, answer, hit_count, created_at, last_hit_at}
      pg_rows:       cache_entries 每条 {cache_key, question, answer, hit_count,
                                         created_at, updated_at, has_embedding}
      pg_now:        远端数据库 now() 的 epoch 秒；>0 时用于把 PG 时间归一化到本机时钟。
    返回: 按 total_hit 降序的 cluster 列表：
      {sig, representative, answer_preview, total_hit, pg_hit, redis_hit, storage,
       stored_at, age_seconds, last_hit_at,
       aliases:[{question, exact_hit, source_hit, is_source, last_hit_at}], redis_keys:[key短8]}
    """
    # PG 时钟与本机时钟偏差：pg_now(远端) - time.time()(本机)；PG 时间戳减去该偏差即回到本机基准
    clock_skew = (pg_now - time.time()) if pg_now and pg_now > 0 else 0.0

    groups: dict[str, dict] = {}

    def _touch(q: str, answer: str, hit: int, kind: str, ts: float, last_ts: float = 0.0,
               key: str = "", is_source: bool = False):
        sig = cluster_signature(answer)
        g = groups.setdefault(sig, {
            "sig": sig, "representative": "", "answer_preview": (answer or "").strip()[:80],
            "total_hit": 0, "pg_hit": 0, "redis_hit": 0,
            "created_at": ts, "last_hit_at": 0.0,
            "aliases": [], "redis_keys": [], "has_pg": False, "has_redis": False,
        })
        if kind == "redis" and key and key[:8] not in g["redis_keys"]:
            g["redis_keys"].append(key[:8])
        g["total_hit"] += hit
        if kind == "pg":
            g["pg_hit"] += hit
            g["has_pg"] = True
        else:
            g["redis_hit"] += hit
            g["has_redis"] = True
        g["created_at"] = min(g["created_at"], ts)
        g["last_hit_at"] = max(g["last_hit_at"], last_ts or ts)
        # 同一问法去重：redis(key) 精确命中记 exact，pg(同文本本体) 复用记 source；
        # is_source 标记"本问法行是母答案记录"(供前端区分展示)
        for a in g["aliases"]:
            if a["question"] == q:
                a["exact_hit"] += hit if kind == "redis" else 0
                a["source_hit"] += hit if kind == "pg" else 0
                if is_source:
                    a["is_source"] = True
                a["last_hit_at"] = max(a["last_hit_at"], last_ts or ts)
                return
        g["aliases"].append({
            "question": q, "exact_hit": hit if kind == "redis" else 0,
            "source_hit": hit if kind == "pg" else 0,
            "is_source": bool(is_source), "last_hit_at": last_ts or ts,
        })

    for e in redis_entries:
        _created = float(e.get("created_at") or 0)
        _last = float(e.get("last_hit_at") or _created)
        _touch(e["question"], e["answer"], int(e.get("hit_count", 0) or 0), "redis",
               _created, last_ts=_last, key=e.get("key", ""))
    for p in pg_rows:
        # PG 时间归一化到本机时钟（扣除远端 DB 与本机的时钟差），保证与 Redis 同一时间基准
        _pg_created = float(p.get("created_at") or 0) - clock_skew
        _pg_last = float(p.get("updated_at") or p.get("created_at") or 0) - clock_skew
        _touch(p["question"], p["answer"], int(p.get("hit_count", 0) or 0), "pg",
               _pg_created, last_ts=_pg_last, is_source=True)

    out = []
    now_local = time.time()
    for sig, g in groups.items():
        g["pg_hit"] = int(g["pg_hit"])
        g["redis_hit"] = int(g["redis_hit"])
        g["total_hit"] = int(g["total_hit"])
        g["storage"] = ("PG+Redis" if g["has_pg"] and g["has_redis"]
                        else "PG" if g["has_pg"] else "Redis")
        g["representative"] = g["aliases"][0]["question"] if g["aliases"] else "(未知)"
        # age 在本机基准下计算（PG 时间已归一化）
        g["stored_at"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(g["created_at"])) if g["created_at"] else ""
        g["age_seconds"] = int(max(0, now_local - g["created_at"])) if g["created_at"] else 0
        g["last_hit_at"] = (time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(g["last_hit_at"]))
                            if g["last_hit_at"] else "")
        for a in g["aliases"]:
            a["last_hit_at"] = (time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(a["last_hit_at"]))
                                if a["last_hit_at"] else "")
        # 命中总数最高者为代表问题（更符合"这份答案被问得最多的问法"）
        g["representative"] = max(g["aliases"], key=lambda a: a["exact_hit"] + a["source_hit"])["question"]
        out.append(g)
    out.sort(key=lambda c: (-c["total_hit"], -c["age_seconds"]))
    return out


class CacheMiddleware(AgentMiddleware):
    """
    响应缓存中间件（Wrap-style 短路拦截）。

    生命周期（洋葱模型）：
      Audit(最外) → 【本 Cache】→ 配额守卫 → 重试/限流 → ... → 真实模型
      - 缓存命中：本中间件直接 return，内层（配额/限流/真实模型）不执行，
        因此缓存命中【不消耗】模型调用配额，也不产生任何 Token 费用；
      - 缓存未命中：放行 handler(request) 调真实模型，并把响应存入缓存。
      外层审计仍会记录一条耗时极小的 model 日志（可解读为"缓存命中"）。
    """

    def __init__(
        self,
        # max_entries（最大缓存条目数 / 容量上限）
        # 知识点：内存保护与容量淘汰阈值。
        # 含义：缓存池最多能存多少条问答记录（例如 1000 条）。
        # 为什么需要它：如果不做限制，随着用户不断提问，内存字典会无限膨胀，最终导致 Python 进程触发 OOM（Out of Memory，内存耗尽崩溃）。
        # 生效机制：当缓存里的条目数超过这个值时，触发淘汰策略，剔除最不常用的记录。
        max_entries: int = config.CACHE_MAX_ENTRIES,
        # 知识点：缓存有效期与数据时效性。
        # 含义：每一条缓存数据能活多少秒（例如 3600 秒即 1 小时）。
        # 为什么需要它：防止“脏数据/过时回答”永久驻留。例如学校校历、放假安排、天气更新后，如果缓存不过期，用户问同一句话永远拿到去年的旧答案。
        # 生效机制：每次读取缓存时对比时间戳；如果存入时间距今已经超过了 ttl_seconds，说明已经失效，主动将其清除。
        ttl_seconds: int = config.CACHE_TTL_SECONDS,
    ) -> None:
        super().__init__()
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        # OrderedDict + move_to_end 实现 LRU（最近使用放末尾，淘汰最旧）
        # key: 请求指纹 MD5  →  value: (存入时间戳, ModelResponse)
        # Python 内置的 collections.OrderedDict 是一个保持插入顺序的有序字典，其底层基于“哈希表 + 双向链表”。它的两个关键方法的时间复杂度都是 $O(1)$：move_to_end(key)：把某个 key 瞬间移到链表的最末尾。popitem(last=False)：瞬间弹出链表最头部（最左侧）的元素。
        # 核心逻辑：被访问/刚写入 $\rightarrow$ 调用 move_to_end(key) 放到最右侧末尾（标为“最新使用”）。超出上限 $\rightarrow$ popitem(last=False) 从最左端丢掉（淘汰“最久没被使用”的）。数据结构设计：Key 是一个由 Prompt 计算出的 MD5 字符串。Value 是一个元组 (time.time(), ModelResponse)，把写入时的时间戳和模型的回复对象绑在一起存起来，供后续核对是否过期。
        self._cache: "OrderedDict[str, tuple[float, ModelResponse, int]]" = OrderedDict()  # (存入时间, 响应, 命中次数)
        # 命中/未命中计数（监控台展示缓存效果）
        self.hit_count = 0
        self.miss_count = 0
        # 【接口层面缓存统计】Redis 缓存的命中/未命中次数（企业级监控指标）
        # 与上面的 hit_count/miss_count 区别：上面是中间件层面（模型调用前），这里是接口层面（最终回答缓存）
        self.interface_hit_count = 0
        self.interface_miss_count = 0
        # key → 问题摘要映射（监控台表格展示"缓存的是什么问题"）
        self._question_map: dict[str, str] = {}

    # ==================== 工具方法 ====================
    def _build_cache_key(self, request: ModelRequest) -> str:
        """
        构建请求特征指纹（Cache Key）。

        【笔记步骤 1】提取消息历史 + 系统设定，序列化后 MD5。
          只有当"上文环境完全相同 + 系统提示词完全相同 + 当前问题完全相同"
          时 MD5 才一致，保证缓存答案精准无误。

        【项目优化】原笔记设计基于完整消息历史，但多轮对话后消息历史会变化，
          导致同样的问题也无法命中缓存。改为只基于【最后一条用户消息】+ 系统提示词，
          这样问同样的问题就能命中缓存（符合"第二次更快"的用户预期）。
          如需严格按笔记原文（完整历史），把下面 last_only 改为 False。
          若拿全部历史（last_only = False）：
            只要用户前面聊了别的话题，整个消息列表的内容就不同，算出的 MD5 就完全变了。导致用户哪怕问了完全相同的“图书馆几点开门”，也永远命中不了缓存。
            只拿最后一条提问 + 系统提示（last_only = True）：
            代码用 reversed(request.messages) 倒序找到最后一条用户输入的 HumanMessage。
            只要用户的问题相同、系统提示词相同，就能立刻命中缓存，贴合实际问答场景。
        """
        # 【关键修复(2026-09-07)】必须用【完整消息历史】做缓存 key（笔记原文做法）。
        # 原因：若只取"最后一条用户消息"，会调工具的 Agent 在"工具步骤之后的下一次模型调用"
        # 仍命中同一 key，被缓存用"旧的最终回答"顶掉 → 模型决策与工具历史错位，agent 可能
        # 陷入"每步都命中缓存、不结束"的循环（现象：接口一直转圈、日志 [Cache] HIT 反复刷）。
        # 完整历史下每个 step 的消息列表都不同（含工具结果），天然不会互相顶；相同问题的
        # 二次命中仍由"接口层 Redis/PG 缓存"负责（那里按 user+问题精确/语义命中，更快更安全）。
        last_only = False  # False=完整消息历史（笔记原文，正确）；True=只取最后一条用户问题（勿开）
        if last_only and request.messages:
            # 只取最后一条 HumanMessage 的内容作为缓存 key
            last_user = next(
                (m for m in reversed(request.messages) if m.type == "human"),
                request.messages[-1],
            )
            payload = {
                "last_question": str(last_user.content).strip(),
            }
        else:
            payload = {
                "messages": [str(m.content) for m in request.messages],
            }
        return hashlib.md5(
            json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()

    def _get_cached(self, key: str) -> ModelResponse | None:
        """按 key 取缓存；同时做 TTL 过期判断与 LRU 刷新。"""
        item = self._cache.get(key)
        if item is None:
            return None
        ts, resp, hit_count = item
        # TTL 过期 → 删除并视为未命中
        # 知识点：系统没有开启一个专门的后台线程每秒去扫全表（那样浪费 CPU）。而是在用户来查这条数据时，临时对比一次当前系统时间与存入时间。如果超时了，顺手删掉并返回 None（当做没命中）。
        # 如果没超时，立刻执行 self._cache.move_to_end(key)，把这条热点数据的优先级提到最前。
        if self.ttl_seconds and (time.time() - ts) > self.ttl_seconds:
            self._cache.pop(key, None)
            return None
        # 命中 → 命中次数+1，移到末尾（LRU：表示最近使用）
        self._cache[key] = (ts, resp, hit_count + 1)
        self._cache.move_to_end(key)
        return resp

    def _put_cached(self, key: str, resp: ModelResponse) -> None:
        """写入缓存；超限时淘汰最旧（LRU）。初始命中次数为0。ts（Timestamp，存入时间戳）  resp（Response，大模型的完整回复对象）      hit_count（Hit Count，命中/复用次数）

        如果是全新添加的 Key：self._cache[key] = ... 默认确实会直接排在字典的最末尾。

        如果是修改/覆盖已经存在的 Key：

        在 Python 标准字典中，如果一个 Key 已经存在，你给它重新赋值（更新），它在字典里的原本位置是不会改变的（仍然停留在以前插入的老位置）。

        这就会破坏 LRU 缓存的核心原则——刚被更新的数据属于“最新数据”，必须移到最右端（最末尾）。

        显式调用 self._cache.move_to_end(key)，可以确保无论这个 Key 是新来的还是旧的，都能百分之百被移动到最末尾，代表它当前具有最高热度。

        标准的 LRU（最近最少使用）队列是有严格方向的：

        最左端（头部）：存的是“最久没有被碰过、最冷门的数据”。

        最右端（末尾）：存的是“刚刚存入、刚刚命中、最热门的数据”。
        
        """
        self._cache[key] = (time.time(), resp, 0)
        self._cache.move_to_end(key)
        # 存入数据后，如果当前缓存条目数超出了前面设定的 max_entries，循环从最左端弹出最冷门的数据，直到长度合规。
        while len(self._cache) > self.max_entries:
            self._cache.popitem(last=False)

    # ==================== Wrap-style: 模型调用缓存短路 ====================
    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        """
        【笔记步骤 2/3/4】检查缓存 → 命中直接返回 / 未命中调真实模型并写缓存。

        - 命中：直接 return 缓存，不执行 handler(request)（短路，0 Token、0 延迟）；
        - 未命中：显式执行 handler(request) 发起真实模型请求，结果写入缓存。
        """
        import logging
        logger = logging.getLogger("rag_agent.cache")
        key = self._build_cache_key(request)

        # ---- 步骤 2：检查缓存（短路拦截）----
        cached = self._get_cached(key)
        if cached is not None:
            # 缓存命中：直接返回历史结果，跳过实际模型调用
            self.hit_count += 1
            logger.info(f"[Cache] HIT key={key[:8]}... entries={len(self._cache)} total_hits={self.hit_count}")
            return cached

        # ---- 步骤 3：缓存未命中，调用真实模型 ----
        self.miss_count += 1
        # 记录问题摘要（监控台表格展示）
        if last_only := True:  # 与 _build_cache_key 保持一致
            last_user = next(
                (m for m in reversed(request.messages) if m.type == "human"),
                None,
            )
            if last_user:
                q = str(last_user.content)
                # 【关键修复】提取用户原始问题，去掉"问题："前缀和"参考上下文"部分
                # 结构化链路会把检索上下文拼在问题后面，形如：
                #   "问题：介绍一下学校\n\n参考上下文（可能为空）：\n[片段1]..."
                # 这里只取"问题："之后、"参考上下文"之前的部分，监控台展示更清晰
                import re
                m = re.search(r'问题[：:]\s*(.*?)(?:\n\s*\n?参考上下文|$)', q, re.S)
                if m:
                    clean_q = m.group(1).strip()
                else:
                    clean_q = q
                self._question_map[key] = clean_q[:50] + ('...' if len(clean_q) > 50 else '')
        logger.info(f"[Cache] MISS key={key[:8]}... entries={len(self._cache)} total_miss={self.miss_count}")
        response = handler(request)

        # ---- 步骤 4：更新缓存池 ----
        # 【关键修复】只缓存最终回答，不缓存工具调用请求
        # 原因：Agent 会多次调用模型（先判断是否调工具，再生成最终回答），
        # 如果缓存了第一次的工具调用请求，第二次命中时会返回工具调用请求，
        # 导致 Agent 行为异常，回答不对。
        # 只有当 response.tool_calls 为空时，才是最终回答，才缓存。
        has_tool_calls = getattr(response, 'tool_calls', None)
        if not has_tool_calls:
            self._put_cached(key, response)
            logger.info(f"[Cache] STORED key={key[:8]}... entries={len(self._cache)}")
        else:
            logger.info(f"[Cache] SKIP tool_call key={key[:8]}... (不缓存工具调用请求)")
        return response

    # ==================== 接口层面缓存管理（Redis） ====================
    def delete_interface_cache(self, cache_key: str) -> bool:
        """删除单条 Redis 缓存（企业级缓存管理功能）。
        cache_key: 完整的 MD5 哈希值（不带前缀）
        返回：是否删除成功
        """
        try:
            import redis as _redis
            from app import config as app_config
            r = _redis.Redis(
                host=app_config.REDIS_HOST,
                port=app_config.REDIS_PORT,
                password=app_config.REDIS_PASSWORD,
                db=app_config.REDIS_DB,
                decode_responses=True,
                socket_connect_timeout=5,
            )
            full_key = app_config.REDIS_CACHE_PREFIX + cache_key
            result = r.delete(full_key)
            return result > 0
        except Exception:
            return False

    def clear_interface_cache(self) -> int:
        """清空全部接口层缓存（企业级缓存管理功能：Redis 精确 + PostgreSQL 语义）。
        返回：删除的条目总数（Redis key + PG 行 + 命中统计 key）

        【为什么 Redis 之外还要清 PG】语义簇监控(clusters) = Redis key + PG cache_entries
        归并展示；若只清 Redis，PG 里的语义缓存本体仍在，监控台仍会"删不干净"地展示簇。
        故"清空全部"必须两处都清，页面才真正归零。
        """
        deleted = 0
        # ---- 1) Redis：缓存条目 rag_cache:* + 命中统计 rag_cache_stat:* ----
        try:
            import redis as _redis
            from app import config as app_config
            r = _redis.Redis(
                host=app_config.REDIS_HOST,
                port=app_config.REDIS_PORT,
                password=app_config.REDIS_PASSWORD,
                db=app_config.REDIS_DB,
                decode_responses=True,
                socket_connect_timeout=5,
            )
            for _prefix in (app_config.REDIS_CACHE_PREFIX, app_config.REDIS_STAT_PREFIX):
                # SCAN 遍历并删除（避免 KEYS * 阻塞生产环境）
                cursor = 0
                while True:
                    cursor, keys = r.scan(cursor=cursor, match=_prefix + "*", count=100)
                    if keys:
                        deleted += r.delete(*keys)
                    if cursor == 0:
                        break
        except Exception as e:  # noqa: BLE001
            logger.warning("清 Redis 缓存失败: %s", e)
        # ---- 2) PostgreSQL：语义缓存本体 cache_entries ----
        try:
            import psycopg
            from app import config as app_config
            conn = psycopg.connect(app_config.DB_URL, connect_timeout=5)
            cur = conn.cursor()
            cur.execute("DELETE FROM cache_entries")
            deleted += cur.rowcount
            conn.commit()
            cur.close()
            conn.close()
        except Exception as e:  # noqa: BLE001
            logger.warning("清 PG 缓存失败: %s", e)
        # 重置统计计数（内存属性置零，与 Redis/PG 清空一致）
        self.interface_hit_count = 0
        self.interface_miss_count = 0
        return deleted

    def stats(self, user_id: str | None = None) -> dict[str, Any]:
        """缓存统计（供监控/调试）。
        返回：基本统计 + 命中/未命中计数 + 详细缓存条目列表（监控台表格展示）。
        user_id：可选。给定时，命中/未命中、缓存条目与语义簇都只统计该用户（"缓存跟着用户走"）。
        """
        items = []
        for k, (ts, _resp, hit_count) in self._cache.items():
            items.append({
                "key": k[:8] + '...',
                "question": self._question_map.get(k, '(未知)'),
                "stored_at": time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(ts)),
                "age_seconds": int(time.time() - ts),
                "hit_count": hit_count,  # 该缓存被命中的次数
            })
        # 【Redis 缓存统计】从 Redis 读取接口层面缓存统计（企业级标准，重启后不丢）
        # 【Redis 技术点】SCAN 迭代遍历 key（避免 KEYS * 阻塞生产环境），GET 获取值
        interface_items = []
        interface_hits = 0
        stat_hits = 0  # 【企业级】接口层命中累计（Redis 持久化，权威源）
        stat_miss = 0  # 【企业级】接口层未命中累计
        redis_entries: list[dict] = []  # 【语义簇监控】scan 出的全量 Redis 条目（含 answer/最近命中）
        try:
            import redis as _redis
            import json as _json
            from app import config as app_config
            r = _redis.Redis(
                host=app_config.REDIS_HOST,
                port=app_config.REDIS_PORT,
                password=app_config.REDIS_PASSWORD,
                db=app_config.REDIS_DB,
                decode_responses=True,
                socket_connect_timeout=5,
            )
            prefix = app_config.REDIS_CACHE_PREFIX
            # 【企业级】接口层命中/未命中从"最近 1 小时窗口"读取（ZSET 事件时间），
            # 与缓存 TTL 同窗口：缓存过期后其命中/未命中也滑出统计，避免"命中3但表格0"的口径错位。
            _sp = app_config.REDIS_STAT_PREFIX
            _now = time.time()
            _win = _now - _STAT_WINDOW

            def _count_user_evts(tag: str) -> int:
                """统计某标签的命中/未命中事件；给 user_id 时只数该用户（member 前缀 user|）。"""
                if not user_id:
                    return int(r.zcount(_sp + "evt:" + tag, _win, _now) or 0)
                cnt = 0
                _c = 0
                while True:
                    _c, _mems = r.zscan(_sp + "evt:" + tag, cursor=_c, match=user_id + "|*", count=200)
                    for _m, _s in _mems:
                        try:
                            if _win <= float(_s) <= _now:
                                cnt += 1
                        except (TypeError, ValueError):
                            pass
                    if _c == 0:
                        break
                return cnt

            stat_hits = _count_user_evts("hit")
            stat_miss = _count_user_evts("miss")
            # SCAN 遍历所有缓存 key（COUNT=100 分批，避免单次返回过多）
            cursor = 0
            all_entries = []
            while True:
                cursor, keys = r.scan(cursor=cursor, match=prefix + "*", count=100)
                for key in keys:
                    val = r.get(key)
                    if val:
                        try:
                            data = _json.loads(val)
                            cache_key = key[len(prefix):]  # 去掉前缀
                            all_entries.append((cache_key, data))
                        except Exception:
                            pass
                if cursor == 0:
                    break
            # 按用户过滤（"缓存跟着用户走"）
            if user_id:
                all_entries = [e for e in all_entries if (e[1] or {}).get("user_id") == user_id]
            # 按命中次数降序、创建时间降序排序，取前50条
            all_entries.sort(key=lambda x: (-x[1].get("hit_count", 0), -x[1].get("created_at", 0)))
            # 【语义簇监控】为聚合准备全量 Redis 条目（answer 指纹 + 最近命中），供后续归成语义簇
            for cache_key, data in all_entries:
                redis_entries.append({
                    "key": cache_key,
                    "question": data.get("question", ""),
                    "answer": data.get("answer", ""),
                    "hit_count": data.get("hit_count", 0),
                    "created_at": data.get("created_at", 0) or 0,
                    "embedding": data.get("embedding"),
                    "last_hit_at": data.get("last_hit_at", 0) or 0,
                })
            for cache_key, data in all_entries[:50]:
                question = data.get("question", "")
                hit_count = data.get("hit_count", 0)
                created_ts = data.get("created_at", 0)
                interface_items.append({
                    "key": cache_key[:8] + '...',
                    "question": question[:50] + ('...' if len(question) > 50 else ''),
                    "stored_at": time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(created_ts)) if created_ts else '',
                    "age_seconds": int(time.time() - created_ts) if created_ts else 0,
                    "hit_count": hit_count,
                    "source": "redis",  # 标记为 Redis 缓存（企业级标准）
                })
                interface_hits += hit_count
        except Exception as e:
            # Redis 查询失败时不报错，返回空统计（降级容错）
            pass

        # 【语义簇监控】合并 PG 本体（cache_entries），按 answer 内容归成语义簇
        clusters: list[dict] = []
        try:
            import psycopg
            from app import config as app_config
            _conn = psycopg.connect(app_config.DB_URL, connect_timeout=5)
            _cur = _conn.cursor()
            # 【关键修复】cache_entries.created_at/updated_at 是 timestamp WITHOUT time zone（存上海墙上时间，无时区标记）。
            # 直接 EXTRACT(EPOCH FROM col) 会被 PG 当 UTC 解释，凭空 +8h。
            # 必须 AT TIME ZONE 会话时区(Asia/Shanghai) 说明"这是墙上时间"，转出的 epoch 才是真实绝对时刻(与本机 time.time() 同基准)。
            _where = ""
            _params: list = []
            if user_id:
                _where = " AND user_id = %s"
                _params = [user_id]
            _cur.execute("""
                SELECT cache_key, question, answer, hit_count,
                       EXTRACT(EPOCH FROM (created_at AT TIME ZONE current_setting('TimeZone'))) AS ca,
                       EXTRACT(EPOCH FROM (updated_at AT TIME ZONE current_setting('TimeZone'))) AS ua,
                       embedding IS NOT NULL
                FROM cache_entries
                WHERE created_at > LOCALTIMESTAMP - INTERVAL '1 hour'
            """ + _where, _params)
            pg_rows = []
            for _ck, _q, _ans, _hc, _ca, _ua, _has_emb in _cur.fetchall():
                pg_rows.append({
                    "cache_key": _ck, "question": _q or "", "answer": _ans or "",
                    "hit_count": _hc or 0, "created_at": float(_ca or 0),
                    "updated_at": float(_ua or _ca or 0), "has_embedding": bool(_has_emb),
                })
            _cur.close()
            _conn.close()
            clusters = aggregate_cache_clusters(redis_entries, pg_rows)
        except Exception:
            # PG 不可达时降级：仅按 Redis 内 answer 归并（功能不中断，只是缺 PG 本体命中）
            clusters = aggregate_cache_clusters(redis_entries, [])

        # 【口径自洽】"命中/未命中统计"只对当前可见的缓存有意义：
        # 若表格(clusters/条目)为空，说明此刻没有任何可命中的缓存 → 命中率一并归 0 展示，
        # 避免出现"表格空、却挂着很久前 miss 数"的误导（统计为 1h 滚动，可能残留旧窗口事件）。
        _visible_cache = bool(clusters or interface_items)
        _disp_hits = stat_hits if _visible_cache else 0
        _disp_miss = stat_miss if _visible_cache else 0

        return {
            "enabled": config.CACHE_ENABLED,
            "entries": len(self._cache),
            "max_entries": self.max_entries,
            "ttl_seconds": self.ttl_seconds,
            "hit_count": self.hit_count,
            "miss_count": self.miss_count,
            "hit_rate": round(self.hit_count / (self.hit_count + self.miss_count) * 100, 1) if (self.hit_count + self.miss_count) > 0 else 0,
            "items": items,  # 中间件层面缓存条目
            # 接口层面缓存统计（缓存最终回答，第二次问同一个问题毫秒级返回）
            "interface_cache": {
                "entries": len(interface_items),
                "hit_count": _disp_hits,  # 当前有可见缓存才显示窗口命中；空表则归 0
                "miss_count": _disp_miss,  # 同上
                "hit_rate": round(_disp_hits / (_disp_hits + _disp_miss) * 100, 1) if (_disp_hits + _disp_miss) > 0 else 0,
                "items": interface_items,
                # 【语义簇监控】企业级口径：一次提问一次命中尝试；命中=省下一次模型调用
                "attempts": _disp_hits + _disp_miss,
                "saved_calls": _disp_hits,
                "cluster_count": len(clusters),
                "clusters": clusters,
            },
        }
