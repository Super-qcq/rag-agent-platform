# -*- coding: utf-8 -*-
"""
================================================================
memory.py —— 双层记忆系统（短期 + 长期，全部落 PostgreSQL）
================================================================
【技术要点】（笔记「上下文与记忆」章节重点）
  1. 短期记忆：PostgresSaver（外部存储介质持久化器）
     - 以 thread_id 为会话主键，每轮 State 快照实时写入 PostgreSQL；
     - 服务重启 / 容器漂移后对话记忆依然完好（生产级）；
     - checkpointer.setup() 底层自动执行 CREATE TABLE IF NOT EXISTS。
  2. 长期记忆：PostgresStore（跨会话共享的用户画像/偏好）
     - 四层架构：namespace → key → value；
     - 典型用法 store.put(("users","张三","preferences"), "偏好", {...})；
     - 工具内通过 runtime.store 直接读写（依赖注入）。
  3. 记忆治理：在 agent_builder 中通过中间件/钩子做消息裁剪与摘要，
     防止 token 无限膨胀（见 agent_builder.py）。

【重要实现细节：为什么必须用连接池（本项目踩过的坑）】
  psycopg 的单条 Connection 是【线程绑定】的，跨线程复用会抛
  "the connection is closed" / "consuming input failed"。
  本项目结构化接口走 FastAPI 线程池、流式 SSE 由 sse-starlette 在
  独立工作线程中迭代同步生成器——同一 checkpointer 会被不同线程调用，
  若用 from_conn_string 的"单连接"实现，流式必然崩溃。

  解决方案：使用 psycopg_pool.ConnectionPool（langgraph 官方支持，
  _internal.get_connection 对 pool 执行 conn.connection() 借/还连接）。
  每个线程从池中借出独立连接，用完归还，线程安全。

【验证】使用连接池后，结构化 + SSE 流式可同时稳定工作。
================================================================
"""
from __future__ import annotations

from typing import Optional

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.postgres import PostgresStore
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app import config


class MemoryManager:
    """统一管理短期记忆（PostgresSaver）与长期记忆（PostgresStore）。

    底层都基于线程安全的 psycopg_pool.ConnectionPool：
      - 短期：checkpointer = PostgresSaver(pool)
      - 长期：store         = PostgresStore(pool)
    """

    def __init__(
        self,
        db_url: str = config.DB_URL,
        pool_max_size: int = 10,
        pool_wait_timeout: float = 15.0,
    ) -> None:
        self.db_url = db_url
        self.pool_max_size = pool_max_size
        self.pool_wait_timeout = pool_wait_timeout
        self.checkpointer: Optional[PostgresSaver] = None
        self.store: Optional[PostgresStore] = None
        # 持有连接池，用于生命周期配对（open / close）
        self._cp_pool: Optional[ConnectionPool] = None
        self._store_pool: Optional[ConnectionPool] = None

    # ============ 生命周期管理（与 FastAPI lifespan 对齐） ============
    def __enter__(self) -> "MemoryManager":
        # ---- 短期记忆：PostgresSaver + ConnectionPool ----
        self._cp_pool = self._make_pool()
        self._cp_pool.open()
        self._cp_pool.wait(timeout=self.pool_wait_timeout)  # 等至少一个连接就绪
        self.checkpointer = PostgresSaver(self._cp_pool)
        self.checkpointer.setup()  # 自动建表（CREATE TABLE IF NOT EXISTS）

        # ---- 长期记忆：PostgresStore + ConnectionPool ----
        self._store_pool = self._make_pool()
        self._store_pool.open()
        self._store_pool.wait(timeout=self.pool_wait_timeout)
        self.store = PostgresStore(self._store_pool)
        self.store.setup()
        return self

    def _make_pool(self) -> ConnectionPool:
        """构造线程安全的 PostgreSQL 连接池。

        必须使用 autocommit=True + prepare_threshold=0（langgraph 的约定），
        事务由 langgraph 内部通过 conn.transaction() 自己管理。

        【生产级：为什么这样配连接池】（本项目踩过的坑）
        线上云数据库会对【空闲超时】的 TCP 连接做服务端断开（实测约 1 小时），
        若连接池里的连接已变 BAD 却仍被复用，下一次请求会在读 checkpoint 时
        抛 `psycopg.OperationalError: server closed the connection unexpectedly`，
        Agent 整个调用挂掉、审计也不触发。三层防御：
          1. check=check_connection：借出连接前执行 SELECT 1 健康探测，
             坏连接自动 discard 并重建，保证拿到的都是可用连接；
          2. max_idle=300：连接空闲 5 分钟由连接池【主动关闭】，
             赶在服务端超时断开之前回收，避免"被服务端杀掉"的被动状态；
          3. max_lifetime=1800：连接最长存活 30 分钟强制轮换，防长时间复用老化。
        （另附 libpq keepalives 参数，双保险；Windows 下 libpq 对
         keepalives 细粒度支持有限，主要依赖前两条。）
        """
        return ConnectionPool(
            conninfo=self.db_url,
            max_size=self.pool_max_size,
            check=ConnectionPool.check_connection,
            max_idle=300,      # 空闲 5 分钟主动关闭，防服务端超时断开
            max_lifetime=1800, # 连接最长 30 分钟强制轮换，防老化
            kwargs={
                "autocommit": True,
                "prepare_threshold": 0,
                "row_factory": dict_row,
                "keepalives": 1,
                "keepalives_idle": 60,
                "keepalives_interval": 15,
                "keepalives_count": 4,
            },
        )

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        # 逆序关闭连接池（与 with 嵌套语义一致）
        for pool in (self._store_pool, self._cp_pool):
            if pool is not None:
                try:
                    pool.close()
                except Exception:
                    pass
        self._store_pool = self._cp_pool = None
        self.checkpointer = self.store = None

    # ============ 长期记忆便捷读写（供服务层/工具使用） ============
    def put_user_memory(self, user_id: str, key: str, value: dict) -> None:
        """写入用户长期记忆：namespace=("users", user_id, "preferences")"""
        if self.store is None:
            raise RuntimeError("MemoryManager 尚未打开，请使用 with 语句")
        self.store.put(
            ("users", user_id, "preferences"),
            key,
            {"value": value},
        )

    def get_user_memory(self, user_id: str, key: str) -> Optional[dict]:
        """读取用户长期记忆，不存在返回 None。"""
        if self.store is None:
            raise RuntimeError("MemoryManager 尚未打开，请使用 with 语句")
        item = self.store.get(("users", user_id, "preferences"), key)
        return item.value.get("value") if item else None

    def search_user_memory(self, user_id: str, query: str, limit: int = 3) -> list:
        """按语义搜索用户长期记忆（store.search 支持向量检索）。"""
        if self.store is None:
            raise RuntimeError("MemoryManager 尚未打开，请使用 with 语句")
        items = self.store.search(
            ("users", user_id, "preferences"),
            query=query,
            limit=limit,
        )
        return [{"key": it.key, "value": it.value.get("value")} for it in items]
