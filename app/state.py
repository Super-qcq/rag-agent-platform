# -*- coding: utf-8 -*-
"""
================================================================
state.py —— 应用级全局状态（引擎/记忆/Agent 单例容器）
================================================================
FastAPI 采用 lifespan 生命周期管理：
  启动 → 初始化 RAG 引擎、记忆、双 Agent（首次可能较慢，需连接 Milvus/Postgres）
  关闭 → 释放记忆连接
================================================================
"""
from __future__ import annotations

import logging

from app.core.agent_builder import build_agents
from app.core.memory import MemoryManager
from app.core.rag_engine import RAGEngine

logger = logging.getLogger("rag_agent")


class AppState:
    """应用运行时容器。"""

    def __init__(self) -> None:
        self.engine: RAGEngine | None = None
        self.memory: MemoryManager | None = None
        self.structured_agent = None
        self.stream_agent = None
        self.audit_middleware = None  # 审计中间件实例（监控台数据源）
        self.cache_middleware = None  # 缓存中间件实例（监控台数据源）

    def init(self) -> None:
        """启动初始化：引擎 + 记忆 + Agent。"""
        logger.info("[init] 初始化 RAG 引擎（连接 Milvus + 嵌入模型）...")
        self.engine = RAGEngine()
        # 【关键】异步加载 stats 缓存（不阻塞启动），避免 stats() 查询 Milvus 卡住后端
        self.engine.refresh_stats_async()

        logger.info("[init] 打开记忆（PostgresSaver 短期 + PostgresStore 长期）...")
        # 记忆管理器以 with 方式长期持有连接（FastAPI 进程生命周期内）
        self.memory = MemoryManager()
        self.memory.__enter__()

        logger.info("[init] 构建双 Agent（结构化 + 流式）...")
        self.structured_agent, self.stream_agent, self.audit_middleware, self.cache_middleware = build_agents(
            engine=self.engine, memory=self.memory
        )
        logger.info("[init] 全部初始化完成 ✔")

    def close(self) -> None:
        """关闭时释放记忆连接。"""
        if self.memory is not None:
            try:
                self.memory.__exit__(None, None, None)
            except Exception as e:  # noqa: BLE001
                logger.warning("关闭记忆连接异常: %s", e)


# 全局唯一实例
app_state = AppState()
