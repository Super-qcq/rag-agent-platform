# -*- coding: utf-8 -*-
"""
================================================================
session.py —— 应用级会话追踪（供前端监控台展示）
================================================================
【作用】不侵入 Agent 逻辑，仅做旁路记录：
   - 每轮问答的输入/输出摘要、耗时、检索命中数
   - 当前启用的 Agent 配置概览（模型/中间件/存储）
内存环形缓冲，最多保留 N 条，避免无限增长。
================================================================
"""
from __future__ import annotations

import time
from collections import deque
from typing import Any


class SessionTracker:
    """内存级会话追踪器（单例使用）。"""

    def __init__(self, max_records: int = 100) -> None:
        self.records: deque[dict[str, Any]] = deque(maxlen=max_records)
        self.counter = 0

    def record(self, entry: dict[str, Any]) -> int:
        """追加一条问答记录，返回自增 id。"""
        self.counter += 1
        entry["id"] = self.counter
        entry["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self.records.appendleft(entry)
        return self.counter

    def list(self, limit: int = 50) -> list[dict[str, Any]]:
        """返回最近记录（倒序）。"""
        return list(self.records)[:limit]

    def stats(self) -> dict[str, Any]:
        """汇总统计（总次数、成功/失败、平均耗时）。"""
        items = list(self.records)
        total = len(items)
        ok = sum(1 for i in items if i.get("ok"))
        avg_ms = (
            round(sum(i.get("elapsed_ms", 0) for i in items) / total, 1) if total else 0
        )
        return {
            "total": total,
            "ok": ok,
            "failed": total - ok,
            "avg_elapsed_ms": avg_ms,
        }


# 全局唯一实例（FastAPI 依赖注入引用）
tracker = SessionTracker()
