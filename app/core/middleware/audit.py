# -*- coding: utf-8 -*-
"""
================================================================
middleware/audit.py —— 自定义中间件：审计日志 + 工具调用监控（Wrap-style）
================================================================
【笔记对应】(重点)中间件 Wrap-style 钩子（注意：类实现必须用固定方法名）
   - wrap_model_call(self, request, handler)  ：包裹模型调用
       → request  : ModelRequest（含 model/messages/tools/state）
       → handler  : 实际执行模型请求的可调用对象
       → 返回值    : ModelResponse | AIMessage
   - wrap_tool_call(self, request, handler)    ：包裹工具调用
       → request  : ToolCallRequest（含 tool_call 元数据、args 参数）
       → handler  : 实际执行工具的可调用对象
       → 返回值    : ToolMessage | Command

【本项目用途】
   AuditMiddleware 是一个「企业级审计拦截器」：
     1. 每次模型调用：记录耗时、模型名、成败（供前端监控台展示）
     2. 每次工具调用：记录工具名、参数摘要、执行结果 → 形成可追溯调用链
     3. 演示 wrap 的「参数改写」能力：工具入参里 11 位手机号自动打码
   —— 中间件职责分离：Agent 只关心业务，审计交给中间件。
================================================================
"""
from __future__ import annotations

import time
from collections import deque
from typing import Any, Callable

from langchain.agents.middleware import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
)
from langchain.tools.tool_node import ToolCallRequest
from langgraph.types import Command
from langchain_core.messages import ToolMessage


class AuditMiddleware(AgentMiddleware):
    """
    审计中间件（Wrap-style 洋葱模型，基于类实现）。

    注意（笔记重点）：
      基于类实现 Wrap-style 钩子时，必须把方法命名为
      wrap_model_call / wrap_tool_call（裸方法名），
      框架通过「固定方法名」识别并注册这些钩子。
    """

    def __init__(self, max_logs: int = 200) -> None:
        super().__init__()
        # deque(maxlen=...) 环形缓冲：内存中最多保留最近 N 条，防内存膨胀
        self._logs: deque[dict[str, Any]] = deque(maxlen=max_logs)

    # ==================== 工具方法 ====================
    def _record(self, entry: dict[str, Any]) -> None:
        """写入一条审计日志（带时间戳，倒序存放）。"""
        entry["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self._logs.appendleft(entry)

    def snapshot(self) -> list[dict[str, Any]]:
        """导出审计快照（供监控台查询）。"""
        return list(self._logs)

    # ==================== Wrap-style: 模型调用审计 ====================
    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        """
        在模型请求两侧打点：记录耗时与模型名，然后放行内层调用。

        演示 wrap 的完整控制权：即使模型调用失败，也会把失败记录写入
        审计日志后再向上抛（由 ModelRetryMiddleware 兜底重试）。
        """
        start = time.time()
        try:
            resp = handler(request)  # 洋葱模型：调用内层真正的模型请求
            elapsed = round((time.time() - start) * 1000, 1)
            self._record(
                {
                    "type": "model",
                    "elapsed_ms": elapsed,
                    "ok": True,
                    "model": getattr(getattr(request, "model", None), "model_name", ""),
                }
            )
            return resp
        except Exception as e:
            elapsed = round((time.time() - start) * 1000, 1)
            self._record(
                {
                    "type": "model",
                    "elapsed_ms": elapsed,
                    "ok": False,
                    "error": str(e)[:200],
                }
            )
            raise  # 异常向上抛，交给重试中间件处理

    # ==================== Wrap-style: 工具调用审计 ====================
    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        """
        在工具执行两侧打点：记录工具名 / 参数摘要 / 结果，并做参数脱敏。

        演示 wrap 的「参数改写」能力：参数中疑似 11 位手机号 → 打码后再执行，
        防止敏感信息进入日志与下游链路。
        """
        # ---- 解析本次工具调用元数据 ----
        tool_name = ""
        args: dict[str, Any] = {}
        try:
            tool_call = getattr(request, "tool_call", None) or {}
            tool_name = str(tool_call.get("name", "") or "")
            args = dict(tool_call.get("args", {}) or {})
        except Exception:
            pass

        # ---- 参数脱敏改写（演示 wrap 拦截能力）----
        safe_args = dict(args)
        for k, v in list(safe_args.items()):
            if isinstance(v, str) and len(v) == 11 and v.isdigit():
                safe_args[k] = v[:3] + "****" + v[-4:]

        start = time.time()
        try:
            resp = handler(request)  # 执行真正的工具逻辑
            elapsed = round((time.time() - start) * 1000, 1)
            self._record(
                {
                    "type": "tool",
                    "tool": tool_name or str(getattr(request, "tool_call_id", "")),
                    "args": {k: str(v)[:80] for k, v in safe_args.items()},
                    "elapsed_ms": elapsed,
                    "ok": True,
                }
            )
            return resp
        except Exception as e:
            elapsed = round((time.time() - start) * 1000, 1)
            self._record(
                {
                    "type": "tool",
                    "tool": tool_name or str(getattr(request, "tool_call_id", "")),
                    "args": {k: str(v)[:80] for k, v in safe_args.items()},
                    "elapsed_ms": elapsed,
                    "ok": False,
                    "error": str(e)[:200],
                }
            )
            raise
