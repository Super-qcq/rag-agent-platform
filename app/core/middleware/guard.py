# -*- coding: utf-8 -*-
"""
================================================================
middleware/guard.py —— 自定义中间件：会话配额守卫（Node-style）
================================================================
【笔记对应】(重点)自定义中间件 Node-style 钩子
   - before_model：在每次大模型调用之前触发
       → 返回 None = 放行；返回 dict = 更新状态；返回 Command = 跳转
   - can_jump_to=["end", "tools"]：声明本钩子允许跳转到的节点
       → 超限时直接跳转 end 结束，避免浪费 token

【本项目用途】
   QuotaGuardMiddleware 是一个「业务拦截器」：
     按用户（runtime.state["user_id"]）限制单轮会话的模型调用次数，
     超过配额立即用 Command(goto="end") 结束本轮，并写入一条
     系统提示消息告诉用户原因。
   —— 演示 Node-style 钩子的经典三要素：
      读状态(state) / 注入依赖(runtime) / 声明式跳转(can_jump_to + Command)
================================================================
"""
from __future__ import annotations

from typing import Any, Optional

from langchain.agents.middleware import AgentMiddleware, before_model
from langgraph.types import Command


class QuotaGuardMiddleware(AgentMiddleware):
    """
    会话配额守卫：限制单轮对话中大模型被调用的次数。
    """

    def __init__(self, max_model_calls: int = 6) -> None:
        # 单轮会话允许的最大模型调用次数（防止死循环/失控消耗）
        self.max_model_calls = max_model_calls

    @before_model(can_jump_to=["end"])
    def _guard(self, state: Any, runtime) -> Optional[dict]:
        """
        在每次模型调用前执行配额校验。

        参数说明（笔记重点）：
          - state   ：当前 AgentState 快照（含 messages、自定义字段 user_id/role 等）
          - runtime ：运行时上下文，含 state / store / config

        返回策略：
          - None           → 放行（配额充足）
          - dict           → 更新状态后放行
          - Command(...)   → 跳转（配额耗尽时 goto="end" 直接结束）
        """
        # 1. 读取自定义状态字段（由 agent.invoke 传入，前端 → 后端 → Agent）
        user_id = None
        if hasattr(state, "get"):
            user_id = state.get("user_id") or "anonymous"

        # 2. 用 runtime 统计本轮已发生的模型调用次数
        #    演示 Node-style 的「注入依赖」：不自己维护计数器，直接读框架运行时
        used = 0
        try:
            # runtime 里通常有本轮已执行步骤信息；这里用 state 中累计的
            # 模型调用计数（由 LangChain 内部维护）做近似统计
            steps = getattr(runtime, "state", None)
            if steps is not None and hasattr(steps, "get"):
                used = int(steps.get("model_call_count", 0) or 0)
        except Exception:
            used = 0

        # 3. 配额耗尽 → 跳转 end 结束，并追加一条系统消息说明原因
        if used >= self.max_model_calls:
            return Command(
                goto="end",
                update={
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                f"[配额守卫] 用户 {user_id} 本轮模型调用已达上限 "
                                f"({self.max_model_calls} 次)，会话已自动结束以控制成本。"
                            ),
                        }
                    ]
                },
            )
        # 配额充足 → 放行
        return None
