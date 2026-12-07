# -*- coding: utf-8 -*-
"""
================================================================
schemas.py —— API 层 Pydantic 请求/响应模型（【FastAPI 技术点，复习用】）
================================================================
【FastAPI 依赖 Pydantic】
  - 请求体自动解析/校验（类型、必填、长度约束，非法自动 422）
  - response_model 自动序列化 + 响应字段过滤/脱敏
  - BaseModel.model_dump() 转 dict（供 Agent 结构化结果使用）
================================================================
"""
from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


# =================================================================
# 对话模块
# =================================================================
class ChatRequest(BaseModel):
    """结构化问答请求体。"""
    question: str = Field(..., description="用户问题", min_length=1, max_length=2000)
    user_id: str = Field("anonymous", description="身份标识（决定长期偏好/缓存的归属）")
    thread_id: str = Field("", description="会话(thread)标识（短期记忆/历史按它存）；缺省回退用 user_id")
    role: str = Field("guest", description="用户角色")
    top_k: int = Field(6, description="检索召回条数（默认 6，与 RETRIEVE_TOP_K 一致）", ge=1, le=10)


class ChatResponse(BaseModel):
    """结构化问答响应（answer + 引用来源 + 置信度）。"""
    answer: str
    sources: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    hits: list[dict[str, Any]] = Field(default_factory=list, description="检索命中的原始片段")
    elapsed_ms: int = 0
    session_id: str = ""
    # 降级标识：ok=False 表示本次因模型/外部异常走了友好降级，answer 为提示文案
    ok: bool = True
    error: str = ""


class StreamRequest(BaseModel):
    """流式对话请求体（SSE 打字机）。"""
    question: str = Field(..., min_length=1, max_length=2000)
    user_id: str = Field("anonymous", description="身份标识（决定长期偏好/缓存的归属）")
    thread_id: str = Field("", description="会话(thread)标识（短期记忆/历史按它存）；缺省回退用 user_id")
    role: str = Field("guest")
    top_k: int = Field(6, description="检索召回条数（默认 6，与 RETRIEVE_TOP_K 一致）", ge=1, le=10)


# =================================================================
# 知识库管理模块
# =================================================================
class IndexResult(BaseModel):
    """建索引结果。"""
    indexed_files: list[str] = Field(default_factory=list)
    inserted_chunks: int = 0
    failed: list[str] = Field(default_factory=list)


class KnowledgeFile(BaseModel):
    """知识库文件信息。"""
    name: str
    size: int
    indexed: bool = False


# =================================================================
# 监控模块
# =================================================================
class MonitorOverview(BaseModel):
    """监控台总览。"""
    collection: str = ""
    chunk_count: int = 0
    sources: list[str] = Field(default_factory=list)
    session_stats: dict[str, Any] = Field(default_factory=dict)
    audit_logs: list[dict[str, Any]] = Field(default_factory=list)
    cache_stats: dict[str, Any] = Field(default_factory=dict)  # 缓存中间件统计（entries/ttl/hit率等）
    config: dict[str, Any] = Field(default_factory=dict)

# =================================================================
# 全局长期记忆模块（CLAUDE.md 式自定义设定）
# =================================================================
class GlobalMemoryPayload(BaseModel):
    """全局长期记忆正文（用户可自由书写；问答时自动注入系统提示）。"""
    content: str = Field("", max_length=100000, description="全局记忆正文")
class SessionInfo(BaseModel):
    """会话列表项：thread_id + 标题(首问摘要) + 消息规模 + 最近时间。"""
    thread_id: str
    title: str = ""
    user_msgs: int = 0
    assistant_msgs: int = 0
    last_ts: str = ""


class HistoryMessage(BaseModel):
    """单条历史消息（前端可直接渲染的干净文本）。"""
    role: str = "user"  # user / assistant
    content: str = ""
    sources: list[str] = Field(default_factory=list)
    confidence: float | None = None
    ts: str = ""


class HistoryResponse(BaseModel):
    """单个会话完整历史。"""
    thread_id: str
    messages: list[HistoryMessage] = Field(default_factory=list)
