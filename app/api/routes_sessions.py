# -*- coding: utf-8 -*-
"""
================================================================
routes_sessions.py —— 会话历史接口（LangGraph 记忆回放）
================================================================
【背景】对话历史由 LangGraph 的 PostgresSaver 自动持久化到线上
PostgreSQL，因此"查看历史会话"无需自行存一份，直接回放即可：
  - checkpoints       状态快照（thread_id / checkpoint_id / 时间戳 ts）
  - checkpoint_blobs  消息正文（msgpack 序列化，含完整对话 messages）
  - checkpoint_writes 每步增量写入
  - store             长期记忆（用户画像/偏好）

【LangGraph 知识点（笔记对照）】
  - 「(重点)基于外部存储介质的持久化器」：短期记忆 PostgresSaver
    每轮对话都会把 messages 以 msgpack 序列化写入 checkpoint_blobs，
    本接口正是"从持久化介质把历史读回来"的典型场景（checkpoint 回放）。
  - thread_id 是 LangGraph 会话隔离的命名空间：
      * 结构化问答 → thread_id = user_id
      * 流式问答   → thread_id = "stream:" + user_id（避免两种模式串扰）
    不同 user_id 即不同 thread_id，都落在同一批表里，靠 thread_id 区分。

接口设计：
  GET /kb-api/sessions                会话列表（thread_id + 标题 + 消息规模 + 最近时间）
  GET /kb-api/sessions/{thread_id}    某个会话的完整可读对话
  DELETE /kb-api/sessions/{thread_id} 删除某个会话（联动清理短期记忆三表 + 长期记忆 store）
================================================================
"""
from __future__ import annotations

import json
import logging
import re
from datetime import timezone

import psycopg
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app import config
from app.schemas import HistoryMessage, HistoryResponse, SessionInfo

logger = logging.getLogger("rag_agent")

router = APIRouter(prefix="/kb-api", tags=["history"])

# 反序列化器：LangGraph 官方 JSON+msgpack 序列化器（与 PostgresSaver 写入端一致）
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer  # noqa: E402

_serializer = JsonPlusSerializer()


def _connect() -> psycopg.Connection:
    """【FastAPI】独立只读连接（每次请求短连接，避免占用 Agent 连接池）。"""
    return psycopg.connect(config.DB_URL, connect_timeout=5)


def _decode_messages(blob: bytes) -> list:
    """把 checkpoint_blobs 里 msgpack 序列化的消息还原为对象列表。"""
    try:
        data = _serializer.loads_typed(("msgpack", blob))
        return data if isinstance(data, list) else [data]
    except Exception as e:  # noqa: BLE001
        logger.warning("[history] 消息反序列化失败: %s", e)
        return []


def _clean_human(content: str) -> str:
    """从注入型 human 消息里提取"用户真正的问题"。

    结构化链路会把检索上下文拼在问题后面，形如：
        "问题：如何请假\n\n参考上下文（可能为空）：\n[片段1]..."
    这里只取"问题："之后、"参考上下文"之前的部分；
    若没有前缀则原样返回（兼容流式/旧数据）。
    """
    if not content:
        return ""
    # 跳过历史遗留的摘要消息（SummaryMiddleware 注入的会话总结，非用户原话）
    if content.startswith("Here is a summary") or content.startswith("## SESSION INTENT"):
        return ""
    m = re.search(r"问题[：:]\s*(.*?)(?:\n\s*\n?参考上下文|$)", content, re.S)
    if m:
        q = m.group(1).strip()
        if q:
            return q
    # 去掉可能的"参考上下文"尾巴（无"问题："前缀时）
    idx = content.find("参考上下文")
    if idx > 0:
        return content[:idx].strip()
    return content.strip()


def _parse_ai(content: str, tool_calls: list | None = None) -> dict:
    """解析助手消息，按优先级还原"最终回答"。

    结构化链路（response_format=ToolStrategy）的回答存在两种形态：
      1) content 本身是 answer JSON —— 模型直接输出结构化文本时落库为 ai 消息；
      2) content 为空、但该消息的 tool_calls 里调用了 Answer 工具 —— 真正的
         回答在 tool_call.args 的 answer/sources/confidence 字段里
         （ToolStrategy 结构化输出：模型通过工具调用来产出严格 JSON）。
         这是历史回放能恢复"如何请假/申请贷款/申请助学金"等轮次回答的关键。
      3) 其余情况按纯文本处理（流式回答）。

    返回统一结构 {"content","sources","confidence"}；content 为空表示无有效回答
    （例如中间的检索步骤 tool_calls，前端应跳过，避免空气泡）。
    """
    text = (content or "").strip()
    # 【防脏 · 历史回放】模型调用失败的原文（"Model call failed …/AssertionError"）曾因早期
    # bug 被当成回答写进过历史 checkpoint。此处一律视为"无有效回答"——列表计数与点开历史
    # 都不再显示这段报错原文（已入库的脏消息无需删库，读取时即被过滤）。
    if "Model call failed" in text or "AssertionError" in text:
        return {"content": "", "sources": [], "confidence": None}
    # ---- 1) content 本身是 answer JSON ----
    candidate = text
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*", "", candidate)
        candidate = re.sub(r"\s*```$", "", candidate)
    try:
        obj = json.loads(candidate)
        if isinstance(obj, dict) and "answer" in obj:
            return {
                "content": obj["answer"],
                "sources": obj.get("sources", []),
                "confidence": obj.get("confidence"),
            }
    except Exception:  # noqa: BLE001
        pass
    # ---- 2) ToolStrategy：content 空但调用过 Answer 工具 → 回答在 args 里 ----
    if not text and tool_calls:
        for tc in tool_calls:
            name = str(tc.get("name", "") or "")
            if "answer" in name.lower():
                args = tc.get("args") or {}
                ans = str(args.get("answer") or "").strip()
                if ans:
                    return {
                        "content": ans,
                        "sources": args.get("sources") or [],
                        "confidence": args.get("confidence"),
                    }
    # ---- 3) 纯文本（流式回答） ----
    return {"content": text, "sources": [], "confidence": None}


def _thread_last_ts(cur, thread_id: str) -> str:
    """取该会话最近一个 checkpoint 的时间戳（checkpoint jsonb 里的 ts 字段）。"""
    cur.execute(
        "SELECT checkpoint->>'ts' AS ts FROM checkpoints WHERE thread_id=%s ORDER BY checkpoint_id DESC LIMIT 1",
        (thread_id,),
    )
    row = cur.fetchone()
    return (row[0] or "") if row else ""


def _latest_messages(cur, thread_id: str):
    """取该会话最新版本的 messages 快照（LangGraph 每步都会整体重写 messages）。"""
    cur.execute(
        "SELECT blob FROM checkpoint_blobs "
        "WHERE thread_id=%s AND channel='messages' ORDER BY version DESC LIMIT 1",
        (thread_id,),
    )
    row = cur.fetchone()
    return _decode_messages(row[0]) if row else []


# =================================================================
# 【应用自有会话消息表 chat_messages】
# 历史/会话列表优先读它（干净、含缓存命中轮次、绝无模型报错原文）；
# 只有老线程（建表前产生、无 chat 记录）才退回解析 checkpoint。
# =================================================================
def _chat_rows(cur, thread_id: str) -> list[tuple[str, str]]:
    """返回该会话按时间排好的 (role, content) 列表；无记录返回 []。"""
    cur.execute(
        "SELECT role, content FROM chat_messages WHERE thread_id=%s ORDER BY id",
        (thread_id,),
    )
    return [(r, c or "") for r, c in cur.fetchall()]


def _chat_last_ts(cur, thread_id: str) -> str:
    """取该会话在 chat_messages 里的最近时间（ISO UTC）。"""
    cur.execute(
        "SELECT max(ts) FROM chat_messages WHERE thread_id=%s",
        (thread_id,),
    )
    row = cur.fetchone()
    ts = row[0] if row else None
    if not ts:
        return ""
    try:
        return ts.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    except Exception:  # noqa: BLE001
        return str(ts)


# =================================================================
# 1. 会话列表（可按 user_id 过滤；thread↔user 归属见 session_index）
# =================================================================
@router.get("/sessions", response_model=list[SessionInfo])
def list_sessions(user_id: str | None = None) -> list[SessionInfo]:
    """【FastAPI】GET 路径操作 + response_model 列表响应。

    对每个会话取最新 messages 快照：
      - 标题 = 第一条用户问题的前 20 字（便于前端侧边栏展示）；
      - 消息数 = 该快照中 user/assistant 各自条数。
    thread 与 user 的归属来自 session_index（分层后新增，启动已回填历史线程到 demo-user）。
    """
    conn = _connect()
    try:
        cur = conn.cursor()
        # 候选会话：优先 session_index（含"新建的空白会话"），再兜底早期只在 blobs 里的线程
        candidates: dict[str, tuple[str, str | None]] = {}
        if user_id:
            # 按身份过滤：只看该身份名下已登记的会话（新线程在聊天时自动登记，见 routes_chat._ensure_session_row）
            cur.execute("SELECT thread_id, title, user_id FROM session_index WHERE user_id = %s", (user_id,))
            for tid, title, uid in cur.fetchall():
                candidates[tid] = (uid, title)
        else:
            cur.execute("SELECT thread_id, title, user_id FROM session_index")
            for tid, title, uid in cur.fetchall():
                candidates[tid] = (uid, title)
            # 无过滤时兜底：未登记索引的早期线程归默认身份 demo-user 展示（通常迁移已登记）
            cur.execute("SELECT DISTINCT thread_id FROM checkpoint_blobs WHERE channel='messages'")
            for (tid,) in cur.fetchall():
                candidates.setdefault(tid, ("demo-user", None))

        sessions: list[SessionInfo] = []
        for tid, (uid, si_title) in candidates.items():
            if user_id and uid != user_id:
                continue  # 只列当前身份名下的会话
            # 【首选应用自有消息表】干净、含缓存命中轮次、绝不含模型报错原文
            chat_rows = _chat_rows(cur, tid)
            if chat_rows:
                title = ""
                user_msgs = assistant_msgs = 0
                for _role, _content in chat_rows:
                    _content = _content.strip()
                    if not _content:
                        continue
                    if _role == "user":
                        user_msgs += 1
                        if not title:
                            title = _content[:20]
                    elif _role == "assistant":
                        assistant_msgs += 1
                sessions.append(
                    SessionInfo(
                        thread_id=tid,
                        title=title or tid,
                        user_msgs=user_msgs,
                        assistant_msgs=assistant_msgs,
                        last_ts=_chat_last_ts(cur, tid),
                    )
                )
                continue
            # 【退回旧数据】老线程（建表前产生、无 chat 记录）→ 解析 checkpoint
            msgs = _latest_messages(cur, tid)
            title = ""
            user_msgs = assistant_msgs = 0
            for m in msgs:
                role = getattr(m, "type", None)
                content = getattr(m, "content", "") or ""
                if role == "human":
                    q = _clean_human(content)
                    if q:
                        user_msgs += 1
                        if not title:
                            title = q[:20]
                elif role == "ai":
                    # 只统计有实际回答的 ai 消息（跳过中间 tool_calls 步骤）
                    if _parse_ai(content, getattr(m, "tool_calls", None))["content"]:
                        assistant_msgs += 1
            if user_msgs == 0 and assistant_msgs == 0:
                # 空会话（无内容）：只在有索引行时展示（如"新建的空白会话"），无索引的早期空壳不展示
                if si_title is None:
                    continue
                sessions.append(
                    SessionInfo(
                        thread_id=tid,
                        title=si_title or "新对话",
                        user_msgs=0,
                        assistant_msgs=0,
                        last_ts=_thread_last_ts(cur, tid) or "",
                    )
                )
                continue
            sessions.append(
                SessionInfo(
                    thread_id=tid,
                    title=title or tid,
                    user_msgs=user_msgs,
                    assistant_msgs=assistant_msgs,
                    last_ts=_thread_last_ts(cur, tid),
                )
            )
        # 最近活跃的排前面
        sessions.sort(key=lambda s: s.last_ts, reverse=True)
        return sessions
    except Exception as e:  # noqa: BLE001
        logger.exception("[history] 会话列表读取失败")
        raise HTTPException(status_code=500, detail=f"读取会话列表失败: {e}") from e
    finally:
        conn.close()


# =================================================================
# 1.5 新建会话（分层后：身份之下再开一个新 thread；空会话，等首问后回填标题）
# =================================================================
class SessionCreate(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=64, description="该新会话归属的身份")


@router.post("/sessions")
def create_session(payload: SessionCreate) -> dict:
    """为某身份新建一个空白会话（thread_id 由系统生成）。

    只在 session_index 登记一条；真正内容等用户在聊天里发出第一问后由 LangGraph 写入 checkpoint。
    前端"新建会话"调它，拿到 thread_id 作为之后请求的 thread_id。
    """
    import uuid as _uuid
    tid = _uuid.uuid4().hex
    conn = _connect()
    try:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO session_index (thread_id, user_id, title) VALUES (%s, %s, '新对话')",
            (tid, payload.user_id),
        )
        conn.commit()
        cur.close()
    except Exception as e:  # noqa: BLE001
        logger.exception("[history] 新建会话失败")
        raise HTTPException(status_code=500, detail=f"新建会话失败: {e}") from e
    finally:
        conn.close()
    logger.info("[history] 新建会话: user=%s thread=%s", payload.user_id, tid)
    return {"ok": True, "thread_id": tid, "user_id": payload.user_id}


# =================================================================
# 2. 单个会话完整历史
# =================================================================
@router.get("/sessions/{thread_id}", response_model=HistoryResponse)
def get_session_history(thread_id: str) -> HistoryResponse:
    """【FastAPI】路径参数 {thread_id} + response_model 响应契约。

    返回该会话全部可读消息（user 问题 / assistant 回答 + 引用 + 置信度），
    前端点开历史会话时直接渲染，与实时对话展示格式一致。
    """
    conn = _connect()
    try:
        cur = conn.cursor()
        out: list[HistoryMessage] = []
        # 【首选应用自有消息表】直接回放干净的一问一答（含缓存命中轮次、无模型报错原文）
        chat_rows = _chat_rows(cur, thread_id)
        if chat_rows:
            for role, content in chat_rows:
                content = (content or "").strip()
                if not content:
                    continue
                if role == "user":
                    out.append(HistoryMessage(role="user", content=content))
                elif role == "assistant":
                    out.append(HistoryMessage(role="assistant", content=content))
        else:
            # 【退回旧数据】老线程（建表前产生）没有 chat 记录 → 解析 checkpoint
            # （_parse_ai 已过滤"Model call failed/AssertionError"等失败原文）
            msgs = _latest_messages(cur, thread_id)
            for m in msgs:
                role = getattr(m, "type", None)
                content = getattr(m, "content", "") or ""
                if role == "human":
                    q = _clean_human(content)
                    if q:
                        out.append(HistoryMessage(role="user", content=q))
                elif role == "ai":
                    parsed = _parse_ai(content, getattr(m, "tool_calls", None))
                    # 无有效回答（中间检索/工具步骤）不展示，避免空气泡
                    if parsed["content"]:
                        out.append(
                            HistoryMessage(
                                role="assistant",
                                content=parsed["content"],
                                sources=parsed["sources"],
                                confidence=parsed["confidence"],
                            )
                        )
        return HistoryResponse(thread_id=thread_id, messages=out)
    except Exception as e:  # noqa: BLE001
        logger.exception("[history] 会话详情读取失败")
        raise HTTPException(status_code=500, detail=f"读取会话详情失败: {e}") from e
    finally:
        conn.close()
# =================================================================
# 3. 删除单个会话（历史会话"手动删除" + 记忆库联动清理）
# =================================================================
@router.delete("/sessions/{thread_id}")
def delete_session(thread_id: str) -> dict:
    """【FastAPI】DELETE 路径操作：删除一个会话及其短期记忆。

    【删除范围】（分层后：短期记忆跟 thread，长期偏好跟 user）
      1. 短期记忆三表（LangGraph PostgresSaver）：
           checkpoint_writes / checkpoint_blobs / checkpoints
           —— 按 thread_id 精确删除该会话的状态快照与消息正文；
      2. 会话索引 session_index 中该 thread 的行。
      【关键】不删除 store（长期偏好归属 user，跨会话共享）：删一条会话
      不该把该用户的长期偏好一起清掉（偏好是"人"的，不是"某次会话"的）。
    """
    conn = _connect()
    try:
        cur = conn.cursor()
        # ---- 1) 短期记忆三表 ----
        cur.execute('DELETE FROM checkpoint_writes WHERE thread_id = %s', (thread_id,))
        w = cur.rowcount
        cur.execute('DELETE FROM checkpoint_blobs WHERE thread_id = %s', (thread_id,))
        b = cur.rowcount
        cur.execute('DELETE FROM checkpoints WHERE thread_id = %s', (thread_id,))
        c = cur.rowcount

        # ---- 1.5) 应用自有会话消息表（历史数据源） ----
        cur.execute('DELETE FROM chat_messages WHERE thread_id = %s', (thread_id,))
        cm = cur.rowcount

        # ---- 2) 会话索引行（thread→user 归属；长期偏好 store 不在此删除） ----
        cur.execute('DELETE FROM session_index WHERE thread_id = %s', (thread_id,))
        s = cur.rowcount
        conn.commit()
        logger.info("[history] 删除会话 %s：checkpoints=%s blobs=%s writes=%s chat_messages=%s session_index=%s（store 长期偏好保留）", thread_id, c, b, w, cm, s)
        return {
            "thread_id": thread_id,
            "deleted": {"checkpoints": c, "blobs": b, "writes": w, "chat_messages": cm, "session_index": s},
        }
    except Exception as e:  # noqa: BLE001
        logger.exception("[history] 删除会话失败")
        raise HTTPException(status_code=500, detail=f"删除会话失败: {e}") from e
    finally:
        conn.close()
