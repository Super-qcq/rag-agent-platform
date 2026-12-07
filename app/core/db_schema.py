# -*- coding: utf-8 -*-
"""
================================================================
db_schema.py —— 分层改造的数据层：幂等建表/加列/回填（后端启动时调用一次）
================================================================
背景（见 docs/记忆与会话分层设计.md）：
  - 把 user_id(身份) 与 thread_id(会话) 彻底分开；
  - 新增会话索引表 session_index：thread_id → user_id 关联 + 标题 + 最近时间；
  - cache_entries 增加 user_id 列，让"响应缓存/语义查找"按身份隔离；
  - 老数据（历史 checkpoint 线程、旧缓存行）平滑归属到 demo-user。

所有操作均幂等（IF NOT EXISTS / 判断后执行），可安全地在每次后端启动调用。
"""
from __future__ import annotations

import logging

import psycopg
from psycopg import sql as pg_sql

from app import config

logger = logging.getLogger("rag_agent")

# 老线程在没有 user 归属前的默认身份（与新行为兼容：这些历史算 demo-user 的）
LEGACY_DEFAULT_USER = "demo-user"
_DEFAULT_LITERAL = pg_sql.Literal(LEGACY_DEFAULT_USER)  # 复用：'demo-user'


def _connect():
    return psycopg.connect(config.DB_URL, connect_timeout=6)


def ensure_session_index_table(cur) -> None:
    """建会话索引表（不存在才建）。"""
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS session_index (
            thread_id   text PRIMARY KEY,
            user_id     text NOT NULL,
            title       text NOT NULL DEFAULT '新对话',
            created_at  timestamptz NOT NULL DEFAULT now(),
            updated_at  timestamptz NOT NULL DEFAULT now()
        )
        """
    )


def ensure_cache_entries_user(cur) -> None:
    """给 cache_entries 加 user_id 列（响应缓存按身份隔离的依赖；已存在则跳过）。"""
    cur.execute(
        "ALTER TABLE cache_entries ADD COLUMN IF NOT EXISTS user_id text NOT NULL DEFAULT " + _DEFAULT_LITERAL.as_string(cur)
    )


def ensure_cache_entries_profile_fp(cur) -> None:
    """给 cache_entries 加 profile_fp（画像指纹）列。

    【为什么】缓存 key 带"该用户画像指纹"：画像一变 key 就变，旧画像的缓存自然不再被命中，
    无需"改记忆就清空整份缓存"。语义查找也按 profile_fp 过滤，避免命中旧画像的同义句。
    """
    cur.execute("ALTER TABLE cache_entries ADD COLUMN IF NOT EXISTS profile_fp text NOT NULL DEFAULT ''")


def backfill_session_index(cur) -> None:
    """把历史 checkpoint 线程回填进 session_index（归属 LEGACY_DEFAULT_USER）。

    只处理还没有对应索引行的线程；空线程(无 messages)不建索引。
    """
    cur.execute(
        pg_sql.SQL(
            """
            INSERT INTO session_index (thread_id, user_id, title)
            SELECT DISTINCT blob.thread_id, {default_user} AS user_id, '历史会话' AS title
            FROM checkpoint_blobs blob
            WHERE blob.channel = 'messages'
              AND NOT EXISTS (SELECT 1 FROM session_index si WHERE si.thread_id = blob.thread_id)
            """
        ).format(default_user=_DEFAULT_LITERAL)
    )


def ensure_chat_messages_table(cur) -> None:
    """建【应用自有会话消息表】（不存在才建）。

    为什么要有它（重要）：早期"历史"靠直接解析 LangGraph checkpoint 内部 blob，
    会踩两个坑——① 命中缓存时若不慎覆盖，历史就只剩最后一轮（用户实测"问多次只显示1问1答"）；
    ② 模型失败的报错原文也会被当作 AI 消息写进 checkpoint（污染历史）。
    → 会话列表/历史应读【我们自己维护的干净消息表】，命中/未命中都往里写一条。
    checkpoint 只留给 Agent 自己恢复上下文用，不再被当作"给人看的历史日志"来逆向解析。
    """
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS chat_messages (
            id          BIGSERIAL PRIMARY KEY,
            thread_id   text NOT NULL,
            user_id     text NOT NULL DEFAULT '',
            role        text NOT NULL,                -- 'user' / 'assistant'
            content     text NOT NULL DEFAULT '',
            ts          timestamptz NOT NULL DEFAULT now()
        )
        """
    )
    cur.execute(
        "CREATE INDEX IF NOT EXISTS idx_chat_messages_thread ON chat_messages (thread_id, id)"
    )


def ensure_and_migrate() -> None:
    """幂等：建表 + 加列 + 回填。启动时调用，任何一步失败只告警不阻断启动。"""
    try:
        conn = _connect()
        conn.autocommit = False
        try:
            cur = conn.cursor()
            ensure_session_index_table(cur)
            ensure_cache_entries_user(cur)
            ensure_cache_entries_profile_fp(cur)
            ensure_chat_messages_table(cur)
            backfill_session_index(cur)
            conn.commit()
            cur.close()
            logger.info("[db_schema] 分层数据层就绪（session_index / chat_messages / cache_entries.user_id / 历史回填）")
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
    except Exception as e:  # noqa: BLE001
        logger.warning("[db_schema] 分层数据层初始化失败（不影响主流程，可稍后重试）: %s", e)
