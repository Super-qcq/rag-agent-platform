# -*- coding: utf-8 -*-
"""
================================================================
config.py —— 全局配置中心（唯一配置源）
================================================================
【设计意图】
  秋招项目最怕“硬编码”。本模块把所有可能变化的参数统一收敛到
  环境变量（.env）中读取，真正做到：
    1. 换对话模型 / 嵌入模型 / 向量库 / 数据库，只改 .env，不改代码
    2. 敏感信息（API Key、数据库连接串）不进代码库
    3. 面试时可以清晰讲解“配置与代码分离”的工程思想

【典型改动场景】
  - 换对话模型：  改 CHAT_MODEL / CHAT_MODEL_PROVIDER
  - 换嵌入模型：  改 EMBED_MODEL / EMBED_MODEL_PROVIDER / EMBED_DIM
  - 换向量库：    改 MILVUS_URI（本项目锁定 Milvus）
  - 换记忆库：    改 DB_URL（PostgreSQL 连接串）
================================================================
"""
import os

from dotenv import load_dotenv

# =================================================================
# 1. 加载 .env：项目根目录下的 .env 文件（与 app/ 同级）
#    override=True：即使系统环境已有同名变量，也以 .env 为准
# =================================================================
load_dotenv(override=True)


def _get(key: str, default: str = "") -> str:
    """读取环境变量，去首尾空白；不存在时返回默认值。"""
    return os.getenv(key, default).strip()


# =================================================================
# 0.5 站点文案（换学校/换场景只改这里 / 对应 .env，逻辑不动）
#   系统提示词、助手称呼等统一引用下面两个值。
# =================================================================
SCHOOL_NAME: str = _get("SCHOOL_NAME", "陕西理工大学")
ASSISTANT_NAME: str = _get("ASSISTANT_NAME", "智能校务助手")
APP_LABEL: str = _get("APP_LABEL", "智能校务问答")
# 审计中间件环形缓冲上限（监控台"审计调用链"最多保留条数）
AUDIT_MAX_LOGS: int = int(_get("AUDIT_MAX_LOGS", "200"))


# =================================================================
# 2. 对话模型配置（主 LLM）
#    参考笔记「(新版)Agent使用」：init_chat_model(model, model_provider)
# =================================================================
CHAT_MODEL: str = _get("CHAT_MODEL", "deepseek-v4-pro")
CHAT_MODEL_PROVIDER: str = _get("CHAT_MODEL_PROVIDER", "deepseek")
# 模型基础地址（部分 provider 需要自定义 base_url 时填写）
CHAT_MODEL_BASE_URL: str = _get("CHAT_MODEL_BASE_URL", "")
# 对话模型 API Key（百炼/OpenAI兼容模式时显式传入；DeepSeek 官方模式用 DEEPSEEK_API_KEY 环境变量）
CHAT_MODEL_API_KEY: str = _get("CHAT_MODEL_API_KEY", "")
# 是否关闭对话模型的 thinking（深度思考）模式
# 原因：DeepSeek V4 等模型默认开启 thinking，但 thinking 模式不支持 tool_choice 参数，
#       而 Agent / ToolStrategy 结构化输出必须依赖 tool_choice，故默认关闭（"true"）。
#       若换用支持 thinking + 工具调用并存的模型，可改为 false。
DISABLE_CHAT_THINKING: bool = _get("DISABLE_CHAT_THINKING", "true").lower() in (
    "1",
    "true",
    "yes",
    "on",
)

# =================================================================
# 3. 嵌入模型配置（向量化）
#    参考桌面 test.py 末尾「智能回复」代码：
#    init_embeddings(model=EMBED_MODEL, provider="openai",
#                    api_key=DASHSCOPE_API_KEY, base_url=DASHSCOPE_BASE_URL,
#                    check_embedding_ctx_length=False)
#    → 阿里云百炼 DashScope 的 text-embedding-v3，输出 1024 维
# =================================================================
EMBED_MODEL: str = _get("EMBED_MODEL", "text-embedding-v3")
EMBED_MODEL_PROVIDER: str = _get("EMBED_MODEL_PROVIDER", "openai")
EMBED_DIM: int = int(_get("EMBED_DIM", "1024"))
# 百炼兼容 OpenAI 协议，需要关闭 tiktoken 预编码（见笔记踩坑解析）
EMBED_CHECK_CTX_LENGTH: bool = False

# =================================================================
# 4. Milvus 向量数据库配置
#    参考笔记「(重点)Milvus数据库存储」：MilvusClient("http://localhost:19530")
#    集合维度必须与嵌入模型输出维度严格一致，否则报 Dimension mismatch
# =================================================================
MILVUS_URI: str = _get("MILVUS_URI", "http://localhost:19530")
MILVUS_DB_NAME: str = _get("MILVUS_DB_NAME", "rag_tutorial")
# 默认集合名（用于知识库问答）
MILVUS_COLLECTION_DEFAULT: str = _get("MILVUS_COLLECTION_DEFAULT", "service_docs")
# 相似度度量：余弦相似度（越大越相似），见笔记「metric_type=COSINE」
MILVUS_METRIC_TYPE: str = "COSINE"

# =================================================================
# 5. PostgreSQL 记忆库配置
#    参考笔记「(重点)基于外部存储介质的持久化器」与「(重点)基于PostgresStore」：
#    - 短期记忆：PostgresSaver.from_conn_string(DB_URL) + setup()
#    - 长期记忆：PostgresStore.from_conn_string(DB_URL) + setup()
# =================================================================
DB_URL: str = _get(
    "DB_URL",
    "postgresql://langchain_user:abcd1234@8.149.137.246:5432/langchain_db?sslmode=disable",
)

# =================================================================
# 6. 检索与生成参数
# =================================================================
# 检索召回数量（Top-K）
RETRIEVE_TOP_K: int = int(_get("RETRIEVE_TOP_K", "6"))
# 混合检索（轻量 Hybrid Search）：
#   向量召回候选集宽度（召回阶段取更宽，重排后再截断到 TOP_K）
RETRIEVE_CANDIDATE_K: int = int(_get("RETRIEVE_CANDIDATE_K", "30"))
# 融合权重：final = w_vec*归一化向量分 + w_kw*归一化关键词分
#   调大 w_kw → 更强调字面关键词命中；调大 w_vec → 更强调语义相似
HYBRID_W_VEC: float = float(_get("HYBRID_W_VEC", "0.6"))
HYBRID_W_KW: float = float(_get("HYBRID_W_KW", "0.4"))
# 相似度分数阈值：低于该分数的片段视为无关噪声，直接丢弃（防幻觉）
# 参考笔记：BGE-M3 / text-embedding-v3 安全阈值通常在 0.4~0.6
SCORE_THRESHOLD: float = float(_get("SCORE_THRESHOLD", "0.4"))
# 文本切分参数（参考 test.py：中文标点递归分隔符）
CHUNK_SIZE: int = int(_get("CHUNK_SIZE", "200"))
CHUNK_OVERLAP: int = int(_get("CHUNK_OVERLAP", "30"))

# =================================================================
# 7. Agent / 中间件运行参数
# =================================================================
# 单次 Agent 运行的模型调用上限（ModelCallLimitMiddleware 用）
AGENT_MODEL_CALL_LIMIT: int = int(_get("AGENT_MODEL_CALL_LIMIT", "20"))
# 工具调用上限（ToolCallLimitMiddleware 用）
AGENT_TOOL_CALL_LIMIT: int = int(_get("AGENT_TOOL_CALL_LIMIT", "20"))
# 摘要触发 token 阈值（SummarizationMiddleware 用）
SUMMARY_TOKEN_TRIGGER: int = int(_get("SUMMARY_TOKEN_TRIGGER", "2000"))
# 摘要后保留最近 N 条原始消息（高保真对话窗口，其余被压缩成摘要）
SUMMARY_KEEP_MESSAGES: int = int(_get("SUMMARY_KEEP_MESSAGES", "12"))
# ---- 上下文编辑（笔记 24章 ContextEditingMiddleware 重点）----
# 自动清理历史工具调用的冗余输出（如检索片段过长），防 token 膨胀
CONTEXT_EDIT_ENABLED: bool = _get("CONTEXT_EDIT_ENABLED", "false").lower() in ("1", "true", "yes")
CONTEXT_EDIT_TRIGGER: int = int(_get("CONTEXT_EDIT_TRIGGER", "200"))  # 工具输出超N token触发清理
CONTEXT_EDIT_KEEP: int = int(_get("CONTEXT_EDIT_KEEP", "2"))  # 保留最近N次工具结果
# ---- 大模型工具筛选（笔记 24章 LLMToolSelectorMiddleware）----
# 用子模型先筛最相关的工具，再交给主模型（工具多时降 token）
TOOL_SELECTOR_ENABLED: bool = _get("TOOL_SELECTOR_ENABLED", "false").lower() in ("1", "true", "yes")
TOOL_SELECTOR_MAX_TOOLS: int = int(_get("TOOL_SELECTOR_MAX_TOOLS", "4"))
# ---- 任务清单（笔记 24章 TodoListMiddleware 重点）----
# 复杂多步任务自动分解维护 todo list（如"规划奖学金申请流程"）
TODO_LIST_ENABLED: bool = _get("TODO_LIST_ENABLED", "false").lower() in ("1", "true", "yes")
# 是否启用长对话摘要治理中间件（SummarizationMiddleware）
# 【默认关闭】实测 DeepSeek 会把中间件生成的"会话摘要"内容原样 echo 到回答开头
# （输出被污染：答案前出现 SESSION INTENT / SUMMARY / ARTIFACTS / NEXT STEPS 一大段），
# 这是模型与摘要消息的兼容性问题。需要记忆治理时改为 true 即可，代码逻辑完整保留。
SUMMARY_ENABLED: bool = _get("SUMMARY_ENABLED", "false").lower() in ("1", "true", "yes")
# 对话模型单次请求超时（秒）：
# 防止第三方 LLM API 偶发挂起导致接口无限等待（前端会一直转圈/无回复）。
# 超时后由 ModelRetryMiddleware 自动重试；重试仍失败则走接口层友好降级。
MODEL_TIMEOUT: int = int(_get("MODEL_TIMEOUT", "60"))

# =================================================================
# 7.5 响应缓存中间件配置（CacheMiddleware）
#    对应笔记「(重点)自定义中间件 → Wrap-style hooks 用法 → 场景2：响应缓存」
#    （命中缓存 → 直接返回历史结果，跳过实际模型调用，节省 Token 与延迟）
# =================================================================
# 是否启用响应缓存（内存级，key = 消息+系统提示 的 MD5）
CACHE_ENABLED: bool = _get("CACHE_ENABLED", "true").lower() in ("1", "true", "yes", "on")
# 缓存最大条数（防内存无限膨胀；达到上限后按"最旧淘汰"LRU 清理）
CACHE_MAX_ENTRIES: int = int(_get("CACHE_MAX_ENTRIES", "200"))
# 缓存存活时间（秒）。None 表示永不过期（演示短路效果更直观）；
# 生产建议设短 TTL（如 600），避免返回过时信息。
CACHE_TTL_SECONDS: int = int(_get("CACHE_TTL_SECONDS", "0"))  # 0 = 永不过期

# =================================================================
# 7.6 Redis 缓存配置（接口层面缓存，企业级标准）
#    【为什么用 Redis 而不是 PostgreSQL 做缓存】
#      1. 纯内存操作，比 PostgreSQL 快 10-100 倍
#      2. 原生支持 TTL 自动过期，无需手动清理
#      3. 支持持久化（AOF/RDB），重启后数据不丢
#      4. 秋招项目写 Redis 缓存比 PostgreSQL 缓存更专业
#    【语义匹配说明】
#      Redis 本身不支持向量相似度查询，因此：
#      - 精确匹配（cache_key）走 Redis（快，主缓存）
#      - 语义匹配（意思相近的问题）仍走 PostgreSQL（辅助，需要向量查询）
#      - 语义匹配命中后，把精确 key 也写入 Redis，下次直接命中 Redis
# =================================================================
REDIS_HOST: str = _get("REDIS_HOST", "127.0.0.1")
REDIS_PORT: int = int(_get("REDIS_PORT", "6379"))
REDIS_PASSWORD: str = _get("REDIS_PASSWORD", "redis123456")
REDIS_DB: int = int(_get("REDIS_DB", "0"))
# Redis 缓存 key 前缀（避免与其他业务冲突）
REDIS_CACHE_PREFIX: str = _get("REDIS_CACHE_PREFIX", "rag_cache:")
# Redis 缓存统计计数前缀（接口层命中/未命中持久化计数）
# 与缓存条目 key 分开，避免被 SCAN(rag_cache:*) 误当成缓存条目解析
REDIS_STAT_PREFIX: str = _get("REDIS_STAT_PREFIX", "rag_cache_stat:")
# Redis 运行时配置前缀（页面热调会写入这里，覆盖 .env 默认值，如语义阈值）
REDIS_CFG_PREFIX: str = _get("REDIS_CFG_PREFIX", "rag_cache_cfg:")
# 语义缓存相似度阈值（同义命中灵敏度，0~1，越大越严格、越不易误命中）
# 短问句场景通常 0.75~0.85 较合适；.env 只作默认值，页面可运行时热调（存 Redis）
CACHE_SEMANTIC_THRESHOLD: float = float(_get("CACHE_SEMANTIC_THRESHOLD", "0.85"))

# =================================================================
# 8. 后端服务配置
# =================================================================
BACKEND_HOST: str = _get("BACKEND_HOST", "0.0.0.0")
BACKEND_PORT: int = int(_get("BACKEND_PORT", "8000"))

# =================================================================
# 9. 数据目录
# =================================================================
# 项目根目录（config.py 的上一级）
BASE_DIR: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 知识库文件存放目录（前端上传的文件落在这里）
KNOWLEDGE_DIR: str = _get("KNOWLEDGE_DIR", os.path.join(BASE_DIR, "data", "knowledge"))
# 回收站目录：删除知识库文件时移到这里（保留源文件，可恢复；不会参与全量建索引）
TRASH_DIR: str = _get("TRASH_DIR", os.path.join(BASE_DIR, "data", "trash"))
# 日志目录
LOG_DIR: str = _get("LOG_DIR", os.path.join(BASE_DIR, "data", "logs"))

# =================================================================
# 10. 全局长期记忆（CLAUDE.md 式自定义设定文件）
#     对标 Claude Code 的 CLAUDE.md / OpenAI 自定义指令(Custom Instructions)：
#       全局只有一份（不分用户、不分项目），用户在界面里想写什么写什么，
#       每轮问答自动注入系统提示，让模型"永远记住"这份设定。
# =================================================================
# 存储文件（普通 markdown 文件，便于直接查看/编辑；放 data/ 而非 knowledge/，避免被当知识库）
GLOBAL_MEMORY_FILE: str = _get("GLOBAL_MEMORY_FILE", os.path.join(BASE_DIR, "data", "global_memory.md"))
# 每轮最多注入的字符数（防止文件被写爆、撑大每轮上下文）
GLOBAL_MEMORY_MAX_CHARS: int = int(_get("GLOBAL_MEMORY_MAX_CHARS", "20000"))


def ensure_dirs() -> None:
    """确保业务目录存在（首次启动时调用）。"""
    for d in (KNOWLEDGE_DIR, TRASH_DIR, LOG_DIR):
        os.makedirs(d, exist_ok=True)
