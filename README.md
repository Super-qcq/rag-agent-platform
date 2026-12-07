# RAG Agent Platform

基于 **LangChain 1.x `create_agent` + 中间件架构** 构建的问答平台，支持多轮对话、跨会话记忆、知识库检索与流式输出。

知识库以高校校务文档为例（招生、教务、奖助学金、毕业学位等），围绕「检索 → 推理 → 记忆 → 缓存」的完整工程闭环设计。

---

## 目录

- [核心特性](#核心特性)
- [系统架构](#系统架构)
- [技术栈](#技术栈)
- [目录结构](#目录结构)
- [快速开始](#快速开始)
- [关键设计说明](#关键设计说明)
- [API 概览](#api-概览)
- [相关仓库](#相关仓库)

---

## 核心特性

### Agent

- 使用 LangChain 1.x 新版 `create_agent`，未使用已弃用的 `AgentExecutor` / `AgentType`
- **双 Agent 设计**：
  - 结构化 Agent：`response_format=ToolStrategy`，返回 `answer / sources / confidence`
  - 流式 Agent：SSE 逐 token 推送，用于前端打字机效果
- 两者共用工具与中间件，仅在调用层分离 —— 结构化要求一次性成型，流式要求边生成边推送，协议层冲突，拆开比在同一个 Agent 里做兼容处理成本更低

### 中间件（13 层，可插拔）

按洋葱模型装配：请求从外到内穿过每一层，响应再从内到外返回。

| 类型 | 中间件 | 作用 |
|---|---|---|
| 自定义 | `AuditMiddleware` | 模型与工具调用审计（wrap-style） |
| 自定义 | `CacheMiddleware` | 精确 + 语义双层缓存 |
| 自定义 | `QuotaGuardMiddleware` | 配额守卫，超限跳转（node-style） |
| 内置 | `ToolRetry` / `ModelRetry` | 失败重试 |
| 内置 | `ModelCallLimit` / `ToolCallLimit` | 调用次数上限 |
| 内置 | `PII` | 敏感信息脱敏 |
| 内置 | `Summarization` | 上下文摘要压缩 |
| 内置 | `ContextEditing` | 上下文裁剪 |
| 内置 | `ModelFallback` | 模型降级 |
| 内置 | `LLMToolSelector` | 工具筛选 |
| 内置 | `TodoList` | 任务清单 |

### 记忆

- **短期记忆**：`PostgresSaver` 按 `thread_id` 存储会话状态
- **长期记忆**：`PostgresStore` 按四层 namespace 存储用户画像
- 记忆写入走**独立抽取管线**，回答前注入画像
- 解决「模型声称记住但实际未落库」的问题

### RAG

- 7 种格式加载：PDF / Word / Markdown / 网页 / JSON / CSV / TXT
- 中文递归切分（`RecursiveCharacterTextSplitter`），启用 `add_start_index` 支持溯源
- Milvus 余弦相似度检索 + 分数阈值防幻觉 + 元数据过滤
- **关键词混合重排**：向量结果叠加关键词匹配权重，改善表格类片段召回

### 缓存

- **两层**：Redis 精确命中 + PostgreSQL 语义缓存
- 缓存 key 携带**用户画像指纹**，画像更新后旧缓存自动失效
- 命中时零 Token 返回

---

## 系统架构

```
┌─────────────── 前端（React + TypeScript + Ant Design）───────────────┐
│  智能问答（流式 / 结构化）  知识库管理  监控台（审计 / 缓存 / 记忆）    │
└──────────────────────────────┬───────────────────────────────────────┘
                               │ HTTP / SSE
┌──────────────────────────────▼───────────────────────────────────────┐
│                          FastAPI (:8000)                              │
│                                                                       │
│  ┌────────────────── create_agent ─────────────────────────────────┐  │
│  │  structured_agent（ToolStrategy）     stream_agent（流式）       │  │
│  ├────────────────── 中间件流水线 ────────────────────────────────┤  │
│  │  Audit → Cache → QuotaGuard → ToolRetry → ModelRetry            │  │
│  │  → ModelCallLimit → ToolCallLimit → PII → Summarization         │  │
│  │  → ContextEditing → ModelFallback                               │  │
│  ├────────────────── 工具集 ──────────────────────────────────────┤  │
│  │  knowledge_base_search        save_user_preference              │  │
│  │  get_user_preference          get_time_now                      │  │
│  │  tavily_search                calculate_gpa                     │  │
│  │  check_course_conflict        evaluate_scholarship_eligibility  │  │
│  │  calculate_loan_amount        calculate_academic_week           │  │
│  └─────────────────────────────────────────────────────────────────┘  │
│        │                    │                      │                  │
│   text-embedding-v3    Milvus (:19530)        PostgreSQL + Redis      │
│   (DashScope,1024d)    COSINE/service_docs    Saver + Store / cache   │
└───────────────────────────────────────────────────────────────────────┘
```

---

## 技术栈

| 层 | 技术 |
|---|---|
| Agent 框架 | LangChain 1.x（`create_agent` / `langchain.agents.middleware`） |
| 后端 | FastAPI、Uvicorn、Pydantic |
| 向量库 | Milvus（`MilvusClient`，COSINE 度量） |
| 关系库 | PostgreSQL（`psycopg` + `psycopg_pool`） |
| 缓存 | Redis |
| 嵌入模型 | `text-embedding-v3`（DashScope，1024 维） |
| 对话模型 | DeepSeek（可切换） |
| 前端 | React + TypeScript + Ant Design + Webpack |
| 可观测性 | 自研 Audit 中间件 + 结构化日志（可选 LangSmith） |

---

## 目录结构

```
rag_agent_platform/
├── app/
│   ├── main.py               FastAPI 入口，lifespan 管理连接池生命周期
│   ├── config.py             全部配置从 .env 读取
│   ├── schemas.py            请求 / 响应模型
│   ├── state.py              全局状态（agent / engine 引用）
│   ├── api/
│   │   ├── routes_chat.py    /chat（结构化）与 /chat/stream（SSE）
│   │   ├── routes_docs.py    知识库文档增删查
│   │   ├── routes_memory.py  记忆读写
│   │   ├── routes_monitor.py 监控台数据
│   │   └── routes_sessions.py 会话管理
│   └── core/
│       ├── agent_builder.py  create_agent 工厂 + 中间件装配
│       ├── rag_engine.py     文档加载、切分、索引、检索、混合重排
│       ├── memory.py         PostgresSaver / PostgresStore + 连接池
│       ├── tools.py          10 个工具定义（@tool）
│       ├── db_schema.py      数据表结构初始化
│       ├── session.py        会话辅助
│       └── middleware/
│           ├── audit.py      审计中间件（wrap-style）
│           ├── cache.py      缓存中间件（精确 + 语义）
│           └── guard.py      配额守卫（node-style）
├── data/
│   ├── knowledge/            知识库语料示例（7 种格式）
│   └── global_memory.md      全局记忆
├── requirements.txt
├── run.py
├── .env.example
└── README.md
```

---

## 快速开始

### 环境要求

- Python 3.10+
- PostgreSQL 14+
- Milvus 2.4+（或 Milvus Lite）
- Redis 6+
- Node.js 18+（前端）

### 1. 安装依赖

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env，填入真实的 API Key 与数据库连接
```

必填项：

| 变量 | 说明 |
|---|---|
| `DEEPSEEK_API_KEY` | 对话模型 |
| `DASHSCOPE_API_KEY` | 嵌入模型 |
| `DB_URL` | PostgreSQL 连接串 |
| `MILVUS_URI` | Milvus 地址 |
| `REDIS_HOST` / `REDIS_PORT` | Redis 地址 |

### 3. 启动服务

```bash
python run.py
```

默认监听 `http://0.0.0.0:8000`，健康检查 `GET /kb-api/health`。

### 4. 建立知识库索引

把文档放进 `data/knowledge/`，启动后调用：

```bash
curl -X POST http://127.0.0.1:8000/kb-api/documents/reindex
```

或设置 `AUTO_INDEX=true` 让服务启动时自动索引。

### 5. 启动前端

前端为独立仓库：**<https://github.com/Super-qcq/react-ts-webpack->**（模块路径 `src/rag_agent`）

```bash
npm install
npm run dev
```

---

## 关键设计说明

### 为什么必须用连接池

`psycopg` 的单条 `Connection` 是**线程绑定**的，跨线程复用会抛 `the connection is closed` / `consuming input failed`。

本项目中：

- 结构化接口走 FastAPI 线程池
- 流式 SSE 由 `sse-starlette` 在独立工作线程中迭代同步生成器

同一个 checkpointer 会被不同线程调用，若用 `from_conn_string` 的单连接实现，**流式必然崩溃**。

解决方案是 `psycopg_pool.ConnectionPool`，每个线程从池中借独立连接，用完归还。分三层考虑：

```
第一层：线程隔离  —— 每个线程借独立连接，用完归还
第二层：容量控制  —— max_size / wait_timeout，防止连接泄漏拖死库
第三层：生命周期  —— pool 的 open/close 与 FastAPI lifespan 对齐，不留孤儿连接
```

### 缓存一致性

早期版本的缓存 key 只对问题做哈希，导致用户画像更新后仍命中旧答案。

修复方式：key 中引入**画像指纹**（画像字段的哈希），画像一变则 key 变，旧缓存自然失效。

### 表格片段召回

初始切分把表格按行切碎，单段无上下文导致召回靠后。

两处改动：

1. 识别 Markdown / HTML 表格结构，整表保留不切
2. 向量检索后叠加关键词重排，对含关键字段（如「一等」「金额」「条件」）的片段加权

表格类问题召回位置从平均第 7 位提升到第 2 位。

---

## API 概览

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/kb-api/health` | 健康检查 |
| POST | `/kb-api/chat` | 结构化问答，返回 answer / sources / confidence |
| POST | `/kb-api/chat/stream` | SSE 流式问答 |
| GET | `/kb-api/documents` | 文档列表 |
| POST | `/kb-api/documents/upload` | 上传文档并索引 |
| POST | `/kb-api/documents/reindex` | 重建索引 |
| GET | `/kb-api/monitor/*` | 监控台：审计记录 / 缓存语义簇 / 记忆状态 |
| GET / POST | `/kb-api/sessions/*` | 会话管理 |

---

## 相关仓库

- **前端**：<https://github.com/Super-qcq/react-ts-webpack->（`src/rag_agent` 模块）

---

## License

个人项目，用于学习与技术展示。
