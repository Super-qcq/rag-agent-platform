# -*- coding: utf-8 -*-
"""
================================================================
tools.py —— Agent 工具集（4 类工具，供 create_agent 绑定）
================================================================
【工具清单】
  1. knowledge_base_search —— 校务知识库检索（RAG 核心工具）
  2. web_search            —— Tavily 联网搜索（补充实时信息）
  3. save_user_preference  —— 长期记忆写入（runtime.store 依赖注入）
  4. get_user_preference   —— 长期记忆读取（runtime.store 依赖注入）
  5. get_time_now          —— 当前时间（简单演示工具）

【笔记重点】ToolRuntime 依赖注入（对应 demo.md「工具中访问长期记忆」）
  - 函数签名里声明 `runtime: ToolRuntime` 参数，LangChain 框架会在
    真正执行函数的那一刻，把系统上下文「偷偷」注入进来；
  - 大模型只看得见业务参数（如 query、key），完全不知道 runtime 的存在；
  - runtime.store 即 create_agent(store=...) 传入的长期记忆库（本项目=PostgresStore）；
  - runtime.state 即 agent.invoke({...}) 里传入的所有自定义字段。
================================================================
"""
from __future__ import annotations

import json
from datetime import datetime
from typing import Optional

from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig
from langgraph.prebuilt import ToolRuntime
from pydantic import BaseModel, Field

from app import config

from app.core.rag_engine import RAGEngine


# =================================================================
# 1. 知识库检索工具（RAG）
#    通过闭包把 RAGEngine 绑定进来，返回带溯源与分数的检索结果。
#
# 【重要设计】工具返回「人类可读的纯文本」而非 JSON：
#   - 早期实现返回 {"hits": [...]} JSON，实测 DeepSeek 会把工具返回的
#     JSON 原样 echo 到最终回答开头（输出被污染："{"hits":[...]}正文..."）。
#   - 改为"片段编号 + 来源 + 分数 + 正文"的纯文本后，模型只把它当参考资料，
#     回答干净、且仍能正确引用来源。这是企业级 RAG 工具的常见防污染手段。
# =================================================================
def _build_knowledge_tool(engine: RAGEngine):
    @tool(parse_docstring=True)
    def knowledge_base_search(query: str, top_k: int = config.RETRIEVE_TOP_K) -> str:
        """
        在知识库中检索与问题最相关的文档片段。

        Args:
            query: 用户的自然语言问题或检索关键词
            top_k: 返回的文档片段数量（与 RETRIEVE_TOP_K 配置一致）

        Returns:
            带来源与相似度分数的片段纯文本列表
        """
        # 调用 RAG 引擎的混合检索（向量 + 分数阈值 + 元数据过滤）
        hits = engine.search(query=query, top_k=top_k)
        if not hits:
            return "知识库中未找到相关片段。"
        # 组装人类可读的纯文本（带溯源），模型直接引用即可，不会 echo JSON
        blocks = []
        for rank, h in enumerate(hits, 1):
            blocks.append(
                f"[片段{rank} | source={h['source']} | score={h['score']:.4f}]\n{h['text']}"
            )
        return "\n\n".join(blocks)

    return knowledge_base_search


# =================================================================
# 2. 联网搜索工具（Tavily）
# =================================================================
def _build_web_search_tool():
    try:
        from langchain_community.tools.tavily_search import TavilySearchResults
    except Exception:
        TavilySearchResults = None

    if TavilySearchResults is not None:
        # 直接复用 Tavily 内置工具（.env 需配置 TAVILY_API_KEY）
        return TavilySearchResults(max_results=5)
    return None


# =================================================================
# 3&4. 长期记忆读写工具（ToolRuntime 依赖注入 → PostgresStore）
# =================================================================
@tool(parse_docstring=True)
def save_user_preference(
    key: str, value: str, runtime: ToolRuntime, config: RunnableConfig
) -> str:
    """
    保存用户的长期偏好信息（如所在学院、关注的问题类型、个人身份等），供跨会话记住。

    Args:
        key: 偏好的键名，如 "college"、"major"、"topic"
        value: 偏好内容，如 "计算机科学与技术学院"

    Returns:
        保存成功提示
    """
    user_id = runtime.state.get("user_id", "anonymous")
    # runtime.store 即 PostgresStore（跨会话长期记忆），namespace→key→value 四层
    runtime.store.put(
        ("users", user_id, "preferences"),
        key,
        {"value": value},
    )
    return f"已保存用户 {user_id} 的偏好：{key}={value}"


@tool(parse_docstring=True)
def get_user_preference(key: str, runtime: ToolRuntime, config: RunnableConfig) -> str:
    """
    读取用户此前保存的长期偏好信息。

    Args:
        key: 偏好的键名，如 "college"、"major"、"topic"

    Returns:
        偏好内容；未找到时提示未设置
    """
    user_id = runtime.state.get("user_id", "anonymous")
    item = runtime.store.get(("users", user_id, "preferences"), key)
    if item is None:
        return f"用户 {user_id} 未设置偏好 {key}"
    return str(item.value.get("value", ""))


# =================================================================
# 5. 简单时间工具
# =================================================================
@tool(parse_docstring=True)
def get_time_now() -> str:
    """获取当前的日期时间字符串（格式：YYYY-MM-DD HH:MM:SS）。"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# =================================================================
# 六、学校场景逻辑工具（纯计算，无需外部 API；配合 TodoList 做复杂任务规划）
#    全部使用 @tool(parse_docstring=True)，对应笔记「工具定义与调用」标准写法
# =================================================================
@tool(parse_docstring=True)
def calculate_gpa(courses: list[dict]) -> dict:
    """
    计算加权 GPA（4.0 分制）。

    当用户提供多门课程的成绩和学分，要求计算 GPA / 平均绩点时调用。

    Args:
        courses: 课程列表，每个元素为 {"name": 课程名, "score": 百分制成绩(0-100), "credit": 学分}
    """
    def _to_gpa_point(score: float) -> float:
        if score >= 90:
            return 4.0
        elif score >= 80:
            return 3.0 + (score - 80) / 10.0
        elif score >= 70:
            return 2.0 + (score - 70) / 10.0
        elif score >= 60:
            return 1.0 + (score - 60) / 10.0
        return 0.0

    total_credits = 0.0
    weighted_sum = 0.0
    for course in courses:
        credit = float(course.get("credit", 0))
        score = float(course.get("score", 0))
        total_credits += credit
        weighted_sum += _to_gpa_point(score) * credit

    gpa = weighted_sum / total_credits if total_credits > 0 else 0.0
    return {"gpa": round(gpa, 2), "total_credits": round(total_credits, 1), "course_count": len(courses), "scale": "4.0"}


@tool(parse_docstring=True)
def check_course_conflict(courses: list[dict]) -> dict:
    """
    检测课程表时间冲突。

    当用户提供多门课程的上课时间（星期几+节次），要求检查是否有时间冲突时调用。

    Args:
        courses: 课程列表，每个元素为 {"name": 课程名, "day": 星期几(1-7, 1=周一), "start_period": 开始节次, "end_period": 结束节次}
    """
    conflicts = []
    by_day: dict[int, list[dict]] = {}
    for course in courses:
        day = int(course.get("day", 0))
        by_day.setdefault(day, []).append(course)

    for day, day_courses in by_day.items():
        for i in range(len(day_courses)):
            for j in range(i + 1, len(day_courses)):
                a, b = day_courses[i], day_courses[j]
                a_s, a_e = int(a["start_period"]), int(a["end_period"])
                b_s, b_e = int(b["start_period"]), int(b["end_period"])
                if max(a_s, b_s) <= min(a_e, b_e):
                    weekday_names = ["一", "二", "三", "四", "五", "六", "日"]
                    conflicts.append({
                        "course_a": a["name"], "course_b": b["name"],
                        "day": f"星期{weekday_names[day-1] if 1 <= day <= 7 else day}",
                        "overlap_periods": f"{max(a_s,b_s)}-{min(a_e,b_e)}节",
                    })
    return {"has_conflict": len(conflicts) > 0, "conflict_count": len(conflicts), "conflicts": conflicts}


class ScholarshipEligibilityInput(BaseModel):
    """评估奖学金申请资格的参数（GPA/排名用户给了才传；没给也能调用，函数会请用户补充）。"""
    scholarship_type: str = Field(description="奖学金类型：国家奖学金 / 国家励志奖学金 / 校级奖学金")
    gpa: Optional[float] = Field(default=None, description="4.0 分制 GPA（用户提供了才填）")
    rank_percent: Optional[float] = Field(default=None, description="专业排名百分比：前10%填10，前30%填30（用户提供了才填）")
    is_financial_aid: bool = Field(default=False, description="是否为家庭经济困难认定学生（国家励志奖学金需要）")


@tool(args_schema=ScholarshipEligibilityInput)
def evaluate_scholarship_eligibility(scholarship_type: str = "", gpa: Optional[float] = None, rank_percent: Optional[float] = None, is_financial_aid: bool = False) -> dict:
    """
    评估奖学金申请资格（基于常见高校规则）。

    当用户询问"我能不能申请XX奖学金"并提供成绩排名等信息时调用。
    Args:
        scholarship_type: 奖学金类型（国家奖学金 / 国家励志奖学金 / 校级奖学金）
        gpa: 4.0 分制 GPA
        rank_percent: 专业排名百分比（如前10%填10，前30%填30）
        is_financial_aid: 是否为家庭经济困难认定学生（国家励志奖学金必需）
    """
    # 【真实逻辑】用户还没给 GPA/排名，评估条件不足——绝不能硬算/假装满足，而是友好请用户补充。
    if gpa is None or rank_percent is None:
        return {
            "eligible": None,
            "reason": "还缺必要信息，暂时无法评估。请让用户补充：① 4.0 分制 GPA；② 专业排名百分比（如专业前 10% 填 10）。",
            "conditions": [],
        }
    conditions = []
    eligible = True
    if "国家奖学金" in scholarship_type:
        if rank_percent > 10:
            eligible = False
            conditions.append(f"成绩排名需在前10%以内（当前前{rank_percent}%，不满足）")
        else:
            conditions.append(f"成绩排名前{rank_percent}%（满足≤10%）")
        if gpa < 3.5:
            eligible = False
            conditions.append(f"GPA需≥3.5（当前{gpa}，不满足）")
        else:
            conditions.append(f"GPA {gpa}（满足≥3.5）")
    elif "励志" in scholarship_type:
        if rank_percent > 30:
            eligible = False
            conditions.append(f"成绩排名需在前30%以内（当前前{rank_percent}%，不满足）")
        else:
            conditions.append(f"成绩排名前{rank_percent}%（满足≤30%）")
        if not is_financial_aid:
            eligible = False
            conditions.append("需为家庭经济困难认定学生（当前不满足）")
        else:
            conditions.append("家庭经济困难认定（满足）")
    elif "校级" in scholarship_type:
        if rank_percent > 40:
            eligible = False
            conditions.append(f"成绩排名需在前40%以内（当前前{rank_percent}%，不满足）")
        else:
            conditions.append(f"成绩排名前{rank_percent}%（满足≤40%）")
        if gpa < 2.0:
            eligible = False
            conditions.append(f"GPA需≥2.0（当前{gpa}，不满足）")
        else:
            conditions.append(f"GPA {gpa}（满足≥2.0）")
    else:
        return {"eligible": False, "reason": f"未识别的奖学金类型：{scholarship_type}", "conditions": []}
    return {"eligible": eligible, "scholarship_type": scholarship_type, "reason": "满足申请条件" if eligible else "不满足申请条件", "conditions": conditions}


@tool(parse_docstring=True)
def calculate_loan_amount(student_type: str, years: int = 1) -> dict:
    """
    计算国家助学贷款最高可贷额度。

    当用户询问"助学贷款最多能贷多少"时调用。

    Args:
        student_type: 学生类型（全日制本专科 / 全日制研究生）
        years: 贷款学年数（默认1年）
    """
    if "本专科" in student_type or "本科" in student_type or "专科" in student_type:
        annual = 16000
        note = "全日制普通本专科学生每人每年最高16000元"
    elif "研究生" in student_type or "硕士" in student_type or "博士" in student_type:
        annual = 20000
        note = "全日制研究生每人每年最高20000元"
    else:
        return {"eligible": False, "reason": f"未识别的学生类型：{student_type}"}
    return {"annual_max": annual, "total_max": annual * years, "years": years, "student_type": student_type, "note": note + "；在校期间利息由财政全额贴息"}


@tool(parse_docstring=True)
def calculate_academic_week(semester_start: str, target_date: str) -> dict:
    """
    计算目标日期是教学周第几周。

    当用户询问"今天是第几周"或给定日期计算教学周时调用。

    Args:
        semester_start: 开学日期（格式 YYYY-MM-DD）
        target_date: 目标日期（格式 YYYY-MM-DD）
    """
    try:
        start = datetime.strptime(semester_start, "%Y-%m-%d")
        target = datetime.strptime(target_date, "%Y-%m-%d")
    except ValueError:
        return {"error": "日期格式错误，请使用 YYYY-MM-DD 格式"}
    delta_days = (target - start).days
    if delta_days < 0:
        return {"note": "目标日期在开学之前，尚未开学"}
    week_number = delta_days // 7 + 1
    weekdays = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
    return {"week_number": week_number, "day_of_week": weekdays[target.weekday()], "semester_start": semester_start, "target_date": target_date, "days_since_start": delta_days}


# =================================================================
# 工具集组装入口
# =================================================================
def build_tools(engine: RAGEngine, with_knowledge: bool = True, with_memory: bool = True) -> list:
    """根据 RAG 引擎构建全部工具列表（web_search 缺 key 时自动跳过）。

    参数:
      with_knowledge: 是否包含 knowledge_base_search 检索工具。
        - 结构化 Agent：True（ToolStrategy 下模型必须走工具，展示 RAG 工具调用）；
        - 流式 Agent：False（接口层已做一次预检索并把上下文塞进 prompt，
          若再挂检索工具会变成"双重检索"——多一次嵌入+多一次模型往返，显著变慢，
          且工具返回内容可能被模型重复引用）。
      with_memory: 是否给 Agent 绑定"长期记忆读写"工具(save/get_user_preference)。
        【企业级（2026-09-07）】默认关闭：长期记忆【读+写】都由系统统一负责——
          写：对话后的记忆 consolidation 管线；读：每轮回答前由接口层把该用户已存
          偏好直接注入提示词（_memory_prelude）。理由：
            1) 模型"自觉调工具"不可靠——可能嘴上说记住/不知道、或把工具返回原文 echo 成脏回答；
            2) 记忆读写是有明确归属的数据操作，不该由"回答 Agent"临场决定。
        此参数保留 True 分支以便单独演示工具调用（如结构化 ToolStrategy 场景）。
    """
    tools = []
    if with_knowledge:
        tools.append(_build_knowledge_tool(engine))
    if with_memory:
        tools.extend([save_user_preference, get_user_preference])
    tools.extend(
        [
            get_time_now,
            # 学校场景逻辑工具（纯计算，配合 TodoList 做复杂任务规划）
            calculate_gpa,
            check_course_conflict,
            evaluate_scholarship_eligibility,
            calculate_loan_amount,
            calculate_academic_week,
        ]
    )
    web_tool = _build_web_search_tool()
    if web_tool is not None:
        tools.append(web_tool)
    return tools
