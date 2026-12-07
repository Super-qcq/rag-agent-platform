# -*- coding: utf-8 -*-
"""
================================================================
run.py —— 后端启动入口
================================================================
启动方式（在 langchain1.2 环境）：
    conda activate langchain1.2
    python run.py
  或：
    uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
================================================================
"""
import uvicorn

from app import config

if __name__ == "__main__":
    # 端口/主机全部来自 .env（BACKEND_HOST / BACKEND_PORT），不写死
    uvicorn.run(
        "app.main:app",
        host=config.BACKEND_HOST,
        port=config.BACKEND_PORT,
        reload=False,
    )
