"""全局配置"""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DB_PATH = PROJECT_ROOT / "data" / "stock.db"

TUSHARE_TOKEN = os.environ.get("TUSHARE_TOKEN", "")
TUSHARE_URL = os.environ.get("TUSHARE_URL", "")

LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "qwen-plus")

# AI 产业链 → 东财概念板块关键词映射
CHAIN_CONCEPT_MAP = {
    "upstream": {
        "GPU/AI芯片": ["AI芯片", "国产芯片"],
        "光模块": ["CPO概念", "光通信模块"],
        "PCB": ["印制电路板"],
        "散热": ["散热概念", "液冷服务器"],
        "电源": ["服务器"],
    },
    "midstream": {
        "AI服务器": ["AI服务器", "服务器"],
        "交换机": ["交换机"],
        "IDC": ["数据中心", "IDC概念"],
        "液冷": ["液冷服务器"],
    },
    "downstream": {
        "大模型": ["AIGC概念", "人工智能"],
        "云计算": ["云计算"],
        "算力租赁": ["算力概念"],
    },
}

CHAIN_LEVEL_CN = {
    "upstream": "上游",
    "midstream": "中游",
    "downstream": "下游",
}

# 预设客户标签
CLIENT_TAGS_PRESET = [
    "字节", "百度", "MiniMax", "智谱", "讯飞",
    "微软Azure", "AWS", "谷歌云",
    "英伟达", "阿里云", "腾讯云",
]
