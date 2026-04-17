"""OpenAI 兼容 LLM 客户端

默认通义千问 qwen-plus，支持任意 OpenAI 兼容 API（DeepSeek/OpenAI/Moonshot/Doubao 等）
"""

from __future__ import annotations

from openai import OpenAI

from src.config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL


def chat_completion(system_prompt: str, user_prompt: str, temperature: float = 0.3) -> str:
    if not LLM_API_KEY:
        raise ValueError(
            "未设置 LLM_API_KEY。请在 .env 中配置：\n"
            "LLM_API_KEY=你的key\n"
            "LLM_BASE_URL 默认通义千问，可改为其他 OpenAI 兼容地址"
        )

    client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
    )
    return resp.choices[0].message.content or ""
