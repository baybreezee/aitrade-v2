"""LLM 输出 JSON 解析（容错）"""

from __future__ import annotations

import json
import re


def parse_response(raw: str) -> dict:
    if not raw:
        return {"parse_error": True, "error": "LLM 返回为空"}

    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError as e:
            return {"parse_error": True, "error": str(e), "raw": raw}

    return {"parse_error": True, "error": "无法解析为 JSON", "raw": raw}
